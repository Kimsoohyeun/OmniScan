"""Jetson용 ONNX→TensorRT 빌드·참조 검증·활성 전환 CLI. Jetson 실기기 미검증."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .deploy import (APPEARANCE_FILENAME, ENGINE_FILENAME, INPUT_NAME, MIN_TRT_COSINE, ONNX_FILENAME,
                     OUTPUT_NAME, PROBE_FILENAME, active_version, initialize, promote, sha256_file,
                     validate_bundle)


def _verify(trtexec: str, staged: Path, work: Path, manifest: dict, batch_size: int) -> dict:
    import numpy as np

    dim = manifest["backbone"]["dim"]
    with np.load(staged / PROBE_FILENAME, allow_pickle=False) as probe:
        features = np.asarray(probe[INPUT_NAME], dtype=np.float32)
        reference = np.asarray(probe[OUTPUT_NAME], dtype=np.float64)
    if (features.ndim != 2 or not len(features) or features.shape[1] != dim
            or reference.shape != (len(features), len(manifest["classes"]))
            or not np.isfinite(features).all() or not np.isfinite(reference).all()):
        raise ValueError("참조 입력 또는 로짓의 차원이나 값이 잘못됐습니다.")

    engine = staged / ENGINE_FILENAME
    subprocess.run([
        trtexec, f"--onnx={staged / ONNX_FILENAME}", f"--saveEngine={engine}", "--fp16",
        f"--minShapes={INPUT_NAME}:1x{dim}", f"--optShapes={INPUT_NAME}:{min(12, batch_size)}x{dim}",
        f"--maxShapes={INPUT_NAME}:{batch_size}x{dim}", "--skipInference",
    ], check=True, stdout=sys.stderr)
    if not engine.is_file() or engine.stat().st_size == 0:
        raise ValueError("trtexec가 엔진 파일을 만들지 못했습니다.")

    input_path = work / "features.bin"
    result_path = work / "output.json"
    outputs = []
    for start in range(0, len(features), batch_size):
        rows = features[start:start + batch_size]
        rows.astype("<f4", copy=False).tofile(input_path)
        result_path.unlink(missing_ok=True)
        subprocess.run([
            trtexec, f"--loadEngine={engine}", f"--shapes={INPUT_NAME}:{len(rows)}x{dim}",
            f"--loadInputs={INPUT_NAME}:{input_path}", f"--exportOutput={result_path}",
            "--warmUp=0", "--duration=0", "--iterations=1",
        ], check=True, stdout=sys.stderr)
        tensors = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(tensors, list) or len(tensors) != 1 or not isinstance(tensors[0], dict):
            raise ValueError("trtexec 출력 텐서 개수가 예상과 다릅니다.")
        tensor = tensors[0]
        output_shape = (len(rows), reference.shape[1])
        if tensor.get("name") != OUTPUT_NAME or tensor.get("dimensions") != str(output_shape):
            raise ValueError("trtexec 출력 이름 또는 차원이 참조 로짓과 다릅니다.")
        values = np.asarray(tensor.get("values"), dtype=np.float64)
        if values.shape != (len(rows) * output_shape[1],) or not np.isfinite(values).all():
            raise ValueError("trtexec 출력의 값 개수 또는 유한값 검사에 실패했습니다.")
        outputs.append(values.reshape(output_shape))

    actual = np.concatenate(outputs)
    norms = np.linalg.norm(actual, axis=1) * np.linalg.norm(reference, axis=1)
    if np.any(norms == 0):
        raise ValueError("TensorRT 검증에서 코사인 유사도를 계산할 수 없는 영벡터가 나왔습니다.")
    cosine = float(np.clip(np.sum(actual * reference, axis=1) / norms, -1, 1).min())
    top1 = float(np.mean(actual.argmax(axis=1) == reference.argmax(axis=1)))
    if not cosine >= MIN_TRT_COSINE or top1 != 1.0:
        raise ValueError(f"TensorRT 참조 검증 실패 (최소 코사인 {cosine:.6f}, top-1 {top1:.1%}).")
    return {"min_cosine": cosine, "top1_match": top1, "probe_views": len(features),
            "engine_sha256": sha256_file(engine)}


def build_and_deploy(bundle: Path, root: Path, *, trtexec: str = "trtexec",
                     initialize_baseline: bool = False, batch_size: int = 32) -> dict:
    """Jetson에서 검산한 엔진을 ONNX·manifest와 같은 버전으로 보관한다."""
    if batch_size < 1:
        raise ValueError("최대 배치는 1 이상이어야 합니다.")
    current = active_version(root)
    if initialize_baseline and current is not None:
        raise ValueError("이미 활성 버전이 있습니다.")
    if not initialize_baseline and current is None:
        raise ValueError("--initialize로 기준 엔진을 먼저 등록하세요.")
    backbone = validate_bundle(root / "versions" / current)["backbone"] if current else None
    manifest = validate_bundle(bundle, backbone)
    if "trt" in manifest or "probe_sha256" not in manifest:
        raise ValueError("학습기가 만든 ONNX 묶음과 ref_probe.npz가 필요합니다.")

    # USB나 네트워크 원본이 움직여도 검산과 보관은 같은 복사본으로 수행한다.
    with TemporaryDirectory(prefix="omniscan-trt-") as temporary:
        work = Path(temporary)
        staged = work / "bundle"
        staged.mkdir()
        for filename in ("manifest.json", ONNX_FILENAME, PROBE_FILENAME, APPEARANCE_FILENAME):
            shutil.copyfile(bundle / filename, staged / filename)
        if validate_bundle(staged, backbone) != manifest:
            raise ValueError("복사 중 후보 manifest가 변경됐습니다.")
        metrics = _verify(trtexec, staged, work, manifest, batch_size)
        manifest["trt"] = metrics
        (staged / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        decision = initialize(root, staged) if initialize_baseline else promote(root, staged)
        return {**asdict(decision), "trt": metrics}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="head.onnx, manifest.json, appearance.npz, ref_probe.npz 디렉터리")
    parser.add_argument("--root", type=Path, required=True, help="배포 루트")
    parser.add_argument("--trtexec", default="trtexec", help="TensorRT trtexec 실행 파일")
    parser.add_argument("--max-batch", type=int, default=32)
    parser.add_argument("--initialize", action="store_true", help="비어 있는 배포 루트에 기준 엔진 등록")
    args = parser.parse_args()
    try:
        report = build_and_deploy(args.bundle, args.root, trtexec=args.trtexec,
                                  initialize_baseline=args.initialize, batch_size=args.max_batch)
    except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"TensorRT 교체 거부: {exc}\n")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""저장된 첫 관측에 결측과 경계 오차를 따로 주입해 첫 판단만 비교한다."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from config import load_config
from replay_rgbd import Replay
from sim2real import fingerprint


def variants(depth, masks):
    yield "original", depth, masks
    if not len(masks):
        raise ValueError("시험할 마스크가 없습니다.")
    for radius in (2, 5):
        kernel = np.ones((2 * radius + 1,) * 2, np.uint8)
        core = np.stack([cv2.erode(m.astype(np.uint8), kernel).astype(bool) for m in masks])
        yield f"edge_depth_{radius}px", np.where((masks & ~core).any(axis=0), 0, depth), masks
        yield f"erode_mask_{radius}px", depth, core
    for i, mask in enumerate(masks):
        yield f"missing_depth_{i}", np.where(mask, 0, depth), masks
    yield "sparse_depth", np.where(np.random.default_rng(0).random(depth.shape) < 0.9, 0, depth), masks


def study(run):
    cfg = load_config((run / "workcell.yaml").resolve())
    meta = json.loads((run / "manifest.json").read_text())
    if meta["perception"] != "model" or meta["config_sha256"] != fingerprint(cfg):
        raise ValueError("모델 관측과 원래 설정이 필요합니다.")
    with np.load(run / "flow/perception/step_01.npz", allow_pickle=False) as data:
        for case, depth, masks in variants(data["depth_mm"], data["masks"]):
            row = Replay(cfg).step(depth, masks)
            yield {"case": case, **row}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    for result in study(parser.parse_args().run):
        print(json.dumps(result, ensure_ascii=False))

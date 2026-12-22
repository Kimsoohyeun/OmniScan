"""바코드 정답 라벨 수집기(vision/harvest.py)와 기준값 격리 규칙 단위 시험."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim_isaac.box_model import ean13
from sim_isaac.vision.dataset import Trial, View
from sim_isaac.vision.deploy import active_version, initialize, promote
from sim_isaac.vision.extractors import Embeddings, ExtractorSpec, sample_metadata, to_grayscale_rgb
from sim_isaac.vision.harvest import BarcodeHarvester, load_harvested_trials, valid_ean13


def _color_img(r: int, g: int, b: int, size: int = 16) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[:, :, 0] = r
    img[:, :, 1] = g
    img[:, :, 2] = b
    return img


def _mask(size: int = 16) -> np.ndarray:
    m = np.zeros((size, size), dtype=bool)
    m[2:size - 2, 2:size - 2] = True
    return m


class BarcodeHarvestTest(unittest.TestCase):
    def test_valid_ean13_checks_length_digits_and_checksum(self):
        code, _ = ean13(4)
        self.assertTrue(valid_ean13(code))
        bad_check = code[:-1] + str((int(code[-1]) + 1) % 10)
        self.assertFalse(valid_ean13(bad_check))
        self.assertFalse(valid_ean13(None))
        self.assertFalse(valid_ean13("12345"))
        self.assertFalse(valid_ean13("200000000004X"))

    def test_filters_and_counts_exclusions_by_reason(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "harvest"
            harvester = BarcodeHarvester(root)
            code0, _ = ean13(0)
            bad_code = code0[:-1] + str((int(code0[-1]) + 1) % 10)
            color = _color_img(210, 70, 60)
            mask = _mask()

            # 1) 바코드 실패 / 체크 숫자 오류
            r1 = harvester.collect(image=color, mask=mask, product=0, barcode=None,
                                   verdict="normal", damaged=False, camera="table", face="top")
            r2 = harvester.collect(image=color, mask=mask, product=0, barcode=bad_code,
                                   verdict="normal", damaged=False, camera="table", face="top")
            # 2) 판정 비정상
            r3 = harvester.collect(image=color, mask=mask, product=0, barcode=code0,
                                   verdict="item_damage", damaged=False, camera="table", face="top")
            # 3) 파손 있음
            r4 = harvester.collect(image=color, mask=mask, product=0, barcode=code0,
                                   verdict="normal", damaged=True, camera="table", face="top")
            # 4) 흑백 카메라 (mono 설정, 단일 채널, 3채널 동일)
            r5 = harvester.collect(image=color, mask=mask, product=0, barcode=code0,
                                   verdict="normal", damaged=False, camera="wrist", face="top",
                                   camera_mode="mono")
            r6 = harvester.collect(image=to_grayscale_rgb(color), mask=mask, product=0, barcode=code0,
                                   verdict="normal", damaged=False, camera="table", face="top")
            r7 = harvester.collect(image=np.full((16, 16), 100, dtype=np.uint8), mask=mask, product=0,
                                   barcode=code0, verdict="normal", damaged=False, camera="table", face="top")
            # 5) 마스크 비정상 (빈 마스크, 크기 불일치)
            r8 = harvester.collect(image=color, mask=np.zeros((16, 16), dtype=bool), product=0,
                                   barcode=code0, verdict="normal", damaged=False, camera="table", face="top")
            r9 = harvester.collect(image=color, mask=np.ones((8, 8), dtype=bool), product=0,
                                   barcode=code0, verdict="normal", damaged=False, camera="table", face="top")

            for out, expected in (
                (r1, "barcode_failed"), (r2, "barcode_failed"),
                (r3, "verdict_not_normal"), (r4, "damaged"),
                (r5, "non_color_camera"), (r6, "non_color_camera"), (r7, "non_color_camera"),
                (r8, "invalid_mask"), (r9, "invalid_mask"),
            ):
                self.assertFalse(out.saved)
                self.assertEqual(out.reason, expected)

            # 모두 통과한 정상 컬러 사진 1건 저장
            ok = harvester.collect(image=color, mask=mask, product=0, barcode=code0,
                                   verdict="normal", damaged=False, camera="inspect", face="bottom",
                                   timestamp="2026-12-22T05:00:00+00:00")
            self.assertTrue(ok.saved)
            self.assertIsNone(ok.reason)
            self.assertTrue(ok.record_path.is_file())

            # 재로딩해도 통계와 기록이 보존된다.
            reloaded = BarcodeHarvester(root)
            self.assertEqual(reloaded.saved_count, 1)
            self.assertEqual(reloaded.excluded_counts, {
                "barcode_failed": 2,
                "verdict_not_normal": 1,
                "damaged": 1,
                "non_color_camera": 3,
                "invalid_mask": 2,
            })

            trials = load_harvested_trials(root)
            self.assertEqual(len(trials), 1)
            self.assertEqual(trials[0].label, "product:0")
            self.assertEqual(trials[0].labeler, "harvest")
            self.assertEqual(trials[0].views[0].code, code0)


@unittest.skipUnless(all(find_spec(pkg) for pkg in ("torch", "onnx", "onnxruntime")),
                     "헤드 학습·ONNX 검증 의존성이 필요합니다.")
class HarvestHeadTrainIsolationTest(unittest.TestCase):
    def _make_turntable_trial(self, trial_id: str, label: str, tag: int) -> Trial:
        views = []
        for idx in range(4):
            h = f"{tag:02x}{idx:02x}" + "0" * 60
            views.append(View(90.0 * idx, Path(f"{trial_id}_{idx}.png"), Path(f"{trial_id}_{idx}_m.png"),
                              0.95, 0.95, None, h, h))
        return Trial(trial_id, label, "normal", None, "빈 턴테이블과의 색 차이", "color",
                     tuple(views), None, (), (), frozenset(v.image_hash for v in views))

    def test_calibration_threshold_excludes_harvest_samples_and_passes_deploy_gate(self):
        from sim_isaac.vision.head_train import train_and_export

        with TemporaryDirectory() as temp:
            root = Path(temp)
            # 턴테이블 등록 사진: 기존 상품 2종(각 3세션) + 신상품 1종(2세션)
            turntable = (
                self._make_turntable_trial("p0_a", "product:0", 1),
                self._make_turntable_trial("p0_b", "product:0", 2),
                self._make_turntable_trial("p0_c", "product:0", 3),
                self._make_turntable_trial("p1_a", "product:1", 4),
                self._make_turntable_trial("p1_b", "product:1", 5),
                self._make_turntable_trial("p1_c", "product:1", 6),
                self._make_turntable_trial("n2_a", "code:2000000000039", 7),
                self._make_turntable_trial("n2_b", "code:2000000000039", 8),
            )

            # 수집 사진 2건 (product:0)
            harvester = BarcodeHarvester(root / "harvest")
            code0, _ = ean13(0)
            harvester.collect(image=_color_img(200, 50, 40), mask=_mask(), product=0, barcode=code0,
                              verdict="normal", damaged=False, camera="inspect", face="top")
            harvester.collect(image=_color_img(195, 55, 45), mask=_mask(), product=0, barcode=code0,
                              verdict="normal", damaged=False, camera="inspect", face="side")
            harvested = load_harvested_trials(root / "harvest")
            self.assertEqual(len(harvested), 2)

            # 턴테이블 표본은 클래스별 일관된 단위 벡터, 수집 사진은 의도적으로 반대/직교에 가까운 벡터로 설정!
            # 만약 수집 사진이 calibrate(5백분위)에 섞이면 threshold가 급락하지만, 격리되면 정확히 동일해야 한다.
            spec = ExtractorSpec("test", 4, "a" * 64)
            base_vecs = {
                "product:0": np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32),
                "product:1": np.array([0.0, 1.0, 0.05, 0.0], dtype=np.float32),
                "code:2000000000039": np.array([0.0, 0.0, 1.0, 0.05], dtype=np.float32),
            }
            all_trials = turntable + harvested
            samples = sample_metadata(all_trials)
            vectors = []
            for idx, s in enumerate(samples):
                if s.trial_id.startswith("harvest/"):
                    # 턴테이블 product:0과 코사인이 매우 낮은(약 0.1) 벡터: calibrate에 섞이면 기준값이 무너진다.
                    v = np.array([0.1, 0.0, 0.0, 1.0], dtype=np.float32)
                else:
                    v = base_vecs[s.label].copy()
                    v[3] += 0.01 * (idx % 5)
                vectors.append(v / np.linalg.norm(v))
            embeddings = Embeddings(spec, samples, np.stack(vectors).astype(np.float32))

            # 1) 턴테이블만으로 v1 기준 모델 학습 및 배포 초기화
            v1_dir = root / "v1"
            m_v1 = train_and_export(turntable, embeddings, v1_dir, seed=42, eval_fraction=0.34, probe=False)
            deploy_root = root / "deploy"
            self.assertTrue(initialize(deploy_root, v1_dir).accepted)

            # 2) 신상품 추가 v2를 (a) 턴테이블 단독 vs (b) harvest_trials 포함 vs (c) trials에 직접 혼합으로 각각 학습
            v2_plain = root / "v2_plain"
            v2_harvest = root / "v2_harvest"
            v2_mixed = root / "v2_mixed"
            m_plain = train_and_export(turntable, embeddings, v2_plain, base=v1_dir, seed=42, eval_fraction=0.34, probe=False)
            m_harvest = train_and_export(turntable, embeddings, v2_harvest, base=v1_dir, seed=42, eval_fraction=0.34,
                                         probe=False, harvest_trials=harvested)
            m_mixed = train_and_export(turntable + harvested, embeddings, v2_mixed, base=v1_dir, seed=42, eval_fraction=0.34,
                                       probe=False)

            # 미등록 거부 기준값(5백분위)과 보정 표본 수는 수집 사진 유무와 무관하게 정확히 일치해야 한다!
            self.assertEqual(m_harvest["appearance_reject"]["threshold"], m_plain["appearance_reject"]["threshold"])
            self.assertEqual(m_harvest["appearance_reject"]["calibration_views"], m_plain["appearance_reject"]["calibration_views"])
            self.assertEqual(m_mixed["appearance_reject"]["threshold"], m_plain["appearance_reject"]["threshold"])
            self.assertEqual(m_mixed["appearance_reject"]["calibration_views"], m_plain["appearance_reject"]["calibration_views"])
            self.assertEqual(m_harvest["harvest_views"], 2)
            self.assertEqual(m_harvest["eval_set_sha256"], m_plain["eval_set_sha256"])

            # 수집 사진이 포함된 후보 v2도 기존 deploy.py 승격 게이트를 그대로 통과한다.
            decision = promote(deploy_root, v2_harvest)
            self.assertTrue(decision.accepted, decision.reasons)
            self.assertEqual(active_version(deploy_root), "v2")


if __name__ == "__main__":
    unittest.main()

"""축 2 분류 헤드의 교체 가드와 오프라인 학습 왕복 시험."""

import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sim_isaac.vision.deploy import (APPEARANCE_FILENAME, SCHEMA_VERSION, active_version, initialize,
                                     promote, rollback, sha256_file)


class PromotionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.deploy = self.root / "deploy"
        self.v1 = self.make_bundle("v1")
        self.v2 = self.make_bundle("v2")
        self.assertTrue(initialize(self.deploy, self.v1).accepted)

    def make_bundle(self, version):
        bundle = self.root / version
        bundle.mkdir()
        onnx = bundle / "head.onnx"
        onnx.write_bytes(version.encode())
        appearance = bundle / APPEARANCE_FILENAME
        appearance.write_bytes(version.encode())
        candidate = version == "v2"
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "appearance_reject": {"q": 0.84, "h": 0.8, "threshold": (0.84 + 0.8) / 2, "calibration_views": 20,
                                  "sha256": sha256_file(appearance)},
            "model_version": version,
            "backbone": {"name": "test", "dim": 4, "spec_hash": "a" * 64},
            "classes": ["product:0", "product:1"] + (["code:1"] if candidate else []),
            "onnx_filename": "head.onnx",
            "onnx_sha256": sha256_file(onnx),
            "opset": 17,
            "new_labels": ["code:1"] if candidate else [],
            "eval_kind": {"product:0": "independent_trial", "product:1": "none",
                          **({"code:1": "within_session"} if candidate else {})},
            "sample_assignments": {"0" * 64: "train", "1" * 64: "eval",
                                   **({"2" * 64: "eval", "3" * 64: "train"} if candidate else {})},
            "eval_set_sha256": ("c" if candidate else "b") * 64,
            "metrics": {
                "old_accuracy": 0.98 if candidate else 1.0, "new_recall": 0.8 if candidate else 0.0,
                "max_abs_diff": 1e-4, "top1_match": 1.0,
            },
            "train_trials": 3 if candidate else 2,
            "eval_trials": 3,
        }
        if candidate:
            manifest["base_version"] = "v1"
            manifest["base_onnx_sha256"] = sha256_file(self.v1 / "head.onnx")
            manifest["base_metrics"] = {
                "old_accuracy": 1.0, "new_recall": 0.0,
                "old_by_class": {"product:0": {"correct": 100, "total": 100, "recall": 1.0},
                                 "product:1": {"correct": 0, "total": 0, "recall": None}},
                "new_by_class": {"code:1": {"correct": 0, "total": 5, "recall": 0.0}},
            }
            manifest["metrics"].update(
                old_by_class={"product:0": {"correct": 98, "total": 100, "recall": 0.98},
                              "product:1": {"correct": 0, "total": 0, "recall": None}},
                new_by_class={"code:1": {"correct": 4, "total": 5, "recall": 0.8}},
            )
        self.write_manifest(bundle, manifest)
        return bundle

    def write_manifest(self, bundle, manifest):
        (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def candidate_manifest(self):
        return json.loads((self.v2 / "manifest.json").read_text(encoding="utf-8"))

    def assert_rejected(self, reason):
        decision = promote(self.deploy, self.v2)
        self.assertFalse(decision.accepted)
        self.assertIn(reason, " ".join(decision.reasons))
        self.assertEqual(active_version(self.deploy), "v1")

    def test_each_backbone_field_must_match(self):
        original = self.candidate_manifest()
        for field, value in (("name", "other"), ("dim", 8), ("spec_hash", "b" * 64)):
            with self.subTest(field=field):
                manifest = {**original, "backbone": {**original["backbone"], field: value}}
                self.write_manifest(self.v2, manifest)
                self.assert_rejected("백본")

    def test_onnx_digest_and_existence_are_checked(self):
        onnx = self.v2 / "head.onnx"
        onnx.write_bytes(b"corrupt")
        self.assert_rejected("SHA256")
        onnx.unlink()
        self.assert_rejected("head.onnx")

    def test_appearance_digest_and_existence_are_checked(self):
        appearance = self.v2 / APPEARANCE_FILENAME
        appearance.write_bytes(b"corrupt")
        self.assert_rejected("SHA256")
        appearance.unlink()
        self.assert_rejected(APPEARANCE_FILENAME)

    def test_quality_gate_rejects_below_threshold(self):
        original = self.candidate_manifest()
        for name, value, reason in (
            ("new_recall", 0.79, "재현율"),
            ("old_accuracy", 0.979, "정확도"),
            ("max_abs_diff", 2e-4, "동등성"),
            ("top1_match", 0.99, "동등성"),
            ("max_abs_diff", float("nan"), "동등성"),
        ):
            with self.subTest(metric=name):
                manifest = {**original, "metrics": {**original["metrics"], name: value}}
                self.write_manifest(self.v2, manifest)
                self.assert_rejected(reason)

    def test_candidate_must_improve_new_recall(self):
        manifest = self.candidate_manifest()
        manifest["base_metrics"]["new_recall"] = 0.8
        manifest["base_metrics"]["new_by_class"]["code:1"].update(correct=4, recall=0.8)
        self.write_manifest(self.v2, manifest)
        self.assert_rejected("향상")

    def test_old_class_drop_is_rejected_even_within_overall_drop(self):
        manifest = self.candidate_manifest()
        manifest["eval_kind"]["product:1"] = "within_session"
        manifest["base_metrics"]["old_by_class"]["product:1"].update(correct=2, total=2, recall=1.0)
        manifest["metrics"]["old_by_class"]["product:0"].update(correct=100, recall=1.0)
        manifest["metrics"]["old_by_class"]["product:1"].update(total=2, recall=0.0)
        self.write_manifest(self.v2, manifest)
        self.assert_rejected("product:1")

    def test_base_onnx_must_match_active_bundle(self):
        manifest = self.candidate_manifest()
        manifest["base_onnx_sha256"] = "f" * 64
        self.write_manifest(self.v2, manifest)
        self.assert_rejected("기준 모델이 활성 버전과 다릅니다")

    def test_new_labels_must_match_added_classes(self):
        manifest = self.candidate_manifest()
        manifest["new_labels"] = ["product:1"]
        self.write_manifest(self.v2, manifest)
        self.assert_rejected("신상품 목록")

    def test_sample_assignments_must_extend_active_bundle(self):
        manifest = self.candidate_manifest()
        manifest["sample_assignments"]["1" * 64] = "train"
        self.write_manifest(self.v2, manifest)
        self.assert_rejected("학습·평가 배정")

    def test_midpoint_manifest_rejects_inconsistent_calibration(self):
        original = self.candidate_manifest()
        for change in ({"threshold": 0.85}, {"q": None}, {"h": None}, {"h": 1.01},
                       {"q": True}, {"calibration_views": 0}):
            with self.subTest(change=change):
                manifest = {**original, "appearance_reject": {**original["appearance_reject"], **change}}
                self.write_manifest(self.v2, manifest)
                self.assert_rejected("외관 판정 기준값")

    def test_percentile_schema_can_still_be_promoted(self):
        manifest = self.candidate_manifest()
        manifest["schema_version"] = 3
        policy = manifest["appearance_reject"]
        policy["threshold"] = policy.pop("q")
        del policy["h"]
        self.write_manifest(self.v2, manifest)
        self.assertTrue(promote(self.deploy, self.v2).accepted)

    def test_legacy_manifest_is_rejected(self):
        manifest = self.candidate_manifest()
        manifest["schema_version"] = 2
        self.write_manifest(self.v2, manifest)
        self.assert_rejected(f"스키마 {SCHEMA_VERSION}로 다시 학습")

    def test_promotion_and_rollback_restore_active_version_and_history(self):
        self.assertTrue(promote(self.deploy, self.v2).accepted)
        self.assertEqual(active_version(self.deploy), "v2")
        self.assertEqual((self.deploy / "versions/v2/head.onnx").read_bytes(), b"v2")
        self.assertTrue(rollback(self.deploy).accepted)
        self.assertEqual(active_version(self.deploy), "v1")
        history = (self.deploy / "history.jsonl").read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in history]
        self.assertEqual(events[1]["eval_kind"]["code:1"], "within_session")
        self.assertEqual([(event["action"], event["to"]) for event in events],
                         [("initialize", "v1"), ("promote", "v2"), ("rollback", "v1")])

    def test_rollback_checks_previous_version_integrity(self):
        self.assertTrue(promote(self.deploy, self.v2).accepted)
        (self.deploy / "versions/v1/head.onnx").write_bytes(b"corrupt")
        self.assertFalse(rollback(self.deploy).accepted)
        self.assertEqual(active_version(self.deploy), "v2")

    def test_jetson_checks_reference_before_activating_engine(self):
        import numpy as np

        from sim_isaac.vision.jetson_trt import build_and_deploy

        for bundle, width in ((self.v1, 2), (self.v2, 3)):
            path = bundle / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            probe = bundle / "ref_probe.npz"
            np.savez(probe, features=np.ones((2, 4), dtype=np.float32),
                     logits=np.tile(np.arange(width), (2, 1)))
            manifest["probe_sha256"] = sha256_file(probe)
            self.write_manifest(bundle, manifest)

        width, wrong = 2, False

        def trtexec(command, **kwargs):
            args = dict(arg[2:].split("=", 1) for arg in command[1:] if "=" in arg)
            if "saveEngine" in args:
                self.assertIn("--fp16", command)
                self.assertEqual(args["maxShapes"], "features:1x4")
                Path(args["saveEngine"]).write_bytes(b"engine")
            else:
                self.assertEqual(args["shapes"], "features:1x4")
                input_path = Path(args["loadInputs"].split(":", 1)[1])
                np.testing.assert_array_equal(np.fromfile(input_path, dtype="<f4"), [1, 1, 1, 1])
                values = list(range(width))
                if wrong:
                    values.reverse()
                Path(args["exportOutput"]).write_text(json.dumps([
                    {"name": "logits", "dimensions": str((1, width)), "values": values},
                ]), encoding="utf-8")

        root = self.root / "jetson"
        with patch("sim_isaac.vision.jetson_trt.subprocess.run", side_effect=trtexec):
            self.assertTrue(build_and_deploy(self.v1, root, batch_size=1, initialize_baseline=True)["accepted"])
            width, wrong = 3, True
            with self.assertRaisesRegex(ValueError, "참조 검증 실패"):
                build_and_deploy(self.v2, root, batch_size=1)
            self.assertEqual(active_version(root), "v1")
            wrong = False
            result = build_and_deploy(self.v2, root, batch_size=1)
            self.assertTrue(result["accepted"])
            self.assertEqual(result["trt"]["top1_match"], 1.0)
            self.assertEqual(active_version(root), "v2")
            self.assertTrue((root / "versions/v2/head.engine").is_file())


class DependencyTest(unittest.TestCase):
    def test_deploy_and_jetson_import_without_learning_or_simulator(self):
        subprocess.run([sys.executable, "-c", """
import sys
from importlib.abc import MetaPathFinder

class Block(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"omni", "isaacsim", "flow", "torch", "onnx",
                                     "onnxruntime", "numpy"} or fullname == "sim_isaac.flow":
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
import sim_isaac.vision.deploy
import sim_isaac.vision.jetson_trt
"""], check=True)


@unittest.skipUnless(all(find_spec(name) is not None for name in ("torch", "onnx", "onnxruntime")),
                     "torch·onnx·onnxruntime 설치 환경에서 실행")
class TrainingTest(unittest.TestCase):
    def test_incremental_train_export_promote_and_rollback(self):
        import numpy as np
        import onnx
        import torch

        from sim_isaac.vision.dataset import Trial, View
        from sim_isaac.vision.extractors import Embeddings, ExtractorSpec, sample_metadata
        from sim_isaac.vision.head_train import train_and_export
        from sim_isaac.vision.unknown import load_matcher

        def trial(trial_id, label, n=1):
            views = tuple(
                View(angle, Path(), Path(), 1, 1, None,
                     hashlib.sha256(f"{trial_id}-{angle}".encode()).hexdigest(), "mask")
                for angle in range(0, 30 * n, 30)
            )
            return Trial(trial_id, label, "", None, "", "", views, None, (), (),
                         frozenset(view.image_hash for view in views))

        labels = ("product:0", "product:1", "code:1", "code:2")
        registered = (trial("old-a", labels[0]), trial("old-b", labels[0]), trial("rare", labels[1]))
        single = trial("new-a", labels[2], 12)
        extra = trial("new-b", labels[2], 12)
        next_product = (trial("next-a", labels[3]), trial("next-b", labels[3]))
        all_trials = registered + (single, extra) + next_product
        # 캐시는 학습·평가 순서와 무관하며 아직 쓰지 않는 상품도 포함할 수 있다.
        samples = sample_metadata(all_trials)[::-1]
        vectors = np.eye(4, dtype=np.float32)[[labels.index(sample.label) for sample in samples]]
        embeddings = Embeddings(ExtractorSpec("test", 4, "a" * 64), samples, vectors)

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        with TemporaryDirectory() as temp:
            outputs, deployment = Path(temp) / "models", Path(temp) / "deploy"
            v1, v2, v3 = (outputs / name for name in ("v1", "v2", "v3"))
            baseline = train_and_export(all_trials, embeddings, v1)
            self.assertEqual(baseline["eval_kind"], dict(zip(labels[:2], ("independent_trial", "none"))))
            self.assertTrue(initialize(deployment, v1).accepted)
            first = train_and_export(registered + (single,), embeddings, v2,
                                     base=deployment / "versions/v1", new_labels=["code:1"])
            held = [view.angle for view in single.views
                    if first["sample_assignments"][view.image_hash] == "eval"]
            self.assertEqual(held, [0, 90, 180])
            self.assertEqual(first["base_metrics"]["new_recall"], 0)
            self.assertEqual(first["metrics"]["new_recall"], 1)
            decision = promote(deployment, v2)
            self.assertTrue(decision.accepted, decision.reasons)
            self.assertEqual(decision.eval_kind["code:1"], "within_session")
            second = train_and_export(all_trials, embeddings, v3, base=deployment / "versions/v2")
            self.assertEqual(second["model_version"], "v3")
            self.assertEqual(second["classes"], list(labels))
            self.assertEqual(second["eval_kind"]["code:1"], "within_session")
            self.assertEqual(second["eval_kind"]["code:2"], "independent_trial")
            for key, value in first["sample_assignments"].items():
                self.assertEqual(second["sample_assignments"][key], value)
            self.assertEqual(second["base_metrics"]["old_by_class"]["code:1"]["recall"], 1)
            self.assertEqual(second["metrics"]["old_by_class"]["product:1"]["recall"], None)
            self.assertTrue(promote(deployment, v3).accepted)
            self.assertEqual(active_version(deployment), "v3")
            self.assertTrue(rollback(deployment).accepted)
            self.assertEqual(active_version(deployment), "v2")

            for manifest in (baseline, first, second):
                self.assertLessEqual(manifest["metrics"]["max_abs_diff"], 1e-4)
                self.assertEqual(manifest["metrics"]["top1_match"], 1)
            self.assertEqual(first["metrics"]["old_accuracy_delta_pp"], 0)
            self.assertEqual(first["metrics"]["appearance_false_reject"]["rate"], 1)
            self.assertEqual(second["appearance_reject"]["calibration_views"], 9 + 12)
            self.assertEqual(second["metrics"]["appearance_false_reject"]["rate"], 0)
            matcher = load_matcher(deployment / "versions/v3")
            self.assertEqual(matcher.predict([0, 0, 1, 0]).label, "code:1")
            self.assertIsNone(matcher.predict([-1, -1, -1, -1]).label)
            model = onnx.load(v3 / "head.onnx")
            self.assertEqual(model.opset_import[0].version, 17)
            batch, features = model.graph.input[0].type.tensor_type.shape.dim
            self.assertEqual((batch.dim_param, features.dim_value), ("batch", 4))

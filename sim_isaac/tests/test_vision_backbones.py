from dataclasses import replace
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim_isaac.vision import extractors


class BackboneRegistryTest(unittest.TestCase):
    def test_metadata_without_loading_models(self):
        dimensions = {
            "resnet18-hsv": 704,
            "resnet18": 512,
            "dinov2-small": 384,
            "dinov2-small-hsv": 576,
        }
        self.assertEqual(extractors.BACKBONE_NAMES, tuple(dimensions))
        hashes = set()
        for name, dim in dimensions.items():
            extractor = extractors.get_extractor_class(name)
            self.assertEqual((extractor.name, extractor.dim), (name, dim))
            self.assertRegex(extractor.spec_hash, r"^[0-9a-f]{64}$")
            hashes.add(extractor.spec_hash)
        self.assertEqual(len(hashes), len(dimensions))
        self.assertEqual(extractors.get_extractor_class("resnet18-hsv").spec_hash,
                         "1a20e4d3640d9eb4812781018290486d2fd40101bb74ccf1b58473a2058b39f5")
        with self.assertRaises(ValueError):
            extractors.get_extractor_class("unknown")

    def test_offline_modules_import_without_heavy_dependencies(self):
        result = subprocess.run([sys.executable, "-c", """
import sys
from sim_isaac.vision import extractors, compare_backbones

blocked = {'omni', 'isaacsim', 'flow', 'torch', 'torchvision',
           'transformers', 'onnx', 'onnxruntime', 'matplotlib'}
loaded = {name for name in sys.modules if name.split('.')[0] in blocked or name == 'sim_isaac.flow'}
assert not loaded, loaded
"""], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class ComparisonMetricsTest(unittest.TestCase):
    def test_cosine_margins(self):
        from sim_isaac.vision.compare_backbones import cosine_margins

        margins = cosine_margins(np.array([0.4, 0.8, 1.0]), np.array([0.1, 0.2, 0.6]))
        self.assertAlmostEqual(margins["median_gap"], 0.6)
        self.assertAlmostEqual(margins["worst_margin"], -0.2)

    def test_trial_pairing_uses_id_and_one_vote_per_trial(self):
        from sim_isaac.vision.compare_backbones import pair_trials

        baseline = {"a": {"accuracy": 0.5, "min_correct_similarity": 0.75},
                    "b": {"accuracy": 1.0, "min_correct_similarity": 0.3},
                    "c": {"accuracy": 1.0, "min_correct_similarity": 0.5}}
        candidate = {"c": {"accuracy": 1.0, "min_correct_similarity": 0.5},
                     "a": {"accuracy": 1.0, "min_correct_similarity": 0.7},
                     "b": {"accuracy": 1.0, "min_correct_similarity": 0.6}}
        for scores in (baseline, candidate):
            for row in scores.values():
                row["accuracy_with_size"] = 1.0
        self.assertEqual(pair_trials(baseline, candidate), {
            "accuracy": {"wins": 1, "losses": 0, "ties": 2},
            "accuracy_with_size": {"wins": 0, "losses": 0, "ties": 3},
            "min_correct_similarity": {"wins": 1, "losses": 1, "ties": 1},
        })
        with self.assertRaises(ValueError):
            pair_trials(baseline, {"a": candidate["a"]})

    def test_trial_minimum_uses_nearest_correct_class_even_when_top1_is_wrong(self):
        from sim_isaac.vision.compare_backbones import trial_scores
        from sim_isaac.vision.dataset import Trial, TrialSplit, View
        from sim_isaac.vision.eval_baseline import evaluate_gallery

        view = View(0.0, Path("unused.png"), Path("unused.png"), 1.0, 1.0, None, "image", "mask")
        train_a = Trial("train-a", "a", "normal", None, "test", "test",
                        (view,), None, (), (), frozenset())
        train_b = replace(train_a, trial_id="train-b", label="b")
        trial_a = replace(train_a, trial_id="eval-a", views=(view, replace(view, angle=90.0)))
        trial_b = replace(train_b, trial_id="eval-b")
        split = TrialSplit((train_a, train_b), (trial_a, trial_b))
        vectors = np.array([[1, 0], [0, 1], [1, 0], [3, 4], [0, 1]], dtype=np.float32)
        features = extractors.Embeddings(extractors.ExtractorSpec("test", 2, "test"),
                                         extractors.sample_metadata(split.train + split.evaluation), vectors)
        gallery = evaluate_gallery(split, features, {"a": (80, 40, 40), "b": (60, 40, 40)})
        scores = trial_scores(split, gallery)
        self.assertEqual(scores["eval-a"]["accuracy"], 0.5)
        self.assertEqual(scores["eval-a"]["accuracy_with_size"], 1.0)
        self.assertAlmostEqual(scores["eval-a"]["min_correct_similarity"], 0.6)
        self.assertEqual(scores["eval-b"]["min_correct_similarity"], 1.0)


@unittest.skipUnless(all(find_spec(package) for package in ("torch", "transformers", "onnx", "onnxruntime")),
                     "DINOv2 ONNX 검증 의존성이 필요합니다.")
class DinoV2OnnxTest(unittest.TestCase):
    def test_fixed_224_onnx_matches_pytorch(self):
        from huggingface_hub import try_to_load_from_cache

        from sim_isaac.vision.compare_backbones import export_verify_dinov2

        cls = extractors.DinoV2SmallExtractor
        allow_download = os.environ.get("OMNISCAN_TEST_DOWNLOAD_WEIGHTS") == "1"
        if not allow_download and not all(
            isinstance(try_to_load_from_cache(cls.model_id, name, revision=cls.revision), str)
            for name in ("config.json", "model.safetensors")
        ):
            self.skipTest("가중치 캐시 또는 OMNISCAN_TEST_DOWNLOAD_WEIGHTS=1이 필요합니다.")
        extractor = cls(local_files_only=not allow_download)
        torch = extractor.torch
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(2)
        rng = np.random.default_rng(42)
        mask = np.zeros((32, 50), dtype=bool)
        mask[4:26, 6:40] = True
        mask[10:14, 10:16] = False
        pixels = [(rng.integers(0, 256, (32, 50, 3), dtype=np.uint8), mask) for _ in range(5)]
        with TemporaryDirectory() as directory:
            result = export_verify_dinov2(extractor, Path(directory) / "dinov2_small.onnx", pixels, threads=2)
        self.assertEqual(result["samples"], 5)
        self.assertGreaterEqual(result["min_cosine"], 0.9999)

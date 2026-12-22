"""저장된 촬영만으로 외관 데이터셋과 평가 경로를 검증한다."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from sim_isaac.vision.dataset import load_dataset


class OfflineVisionTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def write_trial(self, run, pixels, *, kind="color", product=1, result="item_damage", code=None):
        trial = self.root / run / "stage3" / "pile1"
        trial.mkdir(parents=True)
        views = []
        for index, pixel in enumerate(pixels):
            filename = f"view{index:02}.png"
            rgb = np.full((8, 9, 3), pixel, dtype=np.uint8)
            mask = np.full(rgb.shape[:2], 255, dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(trial / filename), rgb))
            self.assertTrue(cv2.imwrite(str(trial / f"view{index:02}_mask.png"), mask))
            views.append({
                "angle": 30 * index,
                "image": f"out/old_run/stage3/pile1/{filename}",
                "bbox": [0, 0, 8, 7],
                "iou": 0.8,
                ("iou_depth" if kind == "color" else "iou_color"): 0.6,
                "code": code,
            })
        labeler = "빈 턴테이블과의 색 차이" if kind == "color" else "빈 턴테이블과의 깊이 차이"
        (trial / "label.json").write_text(json.dumps({
            "box": "pile1", "result": result, "product": product,
            "code": code, "views": views, "labeler": labeler,
        }), encoding="utf-8")
        return trial

    def test_loads_both_label_formats_and_maps_wrist_to_box(self):
        color = self.write_trial("color", [1])
        self.write_trial("depth", [2], kind="depth", product=None,
                         result="new_product", code="2000000000039")
        self.write_trial("hold", [3], product=None, result="hold")
        wrist = color.parents[1] / "wrist"
        wrist.mkdir()
        for name in ("01_pile1_up_top.jpg", "01_pile1_up_top_flat.png", "02_pile10_up_top.jpg"):
            (wrist / name).touch()
        (color.parents[1] / "summary.json").write_text(json.dumps({
            "outcomes": [{"box": "pile1", "damage": "crushed"}],
        }), encoding="utf-8")

        dataset = load_dataset(self.root)
        a, b = dataset.trials
        self.assertEqual((a.label, b.label), ("product:1", "code:2000000000039"))
        self.assertEqual((a.mask_kind, b.mask_kind), ("color", "depth"))
        self.assertEqual((a.views[0].iou_color, a.views[0].iou_depth), (0.8, 0.6))
        self.assertEqual((b.views[0].iou_color, b.views[0].iou_depth), (0.6, 0.8))
        self.assertEqual(a.damage_kind, "crushed")
        self.assertEqual(a.views[0].image, color / "view00.png")
        self.assertEqual([p.name for p in a.wrist], ["01_pile1_up_top.jpg", "01_pile1_up_top_flat.png"])
        self.assertIsNone(b.wrist)
        self.assertEqual(dataset.excluded, {"hold": 1})

    def test_deduplicates_identical_pixels_and_batches_with_same_seed_and_box(self):
        a = self.write_trial("a", [10, 20])
        b = self.write_trial("backup/renamed", [20, 10])
        # Re-encoded PNG has different bytes but identical pixels.
        image = b / "view00.png"
        self.assertTrue(cv2.imwrite(str(image), cv2.imread(str(image)), [cv2.IMWRITE_PNG_COMPRESSION, 0]))
        self.assertNotEqual(image.read_bytes(), (a / "view01.png").read_bytes())
        for run, pixel in (("flow_trial_04", 30), ("trials/code_v1/flow_trial_04", 40)):
            folder = self.write_trial(run, [pixel])
            path = folder / "label.json"
            label = json.loads(path.read_text())
            label["views"][0]["image"] = "out/flow_trial_04/stage3/pile1/view00.png"
            path.write_text(json.dumps(label))

        dataset = load_dataset(self.root)
        self.assertEqual((dataset.scanned, dataset.duplicates, len(dataset.trials)), (4, 2, 2))
        self.assertEqual(dataset.identical_content_duplicates, 1)
        self.assertEqual(dataset.trials[0].aliases, ("backup/renamed/stage3/pile1",))
        self.assertEqual(len(dataset.trials[1].image_hashes), 2)

    def test_split_blocks_shared_images_and_keeps_singletons_in_train(self):
        from sim_isaac.vision.dataset import split_trials

        self.write_trial("a", [1, 2])
        self.write_trial("b", [2, 3])
        self.write_trial("c", [3, 4])
        self.write_trial("d", [5])
        self.write_trial("e", [6])
        self.write_trial("f", [7], product=2)
        dataset = load_dataset(self.root)
        split = split_trials(dataset, seed=42, eval_fraction=0.5)
        self.assertEqual(split, split_trials(dataset, seed=42, eval_fraction=0.5))
        self.assertTrue(split.evaluation)
        self.assertEqual(split.train_only_classes, ("product:2",))
        self.assertEqual(len(split.train) + len(split.evaluation), 6)
        self.assertFalse({t.trial_id for t in split.train} & {t.trial_id for t in split.evaluation})
        train_hashes = set().union(*(t.image_hashes for t in split.train))
        eval_hashes = set().union(*(t.image_hashes for t in split.evaluation))
        self.assertFalse(train_hashes & eval_hashes)

    def test_embedding_cache_validates_backbone_and_round_trips(self):
        from sim_isaac.vision.extractors import FeatureExtractor, embed, load_cache, save_cache

        class TinyExtractor:
            name = "fixture"
            dim = 2
            spec_hash = "fixture-v1"

            def extract(self, rgb, mask):
                return np.array([rgb[mask].mean(), 1], dtype=np.float32)

        self.write_trial("a", [10, 20])
        trials = load_dataset(self.root).trials
        extractor = TinyExtractor()
        self.assertIsInstance(extractor, FeatureExtractor)
        cache = self.root / "vectors.npz"
        embeddings = embed(trials, extractor)
        save_cache(cache, embeddings)
        restored = load_cache(cache, extractor)
        np.testing.assert_array_equal(restored.vectors, [[10, 1], [20, 1]])
        self.assertEqual(embeddings.spec, restored.spec)
        self.assertEqual(embeddings.samples, restored.samples)
        self.assertEqual(restored.samples[1].label, "product:1")
        self.assertEqual(restored.samples[1].angle, 30)
        self.assertEqual(restored.samples[1].damage_kind, None)
        extractor.spec_hash = "fixture-v2"
        with self.assertRaisesRegex(ValueError, "백본"):
            load_cache(cache, extractor)

    def test_embed_grayscale_converts_query_images_to_monochrome_rgb(self):
        from sim_isaac.vision.extractors import embed_grayscale, is_monochrome

        seen_mono = []

        class ColorCheckExtractor:
            name = "fixture"
            dim = 2
            spec_hash = "fixture-v1"

            def extract(self, rgb, mask):
                seen_mono.append(is_monochrome(rgb))
                return np.array([float(rgb[..., 0].mean()), float(rgb[..., 2].mean())], dtype=np.float32)

        trial = self.root / "rgb_run" / "stage3" / "pile1"
        trial.mkdir(parents=True)
        rgb = np.zeros((8, 9, 3), dtype=np.uint8)
        rgb[:, :, 2] = 200  # BGR 기준 빨강 채널
        mask = np.full(rgb.shape[:2], 255, dtype=np.uint8)
        self.assertTrue(cv2.imwrite(str(trial / "view00.png"), rgb))
        self.assertTrue(cv2.imwrite(str(trial / "view00_mask.png"), mask))
        (trial / "label.json").write_text(json.dumps({
            "box": "pile1", "result": "item_damage", "product": 1, "code": None,
            "labeler": "빈 턴테이블과의 색 차이",
            "views": [{"angle": 0, "image": "out/rgb_run/stage3/pile1/view00.png",
                       "bbox": [0, 0, 8, 7], "iou": 0.9, "iou_depth": 0.9, "code": None}],
        }), encoding="utf-8")
        trials = load_dataset(self.root).trials
        emb = embed_grayscale(trials, ColorCheckExtractor())
        self.assertEqual(seen_mono, [True])
        self.assertAlmostEqual(float(emb.vectors[0, 0]), float(emb.vectors[0, 1]))

    def test_gallery_reports_size_filter_and_cross_split_similarity(self):
        from sim_isaac.vision.dataset import TrialSplit
        from sim_isaac.vision.eval_baseline import evaluate
        from sim_isaac.vision.extractors import Embeddings, ExtractorSpec, sample_metadata

        self.write_trial("a", [1], product=0)
        self.write_trial("b", [2], product=1)
        self.write_trial("c", [3], product=0)
        a, b, c = load_dataset(self.root).trials
        split = TrialSplit((a, b), (c,))
        embeddings = Embeddings(ExtractorSpec("fixture", 2, "fixture-v1"),
                                sample_metadata((a, b, c)),
                                np.array([[0, 1], [1, 0], [1, 0]], dtype=np.float32))
        metrics = evaluate(split, embeddings, {"product:0": (40, 40, 40), "product:1": (50, 40, 40)})
        self.assertEqual(metrics["top1_without_size"]["correct"], 0)
        self.assertEqual(metrics["top1_with_size"]["correct"], 1)
        self.assertEqual(metrics["cosine_same_class"], {"pairs": 1, "min": 0, "median": 0, "max": 0})
        self.assertEqual(metrics["cosine_different_class"], {"pairs": 1, "min": 1, "median": 1, "max": 1})

    def test_vision_modules_import_without_simulator_or_flow(self):
        code = """
import importlib.abc
import sys

class BlockSimulator(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if set(fullname.split(".")) & {"omni", "isaacsim", "flow", "flow_line", "torch", "torchvision"}:
            raise AssertionError(fullname)

sys.meta_path.insert(0, BlockSimulator())
from sim_isaac.vision import dataset, extractors, eval_baseline
"""
        root = Path(__file__).resolve().parents[2]
        subprocess.run([sys.executable, "-c", code], cwd=root, check=True)

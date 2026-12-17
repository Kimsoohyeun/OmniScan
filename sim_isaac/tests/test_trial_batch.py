"""실험을 띄우지 않고 반복 실행의 격리와 실패 판정을 검증한다."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import trials


class FakeFlow:
    returncode = 0

    def __init__(self, cmd, **kwargs):
        root = Path(cmd[cmd.index("--out") + 1])
        root.mkdir()
        cfg = trials.load_config(cmd[cmd.index("--config") + 1])
        stats = dict(failed=0, dropped=0, input_boxes=len(cfg["pile"]), baseline=False,
                     stage1_only="--stage1-only" in cmd, stage1_pick_attempts=0, stage1_pick_successes=0,
                     lined_up_boxes=0, line_picks=0, human_removed=0, human_removed_boxes=[], perception="gt", no_push=False, human_remove=True)
        self.data = dict(stats=stats, outcomes=[], lined_up_ids=[])
        (root / "summary.json").write_text(json.dumps(self.data))
        (root / "log.jsonl").write_text(json.dumps({"kind": "끝", **stats}) + "\n")

    def poll(self):
        return self.returncode


class BatchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(trials, "KPI_OUT", self.root))
        self.enterContext(patch.object(trials.subprocess, "Popen", FakeFlow))
        self.enterContext(patch.object(trials, "make_pile", return_value=[dict(
            type="standard", product=0, barcode="top", xy=[0, 0], yaw=0, layer=0)]))
        self.enterContext(patch("builtins.print"))

    def batch(self, stage=True):
        return trials.run([12], 1, density="mid", condition="push", stage1_only=stage)

    def test_isolates_full_repeated_and_stage1(self):
        runs = [self.batch(), self.batch(False), self.batch()]
        self.assertEqual(len(set(runs)), 3)
        for i, root in enumerate(runs):
            self.assertTrue(trials.report_batch(root))
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["stage1_only"], i != 1)
            self.assertEqual(report["kpi"]["valid_runs"], 1)
            self.assertEqual(report["totals"]["unprocessed"], int(i == 1))

    def test_missing_inputs_and_truncated_logs_never_pass(self):
        for name in ["workcell_trial_12.yaml", "flow_12/summary.json", "flow_12/log.jsonl", "exit_12.json"]:
            with self.subTest(name=name):
                root = self.batch()
                (root / name).unlink()
                self.assertFalse(trials.report_batch(root))
                data = json.loads((root / "report.json").read_text())
                self.assertEqual(data["kpi"]["valid_runs"], 0)
                self.assertEqual(data["rows"][0]["seed"], 12)
                self.assertIn(name.split("/")[-1], data["rows"][0]["error"])

    def test_bad_json_wrong_mode_and_worker_error(self):
        for name, change in [
            ("flow_12/summary.json", lambda s: s[:-4]),
            ("flow_12/summary.json", lambda s: s.replace('"stage1_only": true', '"stage1_only": false')),
            ("flow_12/log.jsonl", lambda s: '{}\n'),
            ("workcell_trial_12.yaml", lambda s: s + "\n# changed\n"),
            ("exit_12.json", lambda s: '{"returncode": 1}'),
        ]:
            root = self.batch()
            p = root / name
            p.write_text(change(p.read_text()))
            self.assertFalse(trials.report_batch(root), name)

    def test_duplicate_empty_seeds_and_jobs(self):
        for seeds, jobs in [([1, 1], 1), ([], 1), ([1], 0)]:
            with self.assertRaises(ValueError):
                trials.run(seeds, jobs, density="mid")
        self.assertEqual(list(self.root.iterdir()), [])

    def test_swapped_summary_and_changed_log(self):
        for filename in ("summary.json", "log.jsonl"):
            root = self.batch()
            p = root / "flow_12" / filename
            p.write_text(p.read_text().replace('"failed": 0', '"failed": 1'))
            self.assertFalse(trials.report_batch(root))
            row, = json.loads((root / "report.json").read_text())["rows"]
            self.assertIn(filename, row["error"])

    def test_manifest_does_not_drop_requested_seed(self):
        root = self.batch()
        manifest = root / "batch.json"
        data = json.loads(manifest.read_text())
        data["seeds"] = [12, 13]
        manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "seed"):
            trials.report_batch(root)

    def test_missing_output_hashes_do_not_pass(self):
        root = self.batch()
        (root / "exit_12.json").write_text('{"returncode": 0}')
        self.assertFalse(trials.report_batch(root))

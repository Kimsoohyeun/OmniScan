"""CAD 없이도 카탈로그와 설치 기준을 확인한다."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import yaml

from sim_isaac.cad import specs
from sim_isaac.cad.order import ORDER_FILENAME, ZIP_FILENAME, order_table, write_order

HAS_CAD = all(importlib.util.find_spec(module) for module in ("build123d", "trimesh", "rtree"))


class CadSpecsTests(unittest.TestCase):
    def test_height_datum(self):
        config_path = Path(__file__).resolve().parents[1] / "workcell_line.yaml"
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.assertEqual(specs.BELT_Z, 75)
        self.assertEqual(tuple(raw + lift for raw, lift in zip((58, 35), specs.CRADLE_LIFT)), (75, 75))
        self.assertEqual(specs.ARM_Z, 125)
        self.assertEqual(specs.ARM_AXES_X, tuple(config[name]["axis_xy"][0] for name in ("arm1", "arm2")))
        self.assertEqual(specs.TABLE_Z, 95)
        self.assertEqual(specs.TABLE_BOTTOM - specs.TABLE_HOUSING_LIMIT, 2)
        self.assertEqual(specs.TABLE_Z, specs.BELT_Z + config["turntable"]["height"])
        self.assertEqual(specs.ACRYLIC_Z, specs.BELT_Z + config["cameras"]["inspect"]["plate_z"])
        self.assertEqual(specs.LENS_Z, specs.BELT_Z + config["cameras"]["inspect"]["eye"][2])
        self.assertAlmostEqual(specs.FLIP_FAR_Z, 96.26, places=2)
        self.assertEqual(-50 - specs.FLIP_RUNOUT - specs.FLIP_LENGTH / 2, config["flip_plate"]["center_xy"][1])

    def test_hardware_fit_variants(self):
        self.assertEqual(specs.PUSHER_SLOTS, (7.8, 8.2, 8.6, 9.0))
        self.assertEqual((len(specs.FINGER_GAUGE), specs.FINGER_GAUGE[0], specs.FINGER_GAUGE[-1]), (11, 7.4, 9.4))
        self.assertEqual(specs.CLEARANCE, {"M3": 3.4, "M4": 4.5, "M5": 5.5, "M6": 6.6})
        self.assertEqual(specs.MOTOR_FLATS, (3.0, 3.2, 3.4))
        self.assertLess(specs.BEARING_RING_PILOT, specs.BEARING_BORE)
        self.assertEqual(specs.BEARING_RING_IDS, (22.0, 22.15, 22.3))
        self.assertEqual(specs.BEARING_SPACER_LENGTH, 10)
        self.assertEqual(specs.MOTOR_OFFSET, 8)
        self.assertEqual(specs.MOTOR_EAR_PITCH, 35)
        self.assertEqual(specs.MOTOR_D_DEPTH, 7)
        self.assertLessEqual(next(part for part in specs.PARTS if part.key == "cradle").bounds[1], 25)

    def test_order_metadata_and_zip(self):
        files = [name for part in specs.PARTS for name in part.files]
        self.assertEqual(len(files), len(set(files)))
        for part in specs.PARTS:
            self.assertGreater(part.qty, 0)
            self.assertIn(part.orientation, specs.PRINT_ANGLES)
            for name in part.files:
                self.assertTrue(name.startswith(f"{part.number}_"))
                self.assertIn(f"_{part.qty}ea_{part.orientation}.", name)
        table = order_table(specs.PARTS, "세트 발주 보류")
        self.assertIn("M6×12 이하 볼트 사용, 나사 깊이 7.2 mm 주의", table)
        self.assertIn("TPU 95A", table)
        self.assertIn("0.2 mm", table)
        self.assertIn("07–09", table)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            parts = specs.PARTS[:2]
            for part in parts:
                for filename in part.files:
                    (path / filename).touch()
            write_order(path, parts, "세트 발주 보류")
            with ZipFile(path / ZIP_FILENAME) as archive:
                self.assertIsNone(archive.testzip())
                self.assertCountEqual(archive.namelist(), [ORDER_FILENAME, *files[:4]])


@unittest.skipUnless(HAS_CAD, "CAD 전용 설치 환경에서 실행")
class CadGeometryTests(unittest.TestCase):
    def test_nominal_assembly_clearances(self):
        from sim_isaac.cad.assembly import verify_assembly

        checks = verify_assembly()
        self.assertTrue(checks)
        self.assertEqual([check for check in checks if not check["passed"]], [])

    def test_round_trip_all_parametric_parts(self):
        from sim_isaac.cad.generate import export
        from sim_isaac.cad.models import build
        from sim_isaac.cad.verify_parts import audit

        with TemporaryDirectory() as directory:
            for part in specs.PARTS:
                with self.subTest(part=part.stem):
                    model = build(part)
                    stl, step = export(part, model, Path(directory))
                    result = audit(part, stl, step, model)
                    self.assertTrue(result["passed"], result["failures"])


if __name__ == "__main__":
    unittest.main()

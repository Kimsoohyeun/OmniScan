"""CAD 없이도 카탈로그와 설치 기준을 확인한다."""

import importlib.util
from math import hypot, radians, tan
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

    def test_layout_clearance_datums(self):
        self.assertAlmostEqual(specs.ARM2_STAND_Y, 167.5353, places=4)
        self.assertEqual(specs.FLIP_ORIGIN, (125, -75))
        table_side = specs.ARM_AXES_Y + specs.ARM1_NOTCH[1]
        ramp_side = specs.FLIP_ORIGIN[1] - specs.FLIP_NOTCH[1]
        for side in (table_side, -ramp_side):
            self.assertGreater(side - 3, 63)
        self.assertGreater(specs.FLIP_NOTCH[2], 52 + 3)
        self.assertEqual(specs.TRAY_CENTERS[2][1] - specs.TRAY_CENTERS[1][1], 76)
        self.assertGreater(-227 - (specs.TRAY_CENTERS[0][0] + 54) - 6, 0)
        self.assertGreater(specs.TRAY_CENTERS[1][0] - 54 - 213 - 6, 0)

    def test_table_camera_focus_and_sampling(self):
        self.assertLessEqual(next(part for part in specs.PARTS if part.key == "mast").bounds[2], 250)
        for spacer in specs.MAST_SPACER_HEIGHTS:
            _, lens_y, lens_z = specs.table_camera_position(spacer)
            back, height = lens_y - 170, lens_z - 95
            self.assertAlmostEqual(height / back, tan(radians(57)))
            nearest_corner = hypot(back - hypot(40, 20), height - 40)
            self.assertGreaterEqual(nearest_corner, 150)
            self.assertGreaterEqual(2592 * 0.33 / (2 * hypot(back, height) * tan(radians(38))), 2.3)
            belt_plane_projection = back - (back + hypot(40, 20)) * (height + 20) / (height - 40)
            self.assertGreater(belt_plane_projection, -120)

    def test_inner_race_spacer_order(self):
        spacers = [part for part in specs.PARTS if part.key == "spacer"]
        self.assertCountEqual([part.bounds for part in spacers],
                              [(12, 12, 10), (12, 12, 6), (12, 12, 2)])
        for part in spacers:
            self.assertEqual((part.material, part.fill, part.qty, part.orientation),
                             ("PETG", 100, 2, specs.FLAT))
            self.assertTrue(part.small)
            self.assertIn("M8×50", part.notes)

    def test_order_metadata_and_zip(self):
        files = [name for part in specs.PARTS for name in part.files]
        self.assertEqual((len(specs.PARTS), sum(part.qty for part in specs.PARTS)), (44, 73))
        self.assertFalse({"02", "19"} & {part.number for part in specs.PARTS})
        self.assertEqual(len(files), len(set(files)))
        for part in specs.PARTS:
            self.assertGreater(part.qty, 0)
            self.assertIn(part.orientation, specs.PRINT_ANGLES)
            for name in part.files:
                self.assertTrue(name.startswith(f"{part.number}_"))
                self.assertIn(f"_{part.qty}ea_{part.orientation}.", name)
        table = order_table(specs.PARTS, "세트 발주 보류")
        self.assertIn("발주 44종, 총 73개 (STL 44개, STEP 44개).", table)
        self.assertIn("02번 푸셔 4종 제외", table)
        self.assertIn("19번 날개 돌출 4~5 mm", table)
        self.assertIn("M6×12 이하 볼트 사용, 나사 깊이 7.2 mm 주의", table)
        self.assertIn("TPU 95A", table)
        self.assertIn("0.2 mm", table)
        self.assertIn("07–09", table)
        platters = [part for part in specs.PARTS if part.number == "13"]
        self.assertCountEqual([(part.name, part.qty) for part in platters],
                              [("턴테이블_상판_검정", 1), ("턴테이블_상판_민트", 1)])
        for part in platters:
            self.assertEqual((part.key, part.bounds, part.material, part.orientation),
                             ("platter", (120, 120, 20), "PETG", specs.INVERTED))
            self.assertTrue(part.supports)
            self.assertIn("M8×50", part.notes)
        self.assertIn("무광 검정으로 출력", table)
        self.assertIn("무광 민트", table)
        self.assertIn("무광 하늘색(80, 180, 220), 그다음 무광 연두(140, 200, 60)", table)
        self.assertIn("무채색으로 대체 불가", table)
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
        names = {check["check"] for check in checks}
        self.assertTrue({
            "Astra S 본체와 직각 어댑터",
            "기둥과 힌지 받침 (하향 45°)", "기둥과 힌지 받침 (하향 65°)",
            "힌지 받침과 OV5640 (하향 45°)", "힌지 받침과 OV5640 (하향 65°)",
            "보조 카메라 PCB와 브래킷",
            "커플러 상단부터 상판까지 누적 높이",
            "감지편 날 한 바퀴와 ONE022 센서 다리",
            "감지편 좌우 중 작은 슬롯 여유",
            "가이드 정상부와 벨트 높이 차", "가이드 아랫면과 날개 윗면",
            "가이드와 옆벽·상단 강재 턱", "가이드와 아래 날개·굽힘부",
            "25 mm 상자 깊이 14 mm 집기 손끝 여유",
            "가이드와 뒤집기 받침 (길이 방향 5 mm 간격)",
            "17 mm 크래들과 측면 나사 머리", "40 mm 크래들과 측면 나사 머리",
            "낮은 쪽 크래들과 아래 날개",
        }.issubset(names))
        self.assertEqual([check for check in checks if not check["passed"] and check.get("required", True)], [])
        blocked_lips = {check["check"] for check in checks if not check["passed"] and not check.get("required", True)}
        for upstream in specs.CRADLE_LIFT:
            for rise in specs.LIPS:
                self.assertIn(f"배치 상류 {upstream} mm 선택 립 {rise:+} mm × 벨트", blocked_lips)

    def test_guide_ramps_tape_recess_and_chamfer(self):
        from sim_isaac.cad.conveyor import guide

        plate = guide(0).shape
        for end in (-54, 54):
            self.assertFalse(plate.is_inside((end, 2, 24)))
            self.assertTrue(plate.is_inside((end, 2, 22)))
        self.assertTrue(plate.is_inside((0, 2, 30.4)))
        self.assertFalse(plate.is_inside((0, 0.9, 11)))
        self.assertTrue(plate.is_inside((0, 1.1, 11)))
        self.assertFalse(plate.is_inside((0, 0.5, 0.5)))
        self.assertTrue(plate.is_inside((0, 2.0, 0.01)))

    def test_black_arm_rear_wall_closes_all_rib_bays(self):
        from sim_isaac.cad.arms import arm

        stand = arm(False).shape
        for x in (-35, 0, 35):
            for z in (15.1, 70, 114):
                with self.subTest(x=x, z=z):
                    self.assertTrue(stand.is_inside((x, 43.01, z)))
                    self.assertTrue(stand.is_inside((x, 47.99, z)))
                    self.assertFalse(stand.is_inside((x, 48.01, z)))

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
                    if part.key == "lip":
                        self.assertFalse(part.supports)
                        self.assertLess(result["overhang_45_area_fraction"], 0.05)


if __name__ == "__main__":
    unittest.main()

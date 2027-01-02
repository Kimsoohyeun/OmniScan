"""CAD 없이도 카탈로그와 설치 기준을 확인한다."""

import importlib.util
from math import hypot, radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import yaml

from sim_isaac.cad import specs
from sim_isaac.cad.order import (ORDER_FILENAME, README_FILENAME, STEP_FOLDER, ZIP_FILENAME, condition, folders,
                                 order_table, part_path, verify_order, write_order)

ORDERED = [part for part in specs.PARTS if part.ordered]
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
        self.assertEqual(specs.ARM2_MOUNT_HOLES,
                         ((-31.75, 34.63), (31.75, 34.63), (-27.78, -35.15), (27.78, -35.15)))
        self.assertGreaterEqual(specs.ARM2_BASE_BOUNDS[0][1] - specs.ARM2_TOP_FRONT, 5)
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
        _, lens_y, lens_z = specs.table_camera_position(specs.MAST_RISER_HEIGHT)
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
        self.assertEqual((len(specs.PARTS), sum(part.qty for part in specs.PARTS)), (39, 62))
        self.assertEqual((len(ORDERED), sum(part.qty for part in ORDERED)), (37, 60))
        self.assertEqual([part.key for part in specs.PARTS if not part.ordered], ["arm1", "arm2"])
        self.assertFalse({"02", "19"} & {part.number for part in specs.PARTS})
        self.assertFalse({"flag", "flag_mount"} & {part.key for part in specs.PARTS})
        self.assertEqual(len(files), len(set(files)))
        for part in specs.PARTS:
            self.assertGreater(part.qty, 0)
            self.assertIn(part.orientation, specs.PRINT_ANGLES)
            for name in part.files:
                self.assertTrue(name.startswith(f"{part.number}_"))
                self.assertIn(f"_{part.qty}ea_{part.orientation}.", name)
        table = order_table(ORDERED, "세트 발주 보류")
        self.assertIn("발주 37종, 총 60개 (STL 37개, STEP 37개).", table)
        self.assertIn("STL은 출력 방향으로 놓여 있다. 회전하지 않고 그대로 출력한다.", table)
        self.assertIn("04번 28° 패드 6개", table)
        self.assertIn("16번 탈착 립 3종", table)
        self.assertNotIn("짧은손가락_패드28도", table)
        self.assertNotIn("뒤집기_탈착립", table)
        riser = next(part for part in specs.PARTS if part.key == "mast_riser")
        self.assertEqual((riser.name, riser.bounds, riser.qty, riser.material, riser.fill, riser.supports),
                         ("턴테이블카메라_높이받침", (50, 48, 30), 1, "PETG", 35, False))
        sensor = next(part for part in specs.PARTS if part.key == "sensor")
        self.assertEqual((sensor.bounds, sensor.orientation), ((49, 25.25, 21.5), specs.FLAT))
        for row, part in zip(table.splitlines()[8:8 + len(ORDERED)], ORDERED, strict=True):
            self.assertIn("| 0.25 mm |" if part.key == "shim" else "| 0.2 mm |", row)
            self.assertEqual("브림 권장" in row, part.small)
        self.assertIn("02번 푸셔 4종 제외", table)
        self.assertIn("19번 날개 돌출 4~5 mm", table)
        self.assertIn("M6×12 이하 볼트 사용, 나사 깊이 7.2 mm 주의", table)
        self.assertIn("TPU 95A", table)
        # 두 팔 받침은 합판으로 만들어 발주하지 않는다. 출력용 조건은 예비안으로 남긴다.
        self.assertNotIn("| 05 |", table)
        self.assertIn("05번 두 팔 받침은 사용자가 12 mm 합판으로", table)
        for part, fastener in zip([part for part in specs.PARTS if part.number == "05"], ("M4×30", "M4×35"), strict=True):
            self.assertIn(fastener, part.notes)
            self.assertEqual((part.fill, part.perimeters), (30, 4))
            self.assertIn("안쪽 칸 천장은 서포트 없이 브리지로 출력, 바깥 돌출부만 서포트", part.notes)
        self.assertIn("0.2 mm", table)
        self.assertIn("07–09", table)
        platters = [part for part in specs.PARTS if part.number == "13"]
        self.assertCountEqual([(part.name, part.qty) for part in platters],
                              [("턴테이블_상판_검정", 1), ("턴테이블_상판_민트", 1)])
        for part in platters:
            self.assertEqual((part.key, part.bounds, part.material, part.orientation),
                             ("platter", (120, 120, 33), "PETG", specs.INVERTED))
            self.assertTrue(part.supports)
            self.assertIn("M8×50", part.notes)
        self.assertIn("무광 검정으로 출력", table)
        self.assertIn("무광 민트", table)
        self.assertIn("무광 하늘색(80, 180, 220), 그다음 무광 연두(140, 200, 60)", table)
        self.assertIn("무채색으로 대체 불가", table)

    def _write_empty_order(self, path):
        for part in ORDERED:
            for suffix in ("stl", "step"):
                target = part_path(path, part, suffix)
                target.parent.mkdir(exist_ok=True)
                target.touch()
        write_order(path, ORDERED, "세트 발주 보류")

    def test_order_zip_groups_files_by_print_condition(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            self._write_empty_order(path)
            with ZipFile(path / ZIP_FILENAME) as archive:
                names = archive.namelist()
                note = archive.read(README_FILENAME).decode("utf-8-sig")
            self.assertEqual(names[:2], [README_FILENAME, ORDER_FILENAME])
            self.assertEqual(len(names), 2 + 2 * len(ORDERED))
            self.assertFalse([name for name in names if "팔_받침" in name])
            self.assertIn("전체: 파일 37개, 출력 60개", note)
            self.assertIn("TPU 95A 패드 4개", note)
            self.assertIn("무광 검정 1개, 무광 민트 1개", note)
            for part in ORDERED:
                folder = folders()[condition(part)]
                self.assertIn(f"{folder}/{part.files[0]}", names)
                self.assertIn(f"{STEP_FOLDER}/{part.files[1]}", names)
                self.assertIn(f"채움{part.fill}_벽{part.perimeters}겹", folder)
            self.assertEqual([check for check in verify_order(path / ZIP_FILENAME) if not check["passed"]], [])

    def test_order_check_catches_mismatched_zip(self):
        def failed(change):
            with TemporaryDirectory() as directory:
                path = Path(directory)
                self._write_empty_order(path)
                broken = path / "broken.zip"
                with ZipFile(path / ZIP_FILENAME) as source, ZipFile(broken, "w") as target:
                    for name in source.namelist():
                        new_name, data = change(name, source.read(name))
                        if new_name:
                            target.writestr(new_name, data)
                return [check["check"] for check in verify_order(broken) if not check["passed"]]

        self.assertEqual(failed(lambda name, data: (name, data)), [])
        tray = "17_격리_트레이_PLA_3ea_바닥면.stl"
        for label, change in {
            "폴더 채움": lambda name, data: (name.replace("서로다른3색_채움35", "서로다른3색_채움10"), data),
            "표 수량": lambda name, data: (name, data.replace("| 3 | 바닥면 |".encode(), "| 1 | 바닥면 |".encode())
                                         if name == ORDER_FILENAME else data),
            "안내문 수량": lambda name, data: (name, data.replace("출력 60개".encode(), "출력 37개".encode())),
            "안내문 재료": lambda name, data: (name, data.replace("재료 TPU 95A".encode(), "재료 PLA".encode())),
            "빠진 파일": lambda name, data: (None if name.endswith(tray) else name, data),
        }.items():
            with self.subTest(label):
                self.assertTrue(failed(change))

    def test_tray_lip_stays_below_gripper(self):
        tray = next(part for part in specs.PARTS if part.key == "tray")
        self.assertEqual(tray.bounds, (108, 68, 5))
        self.assertEqual((specs.TRAY_INNER, specs.TRAY_WALL, specs.TRAY_FLOOR), ((100, 60), 4, 3))
        # 25 mm 상자를 놓을 때 손끝은 바닥 위 약 4 mm다.
        self.assertLess(specs.TRAY_LIP, 4)


@unittest.skipUnless(HAS_CAD, "CAD 전용 설치 환경에서 실행")
class CadGeometryTests(unittest.TestCase):
    def test_nominal_assembly_clearances(self):
        from sim_isaac.cad.assembly import verify_assembly

        checks = verify_assembly()
        names = {check["check"] for check in checks}
        self.assertTrue({
            "Astra S 본체와 직각 어댑터",
            "회전 상자와 Arm 1 받침", "회전 상자와 Arm 2 받침",
            "회전 상자와 Arm 1 베이스 (35°)", "회전 상자와 Arm 1 베이스 (45°)",
            "회전 상자와 Arm 1 베이스 (55°)", "회전 상자와 Arm 2 베이스",
            "Arm 1 35–55° M4 장공 정렬", "Arm 1 35–55° Ø14 소켓 통로",
            "Arm 1 305–325° Ø12 와셔 아래 착좌면",
            "Arm 2 (31.75, 34.63) M4 관통 홀 정렬", "Arm 2 (-27.78, -35.15) Ø14 소켓 통로",
            "Arm 2 (27.78, -35.15) Ø12 와셔 아래 착좌면", "Arm 2 베이스와 위치결정 턱",
            "기둥과 힌지 받침 (하향 45°)", "기둥과 힌지 받침 (하향 65°)",
            "힌지 받침과 OV5640 (하향 45°)", "힌지 받침과 OV5640 (하향 65°)",
            "보조 카메라 PCB와 브래킷",
            "보조 카메라 케이블타이 경로와 브래킷 (x=-12.5)",
            "보조 카메라 케이블타이 경로와 PCB (x=+12.5)",
            "커플러 상단부터 상판까지 누적 높이",
            "D컷 3.0 커플러와 모터 M4 나일론 너트 (x=-17.5)",
            "28BYJ-48 M4 나일론 너트와 아래 링 (x=+17.5)",
            "받침 높이 +0 mm 감지편 날·뿌리 한 바퀴와 ONE022 센서 다리",
            "받침 높이 -2 mm 광학 슬롯 내부 감지편 삽입 깊이",
            "받침 높이 +2 mm 광학 슬롯 바닥 막대와 감지편 끝 여유",
            "감지편 좌우 중 작은 슬롯 여유",
            "하우징 뒷면 센서 나일론 너트 삽입 경로 (x=+14)",
            "하우징과 센서 M4 3 mm 육각렌치 경로 (x=-14)",
            "센서 M4×25 볼트 끝(와셔 없음)과 카메라 기둥 (x=+14)",
            "센서 조립체 위쪽 삽입·분리 경로(ONE022 기판)와 하우징",
            "받침 높이 +0 mm 바닥 볼트 (-54, 61) 렌치 통로와 헤더·커넥터",
            "가이드 정상부와 벨트 높이 차", "가이드 아랫면과 날개 윗면",
            "가이드와 옆벽·상단 강재 턱", "가이드와 아래 날개·굽힘부",
            "25 mm 상자 깊이 14 mm 집기 손끝 여유",
            "가이드와 뒤집기 받침 (길이 방향 5 mm 간격)",
            "17 mm 크래들과 측면 나사 머리", "40 mm 크래들과 측면 나사 머리",
            "낮은 쪽 크래들과 아래 날개",
            "높이받침 위·아래 M4×25 끝 간격 (와셔 1장)", "높이받침 위·아래 M4×25 끝 간격 (와셔 없음)",
            "높이받침 아래 M4 나일론 너트 옆면 삽입 경로 (18, 17)",
            "뒤집기 받침과 M4×25 볼트 (-82, 5)",
            "뒤집기 받침과 M4 나일론 너트 (-82, 5)",
        }.issubset(names))
        self.assertEqual([check for check in checks if not check["passed"]], [])
        for upstream in specs.CRADLE_LIFT:
            self.assertIn(f"배치 상류 {upstream} mm 벨트 × 기둥 높이받침", names)

    def test_old_centered_pcb_hits_blade(self):
        from sim_isaac.cad import assembly, turntable

        housing = turntable.housing(0).shape
        platter = turntable.platter(0).shape.translate((0, 0, specs.TABLE_BOTTOM))

        def failures():
            found = []

            def clearance(name, first, second):
                if assembly._overlap_volume(first, second) >= 0.02:
                    found.append(name)

            def minimum(name, actual, expected):
                if actual < expected - 0.0001:
                    found.append(name)

            assembly._check_home_sensor(clearance, lambda *_: None, minimum, housing, platter)
            return found

        self.assertEqual(failures(), [])
        with patch.object(specs, "SENSOR_PCB_CENTER_X", 0.0):
            broken = failures()
            self.assertIn("받침 높이 +0 mm 감지편 날·뿌리 한 바퀴와 ONE022 센서 다리", broken)

    def test_flip_stand_is_light_and_prints_with_little_support(self):
        import numpy as np
        import trimesh

        from sim_isaac.cad.conveyor import flip
        from sim_isaac.cad.weight import filament_grams, printability

        part = next(part for part in specs.PARTS if part.key == "flip")
        shape = flip(0).shape
        vertices, faces = shape.tessellate(0.05, 0.1)
        mesh = trimesh.Trimesh(np.array([tuple(vertex) for vertex in vertices]), faces)
        self.assertLess(filament_grams(mesh, part.fill / 100, part.perimeters, part.material), 260)
        checks = printability(mesh)
        gaps = [right - left - specs.FLIP_RIB for left, right in zip(specs.FLIP_RIBS, specs.FLIP_RIBS[1:])]
        self.assertLessEqual(max(gaps), 44.5)
        self.assertLessEqual(checks["longest_bridge_mm"], 44.5)
        self.assertLess(checks["support_volume_cm3"], 15)
        self.assertEqual((checks["floating_islands"], checks["closed_void_mm3"]), (0, 0))
        # 윗면, 립과 크래들 릴리프는 그대로다.
        for x in (-94, 0, 94):
            for y, top in ((-24, 75), (-1, 75), (50, 75 + 50 * tan(radians(12))), (99, 75 + 99 * tan(radians(12)))):
                self.assertTrue(shape.is_inside((x, y, top - 0.1)))
                self.assertFalse(shape.is_inside((x, y, top + 0.1)))
            self.assertTrue(shape.is_inside((x, -22.5, 62.1)))
        for x, y, z in ((-94, -8, 1), (-64, -19, 55), (-94, -8, 55)):
            self.assertFalse(shape.is_inside((x, y, z)))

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
        import numpy as np
        from build123d import export_stl

        from sim_isaac.cad.generate import export
        from sim_isaac.cad.models import build
        from sim_isaac.cad.verify_parts import (STL_ANGULAR_TOLERANCE, STL_LINEAR_TOLERANCE,
                                               audit, bed_contact, load_stl, print_transform)

        with TemporaryDirectory() as directory:
            for part in specs.PARTS:
                with self.subTest(part=part.stem):
                    model = build(part)
                    stl, step = export(part, model, Path(directory))
                    result = audit(part, stl, step, model)
                    self.assertTrue(result["passed"], result["failures"])
                    original_path = Path(directory) / "installed.stl"
                    export_stl(model.shape, original_path, tolerance=STL_LINEAR_TOLERANCE,
                               angular_tolerance=STL_ANGULAR_TOLERANCE)
                    original = load_stl(original_path)
                    transform = print_transform(original.bounds, part)
                    self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1)
                    reference = original.copy().apply_transform(transform)
                    self.assertAlmostEqual(result["print_min_z_mm"], 0, places=5)
                    self.assertAlmostEqual(result["bed_contact_mm2"], bed_contact(reference)[1], delta=0.05)
                    self.assertAlmostEqual(result["volume_mm3"] / original.volume, 1, delta=1e-5)
                    printed = load_stl(stl)
                    self.assertLess(reference.kdtree.query(printed.vertices)[0].max(), 1e-4)
                    self.assertLess(printed.kdtree.query(reference.vertices)[0].max(), 1e-4)


if __name__ == "__main__":
    unittest.main()

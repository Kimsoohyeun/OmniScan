"""실물 상품 등록 사진 프로그램(real/register_photos.py)을 가짜 장치와 모의 셀로 끝까지 시험한다."""

import contextlib
import io
import json
import math
import os
import pickle
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import yaml

import fake_hardware as fake
import flow
import flow_line
from config import load_config
from mock_cell import MockCell
from real import arms as real_arms, register_photos, run_check, run_line
from real.arms import build_pair
from real.run_config import merge_cameras
from so101 import rpy_matrix
from test_mock_cell import FIXTURES, ColorFeatures
from test_real_run_line import LIMITS, Typed


class FakeRegisterHardware(run_line.Hardware):
    threads = False

    def __init__(self, *, shoot_filter=None):
        self.time, self._clock = fake.fake_clock()
        self.world = None
        self.followers = {}
        self.cameras = self.motion = None
        self.shoot_filter = shoot_filter
        self.opened = False

    def clock(self):
        return self._clock

    def _world(self, got):
        if self.world is None:
            self.opened = True
            self.world = fake.World(got.cfg | {"pile": []}, clock=self._clock)
            self.cameras = fake.FakeCameras(self.world, latency=0.05)
            self.motion = fake.FakeMotion(self.world, latency=0.005)
            self.followers = {n: fake.WorldFollower(n, self._clock, self.world) for n in ("arm1", "arm2")}
            if self.shoot_filter is not None:
                orig_shoot = self.cameras.shoot

                def wrapped(name, depth=False, res=None):
                    shot = orig_shoot(name, depth=depth, res=res)
                    return self.shoot_filter(name, shot, self)

                self.cameras.shoot = wrapped
        return self.world

    @contextlib.contextmanager
    def cameras_and_motion(self, got, *, motion=True):
        self._world(got)
        yield self.cameras, self.motion if motion else None

    @contextlib.contextmanager
    def arms(self, got, clock):
        self._world(got)
        drives = {n: real_arms.ServoBus(f) for n, f in self.followers.items()}
        yield build_pair(got.arms, drives, got.run.files["arms"].parent, got.workcell, clock)

    def segmenter(self, got):
        self._world(got)
        return self.world.segment


def _clear_belt(world):
    """가짜 세계의 벨트 위 활성 상자를 모두 치워 빈 상태로 만든다."""
    cell = world.cell
    for name in list(cell._active):
        if name in cell.park_slot:
            cell.teleport(name, cell.parking(cell.park_slot[name]), math.radians(cell.parking_yaw))
        else:
            cell.teleport(name, (1200.0, -400.0, cell.z0 - 500.0), 0.0)
    cell._active.clear()


def _place_box_on_scan(world, box_key: str, *, roll: float, turn: float, height: float,
                       dx: float = 4.0, dy: float = -3.0, dyaw_deg: float = 2.0):
    """사람이 상자를 스캔 지점에 놓는 동작을 가짜 세계에 반영한다(약간의 실측 오차 포함)."""
    _clear_belt(world)
    cell = world.cell
    sx, sy = world.cfg["scan_slot_xy"]
    rot = rpy_matrix(roll, 0.0, turn + math.radians(dyaw_deg))
    cell.teleport_pose(box_key, (sx + dx, sy + dy, cell.z0 + height / 2.0 + 1.0), rot)
    cell._active.append(box_key)


def _place_for_pose(world, pose, *, dx: float = 4.0, dy: float = -3.0, dyaw_deg: float = 2.0):
    """WristRefPose 또는 InspectRefPose에 맞게 사람이 스캔 지점에 상자를 놓는다."""
    if isinstance(pose, flow_line.WristRefPose):
        _place_box_on_scan(world, pose.box_key, roll=pose.roll, turn=pose.turn, height=pose.height,
                           dx=dx, dy=dy, dyaw_deg=dyaw_deg)
        return
    # InspectRefPose: Arm 2가 스캔 지점에서 집어 검사 카메라에 보여 줄 면이 바닥(-z) 또는 오른쪽(+x)을 보게 놓는다.
    l, w, h = pose.size
    if pose.face == "top":
        _place_box_on_scan(world, pose.box_key, roll=math.pi, turn=0.0, height=h, dx=dx, dy=dy, dyaw_deg=dyaw_deg)
    elif pose.face == "bottom":
        _place_box_on_scan(world, pose.box_key, roll=0.0, turn=0.0, height=h, dx=dx, dy=dy, dyaw_deg=dyaw_deg)
    elif pose.face == "front":
        _place_box_on_scan(world, pose.box_key, roll=0.0, turn=0.0, height=h, dx=dx, dy=dy, dyaw_deg=dyaw_deg)
    elif pose.face == "side":
        _place_box_on_scan(world, pose.box_key, roll=-math.pi / 2.0, turn=0.0, height=w, dx=dx, dy=dy, dyaw_deg=dyaw_deg)
    else:
        raise ValueError(f"알 수 없는 면: {pose.face}")


class ScriptedPerson(Typed):
    """질문이 올 때마다 지정된 동작(상자 놓기, 실수 주입 등)을 실행하고 답을 준다."""

    def __init__(self, actions):
        super().__init__()
        self._actions = list(actions)
        self.on_ask = self._handle

    def _handle(self, asked):
        if not self._actions:
            self.answers.append("q")
            return
        fn, reply = self._actions.pop(0)
        if fn is not None:
            fn()
        self.answers.append(reply)


class RegisterPhotosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.enterClassContext(patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)}))
        cls.enterClassContext(patch.object(flow, "Features", ColorFeatures))
        cls.root = Path(cls.enterClassContext(TemporaryDirectory()))
        cls.ready = cls.root / "ready"
        cls.by_id = cls.root / "by-id"
        cls.by_id.mkdir()
        for name in ("arm1", "arm2"):
            (cls.root / f"tty-{name}").touch()
            (cls.by_id / f"usb-{name}").symlink_to(cls.root / f"tty-{name}")
        cls.enterClassContext(patch.object(real_arms, "BY_ID", cls.by_id))
        cls.enterClassContext(patch.object(run_check, "installed", lambda name: True))
        cls._write(cls.ready)

    @classmethod
    def _write(cls, folder: Path):
        folder.mkdir()
        # 실물 설정(85mm 벨트, 합판 팔 받침, 흑백 손목 + 컬러 검사)을 쓰고, assist 카메라는 뺀다.
        real_cfg = load_config("workcell_real_setup.yaml")
        cameras = {
            n: (c | {"resolution": [640, 480]}) if n == "table" else c
            for n, c in real_cfg["cameras"].items()
        }
        (folder / "cell.yaml").write_text(yaml.safe_dump(dict(
            base="workcell_real_setup.yaml",
            cameras=cameras,
            products={2: real_cfg["products"][2]},
            belt=real_cfg["belt"] | {"error_mm": 8},
            pile=[],
        )))
        cfg = load_config(str(folder / "cell.yaml"))
        cam_yaml = fake.camera_yaml(cfg)
        cam_yaml["cameras"].pop("assist", None)  # 보조 카메라 미설치 상태
        (folder / "cameras.yaml").write_text(yaml.safe_dump(cam_yaml))
        arms = {n: dict(port=str(cls.by_id / f"usb-{n}"), robot_id=n, mapping=f"{n}.json", limits=LIMITS) for n in ("arm1", "arm2")}
        for n in arms:
            (folder / f"{n}.json").write_text(json.dumps(dict(robot_id=n, model_deg=fake.FULL_RANGE, follower=fake.FOLLOWER_RANGE)))
        (folder / "arms.yaml").write_text(yaml.safe_dump(dict(workcell="cell.yaml", arms=arms)))
        table = fake.belt_table(cfg["belt"]["speed"])
        (folder / "motion.yaml").write_text(yaml.safe_dump(dict(port="/dev/serial/by-id/fake", belt=table.to_dict())))
        (folder / "link.yaml").write_text(yaml.safe_dump(dict(host="127.0.0.1")))
        (folder / "model.pt").touch()
        (folder / "run.yaml").write_text(yaml.safe_dump(dict(
            workcell="cell.yaml", connection="jetson", segment=dict(weights="model.pt", device="cpu"), slow=0.5,
            **{k: f"{k}.yaml" for k in ("arms", "cameras", "motion", "link")},
        )))
        # 손가락 가림 마스크만 미리 만든다 (상품 등록 사진 PKL은 일부러 만들지 않는다).
        merged = merge_cameras(cfg, cam_yaml) | {"pile": []}
        with patch.object(flow, "_logger", None), patch.object(flow_line, "OUT_ROOT", folder), contextlib.redirect_stdout(io.StringIO()):
            flow_line.configure_cli(["--config", "x", "--out", str(folder / "mask_ref"), "--no-movie"])
            line = flow_line.LineFlow(merged, cell=MockCell(merged))
            line.hidden()
            flow.open_log().file.close()

    def setUp(self):
        self.folder = self.root / self._testMethodName
        shutil.copytree(self.ready, self.folder)
        for module in ("config", "real.run_config", "real.run_check", "real.register_photos"):
            if hasattr(__import__(module, fromlist=["HERE"]), "HERE"):
                p = patch(f"{module}.HERE", self.folder)
                p.start()
                self.addCleanup(p.stop)
        for base in ("workcell_real_first.yaml", "workcell_real_setup.yaml", "workcell_stage2_fast.yaml", "workcell_line.yaml", "workcell.yaml"):
            shutil.copy(Path(flow_line.__file__).parent / base, self.folder)
        p = patch.object(flow_line, "OUT_ROOT", self.folder)
        p.start()
        self.addCleanup(p.stop)
        self.screen = ""

    def _merged_cfg(self):
        cfg = load_config(str(self.folder / "cell.yaml"))
        cams = yaml.safe_load((self.folder / "cameras.yaml").read_text(encoding="utf-8"))
        return merge_cameras(cfg, cams) | {"pile": []}

    def _plan(self):
        return flow_line.reference_photo_plan(self._merged_cfg())

    def _call_register(self, *argv, hw=None, keyboard=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = register_photos.main(
                ["--config", str(self.folder / "run.yaml"), *argv],
                hardware=hw or FakeRegisterHardware(),
                keyboard=keyboard,
            )
        self.screen = out.getvalue()
        return code

    def _call_run_line(self, *argv, hw=None, keyboard=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = run_line.main(
                [argv[0], "--config", str(self.folder / "run.yaml"), *argv[1:]],
                hardware=hw or FakeRegisterHardware(),
                keyboard=keyboard,
            )
        self.screen = out.getvalue()
        return code

    # 1. 시뮬레이션 회귀: capture_reference_photos의 사진 순서·키·개수 동일
    def test_simulation_capture_reference_photos_unchanged(self):
        cfg = load_config("workcell_real_setup.yaml")
        cfg["products"] = {2: cfg["products"][2], 5: cfg["products"][5]}
        cfg["pile"] = []
        with patch.object(flow, "_logger", None), contextlib.redirect_stdout(io.StringIO()):
            flow_line.configure_cli(["--config", "x", "--out", str(self.folder / "sim_ref"), "--no-movie"])
            line = flow_line.LineFlow(cfg, cell=MockCell(cfg))
            shots, entries = line.capture_reference_photos()
            flow.open_log().file.close()
        # 상품 2: 손목 4자세(8장) + 검사 4면(4장) = 12장
        # 상품 5(flat, y!=z): 손목 6자세(12장) + 검사 6면(6장) = 18장 -> 합계 30장
        self.assertEqual(shots, 30)
        # 흑백 손목 -> 검사 10면 x 5밝기 = 50 gallery 항목
        self.assertEqual(len(entries), 50)
        self.assertEqual(len(line.gallery.features), 50)
        self.assertIn((2, "up", (320, 400), True), line.ref_flats)
        self.assertIn((2, "side", (320, 400), True), line.ref_flats)
        self.assertIn((2, "inspect", (320, 320), True), line.ref_flats)
        self.assertIn((5, "up", (200, 480), True), line.ref_flats)
        self.assertIn((5, "inspect", (200, 480), True), line.ref_flats)
        self.assertIn((5, "inspect", (200, 320), True), line.ref_flats)

    # 2. --dry-run: 장치를 열지 않고 필요한 상자와 자세 순서, 찍을 장수만 보여 준다
    def test_dry_run_opens_no_devices_and_lists_real_setup_plan(self):
        run_path = self.folder / "run_full.yaml"
        data = yaml.safe_load((self.folder / "run.yaml").read_text(encoding="utf-8"))
        data["workcell"] = "workcell_real_setup.yaml"
        run_path.write_text(yaml.safe_dump(data), encoding="utf-8")
        hw = FakeRegisterHardware()
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = register_photos.main(["--config", str(run_path), "--dry-run"], hardware=hw)
        text = out.getvalue()
        self.assertEqual(code, 0, text)
        self.assertFalse(hw.opened)
        self.assertIn("준비할 상자: 총 15개", text)
        self.assertIn("찍을 사진: 총 95장 (손목 카메라 32자세 × 2장 = 64장, 아래 검사 카메라 31자세 × 1장 = 31장)", text)
        self.assertIn("상자 놓기 횟수: 총 63번", text)
        self.assertIn("2000000000008", text)
        self.assertIn("2000000000077", text)

    # 3. 종단간 시험: 가짜 장치로 처음부터 끝까지 돌려 PKL 생성 -> setup_db 읽기 -> 모의 셀 상자 판정
    def test_end_to_end_register_then_setup_db_and_judge_in_mock_cell(self):
        wrist_poses, inspect_poses = self._plan()
        hw = FakeRegisterHardware()
        actions = [(None, "확인")]
        for pose in (*wrist_poses, *inspect_poses):
            actions.append((lambda p=pose: _place_for_pose(hw.world, p), ""))

        out_dir = self.folder / "reg_out"
        code = self._call_register("--slow", "--out", str(out_dir), hw=hw, keyboard=ScriptedPerson(actions))
        self.assertEqual(code, 0, self.screen)
        self.assertIn("정식 파일을 저장했습니다", self.screen)

        # 정식 PKL 파일 생성, 중간 저장 파일 삭제, 원본 사진 저장 확인
        pkls = list((self.folder / "db_cache").glob("*.pkl"))
        self.assertEqual(len(pkls), 1, pkls)
        pkl_path = pkls[0]
        self.assertFalse(pkl_path.with_suffix(".partial.pkl").exists())
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 12)  # 상품 2: 손목 4*2=8장 + 검사 4장 = 12장
        for row in manifest:
            self.assertTrue((out_dir / row["raw"]).is_file())
            self.assertTrue((out_dir / row["flat"]).is_file())
            self.assertTrue((out_dir / row["crop"]).is_file())

        # assist가 없어도 run_line check가 통과하는지 확인
        self.assertEqual(self._call_run_line("check", hw=FakeRegisterHardware()), 0, self.screen)
        self.assertIn("준비가 끝났습니다", self.screen)

        # 생성한 PKL을 setup_db가 실제로 읽고 모의 셀에서 정상/파손/끝면 바코드 상자를 판정하는지 확인
        judge_cfg = self._merged_cfg()
        judge_cfg["pile"] = [
            dict(type="small", product=2, xy=[-30, 0], layer=0, yaw=0, barcode="top"),
            dict(type="small", product=2, xy=[50, 0], layer=0, yaw=0, barcode="top", damage="torn", damage_face="top"),
            dict(type="small", product=2, xy=[125, 0], layer=0, yaw=0, barcode="front"),
        ]
        with patch.object(flow, "_logger", None), contextlib.redirect_stdout(io.StringIO()):
            flow_line.configure_cli(["--config", "x", "--out", str(self.folder / "judge_run"), "--no-movie"])
            cell = MockCell(judge_cfg)
            line = flow_line.LineFlow(judge_cfg, cell=cell)
            try:
                with patch.object(line, "capture_reference_photos", side_effect=AssertionError("캐시 PKL을 읽어야 합니다")):
                    line.setup_db()
                self.assertEqual(len(line.gallery.features), 20)  # 검사 4면 x 5밝기
                line.empty_turntable()
                line._inspect_empty = line._shoot_empty_inspect()
                # 각 상자를 스캔 지점에 놓고 판정 실행
                sx, sy = line.scan_xy
                results = {}
                for name in ("pile0", "pile1", "pile2"):
                    line.spot_boxes.clear()
                    for other in ("pile0", "pile1", "pile2"):
                        cell.teleport(other, (1200.0, -400.0, cell.z0 - 500.0), 0.0)
                    cell.teleport(name, (sx, sy, cell.z0 + 21.0), 0.0)
                    line.judge_at_scan(name)
                    if line.table_job is not None:
                        while not line.table_job.done:
                            cell.tick()
                        line.finish_table()
                    results[name] = next(o["result"] for o in reversed(line.outcomes) if o["box"] == name)
            finally:
                flow.open_log().file.close()
                flow._logger = None
        self.assertEqual(results["pile0"], "normal", results)
        self.assertEqual(results["pile1"], "item_damage", results)
        self.assertEqual(results["pile2"], "normal", results)

    # 4. 중단 후 이어 하기: 다 모이기 전에는 정식 파일을 만들지 않고, 다시 실행하면 이어서 완성
    def test_resume_after_interrupt_and_commit_only_when_complete(self):
        wrist_poses, inspect_poses = self._plan()
        all_poses = [*wrist_poses, *inspect_poses]

        # 1차 실행: 앞 3단계만 끝내고 4단계에서 q로 중단
        hw1 = FakeRegisterHardware()
        actions1 = [(None, "확인")]
        for pose in all_poses[:3]:
            actions1.append((lambda p=pose: _place_for_pose(hw1.world, p), ""))
        actions1.append((None, "q"))
        code1 = self._call_register("--slow", "--out", str(self.folder / "part1"), hw=hw1, keyboard=ScriptedPerson(actions1))
        self.assertEqual(code1, 1, self.screen)
        self.assertIn("중간 저장이 남아 있습니다 (3/8단계)", self.screen)
        partials = list((self.folder / "db_cache").glob("*.partial.pkl"))
        finals = [p for p in (self.folder / "db_cache").glob("*.pkl") if not p.name.endswith(".partial.pkl")]
        self.assertEqual(len(partials), 1)
        self.assertEqual(len(finals), 0)  # 아직 정식 파일 없음

        # 2차 실행: 남은 5단계만 찍고 정식 파일 완성
        hw2 = FakeRegisterHardware()
        actions2 = [(None, "확인")]
        for pose in all_poses[3:]:
            actions2.append((lambda p=pose: _place_for_pose(hw2.world, p), ""))
        keys2 = ScriptedPerson(actions2)
        code2 = self._call_register("--slow", "--out", str(self.folder / "part2"), hw=hw2, keyboard=keys2)
        self.assertEqual(code2, 0, self.screen)
        self.assertIn("이전 중간 저장을 이어서 합니다 (3/8단계 완료)", self.screen)
        self.assertEqual(keys2.asked, 1 + (len(all_poses) - 3))  # 확인 1번 + 남은 5단계만 물음
        finals = [p for p in (self.folder / "db_cache").glob("*.pkl") if not p.name.endswith(".partial.pkl")]
        self.assertEqual(len(finals), 1)
        self.assertFalse(partials[0].exists())
        data = pickle.loads(finals[0].read_bytes())
        self.assertEqual(sum(map(len, data["refs"].values())), 12)
        self.assertEqual(len(data["gallery"]), 20)

    # 5. 못 쓰는 사진·다른 상품·바코드 오류·흐림·가림: 저장하지 않고 이유 알리고 다시 찍기
    def test_rejects_bad_photos_wrong_box_blur_and_blockage_without_saving(self):
        # 상품 2와 상품 0을 함께 넣은 설정(다른 상품 바코드/크기 시험용)
        cell_path = self.folder / "cell.yaml"
        cell_data = yaml.safe_load(cell_path.read_text(encoding="utf-8"))
        real_cfg = load_config("workcell_real_setup.yaml")
        # 상품 2(small 50x40x40)만 DB 등록, 상품 8(small 50x40x40, 같은 크기·다른 바코드)도 가짜 세계에 추가해 테스트
        cell_data["products"] = {2: real_cfg["products"][2], 8: real_cfg["products"][8]}
        cell_path.write_text(yaml.safe_dump(cell_data), encoding="utf-8")

        wrist_poses, inspect_poses = self._plan()
        fault_mode = {"blur_wrist": False, "blank_wrist": False, "block_inspect": False, "dark_held": 0}

        def shoot_filter(name, shot, hw):
            if name == "wrist" and fault_mode["blur_wrist"]:
                fault_mode["blur_wrist"] = False
                shot = dict(shot)
                shot["rgb"] = cv2.GaussianBlur(shot["rgb"], (41, 41), 10.0)
                return shot
            if name == "wrist" and fault_mode["blank_wrist"]:
                fault_mode["blank_wrist"] = False
                shot = dict(shot)
                shot["rgb"] = np.zeros_like(shot["rgb"])
                return shot
            if name == "inspect" and fault_mode["dark_held"]:
                fault_mode["dark_held"] += 1
                if fault_mode["dark_held"] > 2:  # 첫 장은 빈 아크릴 확인, 그 뒤가 상자를 들고 찍는 사진
                    shot = dict(shot)
                    shot["rgb"] = np.zeros_like(shot["rgb"])
                return shot
            if name == "inspect" and fault_mode["block_inspect"]:
                fault_mode["block_inspect"] = False
                shot = dict(shot)
                rgb = shot["rgb"].copy()
                rgb[200:1400, 300:1800] = (220, 40, 40)  # 아크릴 위 이물질 가림
                shot["rgb"] = rgb
                return shot
            return shot

        hw = FakeRegisterHardware(shoot_filter=shoot_filter)

        def add_wrong_product_same_size():
            _clear_belt(hw.world)
            cell = hw.world.cell
            sx, sy = hw.world.cfg["scan_slot_xy"]
            if "wrong8" not in cell._boxes:
                cell._add_box("wrong8", dict(product=8, barcode="top"), (50.0, 40.0, 40.0), (sx, sy, cell.z0 + 21.0), np.eye(3))
            else:
                cell.teleport_pose("wrong8", (sx, sy, cell.z0 + 21.0), np.eye(3))
            cell._active.append("wrong8")

        actions = [(None, "확인")]
        p0 = wrist_poses[0]  # up=bar(True), far=bar(False)
        # (a) 상자를 안 놓음
        actions.append((lambda: _clear_belt(hw.world), ""))
        # (b) 바코드 있어야 하는데 뒤집어 놓음(바코드 안 읽힘)
        actions.append((lambda: _place_box_on_scan(hw.world, p0.box_key, roll=math.pi, turn=0.0, height=p0.height), ""))
        # (c) 같은 크기지만 다른 상품(상품 8) 상자를 놓음
        actions.append((add_wrong_product_same_size, ""))
        # (d) 흐린 사진
        def put_p0_blur():
            fault_mode["blur_wrist"] = True
            _place_for_pose(hw.world, p0)
        actions.append((put_p0_blur, ""))
        # (e) 정상 통과
        actions.append((lambda: _place_for_pose(hw.world, p0), ""))

        # 두 번째 손목 자세(up=bar False): 바코드 있는 면을 위로 잘못 놓음 -> 거부 후 정상 통과
        p1 = wrist_poses[1]
        actions.append((lambda: _place_box_on_scan(hw.world, p1.box_key, roll=0.0, turn=0.0, height=p1.height), ""))
        actions.append((lambda: _place_for_pose(hw.world, p1), ""))

        # 나머지 손목 자세 정상
        for pose in wrist_poses[2:]:
            actions.append((lambda p=pose: _place_for_pose(hw.world, p), ""))

        # 첫 검사 카메라 자세: 아크릴 가림 1회 거부 -> 정상 통과
        def put_ins0_blocked():
            fault_mode["block_inspect"] = True
            _place_for_pose(hw.world, inspect_poses[0])
        actions.append((put_ins0_blocked, ""))
        # 상자를 든 채 찍은 사진이 까맣다: 물러나 스캔 지점에 내려놓고 다시 찍는다
        def put_ins0_dark():
            fault_mode["dark_held"] = 1
            _place_for_pose(hw.world, inspect_poses[0])
        actions.append((put_ins0_dark, ""))

        def put_ins0_again():
            fault_mode["dark_held"] = 0
            left = hw.world.cell.box(inspect_poses[0].box_key)
            self.assertLess(np.linalg.norm(left.center[:2] - np.asarray(hw.world.cfg["scan_slot_xy"], float)), 25.0)
            _place_for_pose(hw.world, inspect_poses[0])
        actions.append((put_ins0_again, ""))

        for pose in inspect_poses[1:]:
            actions.append((lambda p=pose: _place_for_pose(hw.world, p), ""))

        out_dir = self.folder / "reject_out"
        code = self._call_register("--slow", "--out", str(out_dir), hw=hw, keyboard=ScriptedPerson(actions))
        self.assertEqual(code, 0, self.screen)
        self.assertIn("상자를 찾지 못했습니다", self.screen)
        self.assertIn("바코드를 읽지 못했습니다", self.screen)
        self.assertIn("다른 바코드", self.screen)
        self.assertIn("사진이 흐립니다", self.screen)
        self.assertIn("바코드가 없는 면을 찍을 차례인데 바코드가 읽혔습니다", self.screen)
        self.assertIn("아크릴 위가 가려져 있습니다", self.screen)
        self.assertIn("검사 카메라 사진을 쓸 수 없습니다", self.screen)
        # 거절된 사진은 저장되지 않고 최종 통과 12장만 남음
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 12)
        self.assertEqual(len(list((out_dir / "raw" / "wrist").glob("*_raw.png"))), 8)
        self.assertEqual(len(list((out_dir / "raw" / "inspect").glob("*_raw.png"))), 4)

    # 6. 설정이나 카메라 보정이 바뀌면 중간 저장을 이어 쓰지 않음
    def test_does_not_resume_when_calibration_or_settings_change(self):
        wrist_poses, inspect_poses = self._plan()
        all_poses = [*wrist_poses, *inspect_poses]

        # 1단계만 찍고 중단해 중간 저장 생성
        hw1 = FakeRegisterHardware()
        actions1 = [(None, "확인"), (lambda: _place_for_pose(hw1.world, all_poses[0]), ""), (None, "q")]
        self.assertEqual(self._call_register("--slow", "--out", str(self.folder / "c1"), hw=hw1, keyboard=ScriptedPerson(actions1)), 1)
        old_partial = next((self.folder / "db_cache").glob("*.partial.pkl"))

        # (a) arms.yaml 내용 변경 (해시는 같지만 signature 변경) -> 이어 쓰지 않음
        arms_path = self.folder / "arms.yaml"
        arms_path.write_text(arms_path.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
        hw2 = FakeRegisterHardware()
        keys2 = ScriptedPerson([(None, "확인"), (None, "q")])
        self.assertEqual(self._call_register("--slow", "--out", str(self.folder / "c2"), hw=hw2, keyboard=keys2), 1)
        self.assertIn("카메라 보정이나 설정이 바뀌어 이전 중간 저장을 이어 쓰지 않고", self.screen)
        self.assertIn("[1/8]", self.screen)

        # (b) 카메라 보정값(pose) 변경 -> db_cache 해시 자체가 바뀌어도 감지하고 이어 쓰지 않음
        cams_path = self.folder / "cameras.yaml"
        cams_data = yaml.safe_load(cams_path.read_text(encoding="utf-8"))
        cams_data["cameras"]["inspect"]["pose"]["eye"][0] += 1.0
        cams_path.write_text(yaml.safe_dump(cams_data), encoding="utf-8")
        hw3 = FakeRegisterHardware()
        keys3 = ScriptedPerson([(None, "확인"), (None, "q")])
        self.assertEqual(self._call_register("--slow", "--out", str(self.folder / "c3"), hw=hw3, keyboard=keys3), 1)
        self.assertIn("카메라 보정이나 설정이 바뀌어 이전 중간 저장", self.screen)
        self.assertIn(old_partial.name, self.screen)
        self.assertIn("[1/8]", self.screen)

    # 7. 보조 카메라(assist)가 없거나 device가 비어 있어도 check / register / run이 모두 동작
    def test_first_day_workcell_only_reduces_products(self):
        real, first = load_config("workcell_real_setup.yaml"), load_config("workcell_real_first.yaml")
        self.assertEqual({k: v for k, v in real.items() if k != "products"}, {k: v for k, v in first.items() if k != "products"})
        self.assertEqual({p: v["type"] for p, v in real["products"].items()}, {p: v["type"] for p, v in first["products"].items()})
        wrist, inspect = flow_line.reference_photo_plan(first)
        self.assertEqual((len(wrist) + len(inspect), 2 * len(wrist) + len(inspect)), (23, 35))
        self.assertEqual([(b.product, b.barcode_face) for b in register_photos.required_boxes(first)],
                         [(0, "top"), (0, "front"), (2, "top"), (2, "front"), (4, "top")])

    def test_works_without_assist_camera(self):
        cams_path = self.folder / "cameras.yaml"
        cams_data = yaml.safe_load(cams_path.read_text(encoding="utf-8"))
        # assist가 device: null만 비워진 채로 남아 있는 경우도 허용
        cams_data["cameras"]["assist"] = dict(
            kind="uvc", device=None, resolution=[1920, 1080],
            intrinsics=cams_data["cameras"]["wrist"]["intrinsics"],
            pose=dict(eye=[-125.0, -291.0, 284.0], target=[-125.0, 0.0, 40.0], up=[0.0, 0.0, 1.0]),
        )
        cams_path.write_text(yaml.safe_dump(cams_data), encoding="utf-8")
        report, got = run_check.check_files(self.folder / "run.yaml", need_photos=False)
        self.assertTrue(report.ready, "\n".join(report.lines()))
        self.assertNotIn("assist", got.cfg["cameras"])
        self.assertTrue(any("보조 카메라(assist)는 쓰지 않습니다" in i.what for i in report.items))

        # 등록 사진 파일이 있으면 assist 없이 run_line check 와 run --slow 도 끝까지 동작한다
        merged = self._merged_cfg()
        with patch.object(flow, "_logger", None), contextlib.redirect_stdout(io.StringIO()):
            flow_line.configure_cli(["--config", "x", "--out", str(self.folder / "no_assist_ref"), "--no-movie"])
            line = flow_line.LineFlow(merged, cell=MockCell(merged))
            line.setup_db()
            flow.open_log().file.close()
            flow._logger = None
        hw_check = FakeRegisterHardware()
        self.assertEqual(self._call_run_line("check", hw=hw_check), 0, self.screen)
        self.assertNotIn("assist", hw_check.cameras.names)
        from test_real_run_line import FakeHardware as RunFakeHardware

        hw_run = RunFakeHardware([dict(type="small", product=2, layer=0, barcode="top", xy=[250, 0], yaw=0)])
        code = self._call_run_line(
            "run", "--slow", "--out", str(self.folder / "no_assist_run"),
            hw=hw_run, keyboard=Typed("확인", *[""] * 6),
        )
        self.assertEqual(code, 0, self.screen)
        self.assertNotIn("assist", hw_run.cameras.names)

    # 8. 자리·사진 품질 검사 경계값(2개 이상, 위치 이탈, 기울어짐, 방향 어긋남, 크기·눕힘 불일치, 화면 밖 잘림, 손가락 가림)
    def test_validate_placed_box_and_face_photo_edge_cases(self):
        from cell_logic import Box

        scan_xy = np.array([125.0, 0.0])
        ok_box = Box("b0", 2, np.array([125.0, 0.0, 95.0]), np.eye(3), (50.0, 40.0, 40.0))
        self.assertIsNone(register_photos.validate_placed_box([ok_box], scan_xy, 0.0, (50.0, 40.0, 40.0), 2)[1])
        self.assertIn("2개", register_photos.validate_placed_box([ok_box, ok_box], scan_xy, 0.0, (50.0, 40.0, 40.0), 2)[1])
        far_box = Box("b0", 2, np.array([160.0, 0.0, 95.0]), np.eye(3), (50.0, 40.0, 40.0))
        self.assertIn("벗어나", register_photos.validate_placed_box([far_box], scan_xy, 0.0, (50.0, 40.0, 40.0), 2)[1])
        tilted = Box("b0", 2, np.array([125.0, 0.0, 95.0]), rpy_matrix(math.radians(25.0), 0.0, 0.0), (50.0, 40.0, 40.0))
        self.assertIn("기울어", register_photos.validate_placed_box([tilted], scan_xy, 0.0, (50.0, 40.0, 40.0), 2)[1])
        turned = Box("b0", 2, np.array([125.0, 0.0, 95.0]), rpy_matrix(0.0, 0.0, math.radians(30.0)), (50.0, 40.0, 40.0))
        self.assertIn("돌아가", register_photos.validate_placed_box([turned], scan_xy, 0.0, (50.0, 40.0, 40.0), 2)[1])
        wrong_size = Box("b0", 0, np.array([125.0, 0.0, 95.0]), np.eye(3), (80.0, 40.0, 40.0))
        self.assertIn("다른 크기의 상자", register_photos.validate_placed_box([wrong_size], scan_xy, 0.0, (50.0, 40.0, 40.0), 2)[1])
        wrong_ori = Box("b0", 5, np.array([125.0, 0.0, 95.0]), rpy_matrix(math.pi / 2, 0.0, 0.0), (60.0, 40.0, 25.0))
        self.assertIn("눕힌 방향이 다릅니다", register_photos.validate_placed_box([wrong_ori], scan_xy, 0.0, (60.0, 40.0, 25.0), 5)[1])

        cam = dict(eye=np.array([125.0, 0.0, 240.0]), look=np.array([0.0, 0.0, -1.0]), up=np.array([0.0, 1.0, 0.0]), hfov=60.0, res=(640, 480))
        rng = np.random.default_rng(0)
        textured = rng.integers(0, 255, (320, 400, 3), dtype=np.uint8)
        # 화면 밖 잘림
        off_box = Box("b0", 2, np.array([400.0, 0.0, 95.0]), np.eye(3), (50.0, 40.0, 40.0))
        err, _, _ = register_photos.validate_face_photo(
            textured, textured, textured, cam, off_box, "top",
            expected_product=2, expect_barcode=False, db={}, decode_fn=lambda _: None,
        )
        self.assertIn("화면 밖으로 잘렸습니다", err)
        # 손가락 가림 마스크 겹침
        full_hidden = np.ones((480, 640), dtype=bool)
        err, _, _ = register_photos.validate_face_photo(
            textured, textured, textured, cam, ok_box, "top",
            expected_product=2, expect_barcode=False, db={}, hidden_mask=full_hidden, decode_fn=lambda _: None,
        )
        self.assertIn("손가락이 상자 면을 가렸습니다", err)
        # 까만(단색) 사진
        black = np.zeros((320, 400, 3), dtype=np.uint8)
        err, _, _ = register_photos.validate_face_photo(
            black, black, black, cam, ok_box, "top",
            expected_product=2, expect_barcode=False, db={}, decode_fn=lambda _: None,
        )
        self.assertIn("까맣거나 한 가지 색", err)


if __name__ == "__main__":
    unittest.main()

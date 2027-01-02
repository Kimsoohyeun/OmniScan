"""사람이 치는 명령(real/run_line.py)을 가짜 장치로 처음부터 끝까지 지나가 본다."""

import contextlib
import io
import json
import os
import pickle
import shutil
import signal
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
from real import arms as real_arms, run_check, run_line
from real.arms import build_pair
from real.device import DeviceStopped
from real.person import Keyboard, Person, where_is
from real.run_config import merge_cameras
from test_mock_cell import FIXTURES, ColorFeatures
from test_real_device import Rig

BOX = dict(type="small", product=2, layer=0, barcode="top")
LIMITS = dict(park_rad_s=0.2, max_step=[3, 3, 3, 3, 3, 8], tracking_deg=[4] * 5, tracking_s=0.5, load=[700] * 6, load_s=1.0,
              temperature_c=55, read_failures=3, gripper_torque_limit=200)


class Typed:
    """사람이 치는 말. 묻기 전에 미리 친 것은 진짜처럼 버려지므로, 물은 뒤에 하나씩 준다."""

    is_terminal = True

    def __init__(self, *answers):
        self.answers, self.asked, self.on_ask = list(answers), 0, None

    def forget(self):
        self.asked += 1
        if self.on_ask:
            self.on_ask(self.asked)

    def line(self):
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


class FakeHardware(run_line.Hardware):
    threads = False

    def __init__(self, pile):
        self.time, self._clock = fake.fake_clock()
        self.pile, self.world, self.followers = pile, None, {}
        self.cameras = self.motion = None
        self.on_open = lambda hw: None

    def clock(self):
        return self._clock

    def _world(self, got):
        if self.world is None:
            self.world = fake.World(got.cfg | {"pile": self.pile}, clock=self._clock)
            self.cameras, self.motion = fake.FakeCameras(self.world), fake.FakeMotion(self.world)
            self.followers = {n: fake.WorldFollower(n, self._clock, self.world) for n in ("arm1", "arm2")}
            self.on_open(self)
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


class RunLineTest(unittest.TestCase):
    """준비가 다 된 설정 폴더 하나를 만들고, 시험마다 복사해 하나씩 망가뜨린다."""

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
    def _write(cls, folder):
        folder.mkdir()
        cell = load_config("workcell_stage2_fast.yaml")
        cameras = {n: c | {"resolution": [v // 2 for v in c["resolution"]]} if n in ("table", "assist") else c for n, c in cell["cameras"].items()}
        (folder / "cell.yaml").write_text(yaml.safe_dump(dict(cameras=cameras, base="workcell_stage2_fast.yaml", products={2: cell["products"][2]},
                                                              belt=cell["belt"] | {"error_mm": 8}, pile=[])))
        cfg = load_config(str(folder / "cell.yaml"))
        cameras = fake.camera_yaml(cfg)
        (folder / "cameras.yaml").write_text(yaml.safe_dump(cameras))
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
            **{k: f"{k}.yaml" for k in ("arms", "cameras", "motion", "link")})))
        # 등록 사진과 가림 파일은 실물에서 만드는 길이 아직 없어, 모의 셀이 순간 이동으로 찍은 것을 쓴다.
        merged = merge_cameras(cfg, cameras) | {"pile": []}
        with patch.object(flow, "_logger", None), patch.object(flow_line, "OUT_ROOT", folder), contextlib.redirect_stdout(io.StringIO()):
            flow_line.configure_cli(["--config", "x", "--out", str(folder / "ref"), "--no-movie"])
            line = flow_line.LineFlow(merged, cell=MockCell(merged))
            line.setup_db()
            line.hidden()
            flow.open_log().file.close()
            # 검사 카메라 사진을 빼면 흐름이 한 면만 보고 판정한다. 자세를 찾는 시간이 줄어 시험이 짧아진다.
            path = Path(line.db_cache_path())
            data = pickle.loads(path.read_bytes())
            data["refs"] = {k: v for k, v in data["refs"].items() if k[1] != "inspect"}
            path.write_bytes(pickle.dumps(data))

    def setUp(self):
        self.folder = self.root / self._testMethodName
        shutil.copytree(self.ready, self.folder)
        for module in ("config", "real.run_config", "real.run_check"):
            p = patch(f"{module}.HERE", self.folder)
            p.start()
            self.addCleanup(p.stop)
        shutil.copy(Path(flow_line.__file__).parent / "workcell_stage2_fast.yaml", self.folder)
        for base in ("workcell_line.yaml", "workcell.yaml"):
            shutil.copy(Path(flow_line.__file__).parent / base, self.folder)
        p = patch.object(flow_line, "OUT_ROOT", self.folder)
        p.start()
        self.addCleanup(p.stop)
        self.screen = ""

    def edit(self, name, change):
        path = self.folder / name
        data = yaml.safe_load(path.read_text())
        change(data)
        path.write_text(yaml.safe_dump(data))

    def call(self, *argv, hw=None, keyboard=None):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = run_line.main([argv[0], "--config", str(self.folder / "run.yaml"), *argv[1:]],
                                 hardware=hw or FakeHardware([]), keyboard=keyboard)
        self.screen = out.getvalue()
        return code

    def run_cell(self, hw, *argv, keyboard=None):
        code = self.call("run", "--out", str(self.folder / "result"), *argv, hw=hw, keyboard=keyboard or Typed("확인"))
        self.result = json.loads((self.folder / "result" / "summary.json").read_text()) if (self.folder / "result" / "summary.json").is_file() else None
        return code

    def assert_stopped(self, hw, code, words, kind, expected=1):
        self.assertEqual(code, expected, self.screen)
        self.assertIn(words, self.screen)
        self.assertIn("멈췄습니다. 까닭:", self.screen)
        self.assertEqual((self.result["stopped"]["reason"], self.result["real_run"]["finished"]), (kind, False))
        self.assertIn("멈췄습니다. 까닭:", (self.folder / "result" / "console.log").read_text(encoding="utf-8"))
        for _ in range(60):
            hw.time.sleep(1 / 60)
            hw.world.advance()
        travel = hw.world.belt_travel
        hw.time.sleep(1)
        hw.world.advance()
        self.assertEqual((hw.world.belt_speed, hw.world.belt_travel), (0, travel))
        for f in hw.followers.values():
            self.assertTrue(f.torque_enabled)
            self.assertEqual(f.disable_count, 0)

    # ---- check ----
    def test_check_passes_when_everything_is_ready(self):
        hw = FakeHardware([BOX | dict(xy=[0, 0], yaw=0)])
        self.assertEqual(self.call("check", hw=hw), 0, self.screen)
        self.assertIn("준비가 끝났습니다", self.screen)
        self.assertEqual({c[0] for c in hw.motion.log}, {"status"})
        for f in hw.followers.values():
            self.assertFalse(f.torque_enabled)
            self.assertEqual((f.writes, f.last_goal), ([], None))

    def test_check_tells_what_to_do_for_each_missing_thing(self):
        def drop(name):
            return lambda: (self.folder / name).unlink()

        def edit(name, change):
            return lambda: self.edit(name, change)

        def photos():
            next(p for p in (self.folder / "db_cache").glob("*.pkl")).unlink()

        def mask():
            next(p for p in (self.folder / "db_cache").glob("*.png")).unlink()

        def narrow(low):
            def change():
                path = self.folder / "arm1.json"
                data = json.loads(path.read_text())
                data["model_deg"][0][1] = low
                path.write_text(json.dumps(data))
            return change

        cases = {
            "run.yaml 없음": (drop("run.yaml"), "cp real/run.example.yaml"),
            "연결 방식 빔": (edit("run.yaml", lambda d: d.pop("connection")), "jetson"),
            "작업 셀 없음": (drop("cell.yaml"), "작업 셀 설정 cell.yaml을 읽지 못했습니다"),
            "arms.yaml 없음": (drop("arms.yaml"), "cp real/arms.example.yaml"),
            "작업 셀이 서로 다름": (edit("arms.yaml", lambda d: d.update(workcell="other.yaml")), "같은 파일 이름"),
            "포트 빔": (edit("arms.yaml", lambda d: d["arms"]["arm1"].update(port=None)), "ls -l /dev/serial/by-id/"),
            "포트 뽑힘": (edit("arms.yaml", lambda d: d["arms"]["arm1"].update(port=str(self.by_id / "gone"))), "USB 케이블"),
            "포트 겹침": (edit("arms.yaml", lambda d: d["arms"]["arm1"].update(port=d["arms"]["arm2"]["port"])), "같은 포트"),
            "한도 빔": (edit("arms.yaml", lambda d: d["arms"]["arm2"].pop("limits")), "limits"),
            "각도 대응 없음": (drop("arm2.json"), "map arm2"),
            "접은 자세가 범위 밖": (narrow(-90.0), "접은 자세가 들어 있지 않습니다"),
            "cameras.yaml 없음": (drop("cameras.yaml"), "cp real/cameras.example.yaml"),
            "렌즈 보정 없음": (edit("cameras.yaml", lambda d: d["cameras"]["table"].update(intrinsics=None)), "lens table"),
            "자리 보정 없음": (edit("cameras.yaml", lambda d: d["cameras"]["top"].update(pose=None)), "pose top"),
            "사진 크기 없음": (edit("cameras.yaml", lambda d: d["cameras"]["inspect"].update(resolution=None)), "사진 크기를 적으세요"),
            "손목 카메라가 달린 팔": (edit("cameras.yaml", lambda d: d["cameras"]["wrist"].pop("mount")), "wrist wrist"),
            "바뀌는 장치 이름": (edit("cameras.yaml", lambda d: d["cameras"]["table"].update(device="/dev/video2")), "/dev/v4l/by-path/"),
            "motion.yaml 없음": (drop("motion.yaml"), "cp real/motion.example.yaml"),
            "뒤로 가는 속도 안 잼": (edit("motion.yaml", lambda d: d["belt"].update(reverse={})), "calibrate-belt --dir reverse"),
            "벨트 속도가 다름": (edit("motion.yaml", lambda d: d["belt"]["forward"][50].update(speed_mm_s=61.5)), "belt.speed를 잰 값 61.5"),
            "벨트 오차가 큼": (edit("motion.yaml", lambda d: d["belt"]["forward"][50].update(offset_mm=-9.0)), "error_mm: 13"),
            "link.yaml 없음": (drop("link.yaml"), "cp real/link.example.yaml"),
            "비밀 파일 없음": (edit("link.yaml", lambda d: d.update(host="192.168.50.2")), "make-token"),
            "등록 사진 없음": (photos, "real.register_photos"),
            "가림 파일 없음": (mask, "real.wrist_mask"),
            "모델 없음": (drop("model.pt"), "segment.weights"),
        }
        whole = self.folder
        for name, (breaks, words) in cases.items():
            with self.subTest(name):
                shutil.rmtree(whole)
                shutil.copytree(self.ready, whole)
                for base in ("workcell_stage2_fast.yaml", "workcell_line.yaml", "workcell.yaml"):
                    shutil.copy(Path(flow_line.__file__).parent / base, whole)
                breaks()
                self.assertEqual(self.call("check", "--offline"), 2, self.screen)
                todo = [line for line in self.screen.splitlines() if line.startswith("[할 일]")]
                self.assertEqual(len(todo), 1, self.screen)
                self.assertIn(words, self.screen)
                self.assertRegex(self.screen, r"할 일이 \d개 남았습니다")

    def test_check_names_each_dead_connection(self):
        def link_down(hw):
            hw.motion.dead = True

        def camera_down(hw):
            hw.cameras.fail["inspect"] = 9

        def arm_down(hw):
            hw.followers["arm2"].fail_from = 0

        for change, words in ((link_down, "벨트·턴테이블에 연결하지 못했습니다"), (camera_down, "아래 검사 카메라(inspect) 사진을 찍지 못했습니다"),
                              (arm_down, "arm2의 값을 읽지 못했습니다")):
            with self.subTest(words):
                hw = FakeHardware([])
                hw.on_open = change
                self.assertEqual(self.call("check", hw=hw), 2)
                self.assertIn(words, self.screen)

    def test_dead_belt_points_at_the_computer_the_devices_are_plugged_into(self):
        for connection, here, elsewhere in (("local", "USB 허브 전원", "Jetson"), ("jetson", "real.link serve", "USB 허브 전원")):
            with self.subTest(connection):
                self.edit("run.yaml", lambda d: d.update(connection=connection))
                hw = FakeHardware([])
                hw.on_open = lambda hw: setattr(hw.motion, "dead", True)
                self.assertEqual(self.call("check", hw=hw), 2)
                self.assertIn("벨트·턴테이블에 연결하지 못했습니다", self.screen)
                self.assertIn(here, self.screen)
                self.assertNotIn(elsewhere, self.screen)

    def test_example_config_runs_everything_on_one_computer(self):
        example = Path(run_line.__file__).with_name("run.example.yaml")
        run = run_check.load_run_config(example)
        self.assertEqual(run.connection, "local")
        self.assertNotIn("link", run.files)

    def test_help_and_example_config_work_without_devices(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as done:
            run_line.main(["--help"])
        self.assertEqual(done.exception.code, 0)
        self.assertIn("run --slow", out.getvalue())

    # ---- see ----
    def test_see_draws_boxes_without_touching_arms_or_belt(self):
        hw = FakeHardware([BOX | dict(xy=[0, -20], yaw=20), BOX | dict(xy=[90, 10], yaw=0)])
        self.assertEqual(self.call("see", "--out", str(self.folder / "seen"), hw=hw), 0, self.screen)
        self.assertIn("크기와 자리를 잰 상자 2개", self.screen)
        self.assertTrue((self.folder / "seen" / "boxes.png").is_file())
        self.assertEqual((hw.motion.log, hw.cameras.names), ([], ["top"]))

    # ---- run ----
    def test_run_needs_a_keyboard_and_a_yes(self):
        hw = FakeHardware([])
        self.assertEqual(self.call("run", hw=hw, keyboard=SimpleNamespace(is_terminal=False)), 2)
        self.assertIn("키보드", self.screen)
        self.assertIsNone(hw.world)

        hw = FakeHardware([BOX | dict(xy=[0, 0], yaw=0)])
        self.assertEqual(self.run_cell(hw, keyboard=Typed("네", "q")), 1)
        self.assertIn("팔은 움직이지 않았습니다", self.screen)
        for f in hw.followers.values():
            self.assertFalse(f.torque_enabled)

    def test_one_box_from_start_to_finish(self):
        hw = FakeHardware([BOX | dict(xy=[125 + 125, 0], yaw=0)])
        code = self.run_cell(hw, "--slow", keyboard=Typed("확인", *[""] * 9))
        self.assertEqual(code, 0, self.screen)
        run = self.result["real_run"]
        self.assertTrue(run["finished"])
        self.assertEqual(run["arm_pace"], 0.5)
        self.assertEqual(len(self.result["outcomes"]), 1, self.result["outcomes"])
        self.assertEqual("끝까지 처리하지 못한 상자가 1개" in self.screen, self.result["outcomes"][0]["result"] in run_line.UNFINISHED, self.screen)
        self.assertEqual(hw.world.belt_speed, 0)
        for f in hw.followers.values():
            np.testing.assert_allclose(np.degrees(f.arm.joints()[1:5]), [-100, 92, 70, 0], atol=0.2)
            self.assertTrue(f.torque_enabled)
        self.assertTrue((self.folder / "result" / "log.jsonl").is_file())

    def test_faults_during_the_run(self):
        """흐름이 도는 중에 하나씩 망가뜨린다. 모두 벨트가 서고, 힘을 풀지 않고, 결과가 남고, 0이 아닌 값으로 끝난다."""
        def at_shot(number, action):
            def opened(hw):
                def shoot(name):
                    if len(hw.cameras.names) == number:
                        action(hw)
                hw.cameras.on_shoot = shoot
            return opened

        def at_belt(action):
            def opened(hw):
                run = hw.motion.belt_run

                def belt_run(*args, **kw):
                    done = run(*args, **kw)
                    action(hw)
                    return done
                hw.motion.belt_run = belt_run
            return opened

        def overload(hw):
            hw.followers["arm1"].load["shoulder_lift"] = 950

        def unplug_arm(hw):
            hw.followers["arm2"].fail_from = 0

        def unplug_link(hw):
            hw.motion.dead = True
            hw.world.cut_belt()  # Jetson이 노트북 신호가 끊긴 것을 보고 세운다

        def bug(hw):
            raise ZeroDivisionError("시험용 오류")

        def blind(hw):
            hw.cameras.fail["top"] = 999

        def send(number):
            return lambda hw: os.kill(os.getpid(), number)

        cases = (
            ("팔 과부하", at_belt(overload), "부하 초과", "arms", 1),
            ("팔 통신 끊김", at_belt(unplug_arm), "연속 읽기 실패", "arms", 1),
            ("랜선 빠짐", at_belt(unplug_link), "연결이 끊겼습니다", "motion", 1),
            ("프로그램 오류", at_shot(8, bug), "시험용 오류", "error", 1),
            ("카메라 꺼짐", at_shot(6, blind), "위 카메라(top)", "camera", 1),
            ("도중에 카메라 꺼짐", at_shot(10, blind), "top 카메라", "camera", 1),
            ("Ctrl-C", at_belt(send(signal.SIGINT)), "Ctrl-C", "signal", 130),
            ("터미널 닫힘", at_belt(send(signal.SIGHUP)), "터미널이 닫혀", "signal", 129),
            ("종료 신호", at_belt(send(signal.SIGTERM)), "종료 신호", "signal", 143),
        )
        for name, opened, words, kind, expected in cases:
            with self.subTest(name):
                shutil.rmtree(self.folder / "result", ignore_errors=True)
                hw = FakeHardware([BOX | dict(xy=[60, 0], yaw=0)])
                hw.on_open = opened
                code = self.run_cell(hw)
                self.assert_stopped(hw, code, words, kind, expected)
                self.assertIn("stats", self.result)
                self.assertEqual(bool(self.result["stopped"]["unconfirmed"]), name in ("팔 통신 끊김", "랜선 빠짐"))


class PersonTest(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"SO101_DIR": str(FIXTURES)})
        env.start()
        self.addCleanup(env.stop)
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.rig = Rig()
        self.addCleanup(self.rig.device.close)
        self.said = []

    def person(self, keys):
        person = Person(self.rig.device, self.rig.cfg, keys, lambda: self.tmp, self.said.append, lambda: self.cell.pile())
        self.cell = self.rig.tracked(person=person)
        self.cell.look()
        return person

    def test_person_takes_the_marked_box_away(self):
        keys = Typed("")
        person = self.person(keys)
        name = max(self.cell.observed, key=lambda n: self.cell.box(n).center[0])
        real = max(self.rig.world.cell.pile(), key=lambda b: b.center[0])

        def take(asked):  # 묻는 때에는 벨트가 섰고 팔이 비켜 있다
            self.assertEqual(self.rig.world.belt_speed, 0)
            self.assertTrue(self.rig.device.arms_clear())
            self.rig.world.cell.put_away(real.id)
        keys.on_ask = take
        self.cell.belt_run(1)
        self.cell.wait(0.2)
        self.cell.ask_person(name, "바코드가 보이지 않습니다")
        self.assertEqual(len(self.cell.pile()), 2)
        text = "\n".join(self.said)
        self.assertIn("바코드가 보이지 않습니다", text)
        self.assertIn("벨트 ", text)
        self.assertIn("Enter", text)
        picture = self.tmp / "person" / "01.png"
        self.assertIn(str(picture), text)
        red = (cv2.imread(str(picture))[..., ::-1] == [255, 0, 0]).all(axis=2)
        self.assertGreater(red.sum(), 100)
        self.assertEqual(person.calls, [{"box": name, "why": "바코드가 보이지 않습니다"}])

    def test_q_and_a_closed_keyboard_stop_safely(self):
        for keys, words in ((Typed("q"), "그만하기"), (Typed(), "입력이 끊겨")):
            with self.subTest(words):
                self.rig = Rig()
                self.person(keys)
                with self.assertRaisesRegex(DeviceStopped, words):
                    self.cell.ask_person(next(iter(self.cell.observed)), "시험")
                self.assertTrue(all(f.torque_enabled for f in self.rig.followers.values()))

    def test_arms_are_watched_while_waiting_for_the_person(self):
        class Slow(Typed):
            def line(keys):
                if keys.asked:
                    self.rig.followers["arm2"].load["elbow_flex"] = 900
                return None
        self.person(Slow())
        with self.assertRaisesRegex(DeviceStopped, "부하 초과"):
            self.cell.ask_person(next(iter(self.cell.observed)), "시험")

    def test_nobody_is_called_while_an_arm_is_in_the_way(self):
        """셀이 먼저 빈 팔을 접지만, 접으라는 말만 믿지 않고 실제 각을 읽어 비켰을 때만 부른다."""
        for who in ("접으라고 해도 오지 않는 팔", "셀을 거치지 않고 부름"):
            with self.subTest(who):
                self.rig = Rig()
                self.addCleanup(self.rig.device.close)
                keys = Typed("")
                person = self.person(keys)
                arm = self.rig.device.arms["arm1"]
                arm.move(arm.park_q + np.radians([0, 30, 0, 0, 0]))
                with patch.object(arm, "park") as park, self.assertRaisesRegex(DeviceStopped, "팔이 비켜 있지 않아"):
                    if who.startswith("셀"):
                        person("track0", None, "시험")
                    else:
                        self.cell.ask_person(next(iter(self.cell.observed)), "시험")
                self.assertEqual(park.called, not who.startswith("셀"))
                self.assertEqual(keys.asked, 0)

    def test_free_arm_is_folded_before_the_person_is_called(self):
        keys, clear = Typed(""), []
        self.person(keys)
        keys.on_ask = lambda asked: clear.append(self.rig.device.arms_clear())
        arm = self.rig.device.arms["arm1"]
        arm.move(arm.park_q + np.radians([0, 30, 0, 0, 0]))
        self.assertFalse(self.rig.device.arms_clear())
        self.cell.ask_person(next(iter(self.cell.observed)), "시험")
        self.assertEqual(clear, [True])

    def test_box_in_hand_is_taken_without_moving_that_arm(self):
        """쥔 팔은 비키지 않고 버티고, 사람이 받쳤다고 한 다음에만 그리퍼가 벌어진다."""
        keys = Typed("", "")
        person = self.person(keys)
        arm = self.rig.device.arms["arm2"]
        arm.move(arm.park_q + np.radians([0, 30, 0, 0, 0]))
        arm.gripper(0.0, 0.3)
        name, before, jaws = next(iter(self.cell.observed)), arm.joints()[:-1], []
        self.cell._pending_grip = ("arm2", name)
        keys.on_ask = lambda asked: jaws.append(float(arm.joints()[-1]))
        self.assertTrue(self.cell.hand_over(self.cell.arms["arm2"], name, "상자를 놓을 곳이 없습니다.", 0.8))
        np.testing.assert_allclose(arm.joints()[:-1], before, atol=0.02)
        self.assertLess(jaws[0], 0.1)
        self.assertGreater(jaws[1], 0.7)
        text = "\n".join(self.said)
        self.assertIn("Arm 2(검은색)", text)
        self.assertLess(text.index("받친 다음 Enter"), text.index("손을 완전히 뺀 다음 Enter"))
        self.assertEqual(len(person.calls), 2)
        other = self.rig.device.arms["arm1"]
        other.move(other.park_q + np.radians([0, 30, 0, 0, 0]))
        with self.assertRaisesRegex(DeviceStopped, "팔이 비켜 있지 않아"):  # 다른 팔이 나와 있으면 부르지 않는다
            person._make_safe("arm2")

    def test_several_boxes_are_asked_for_at_once(self):
        keys = Typed("")
        person = self.person(keys)
        name, *others = self.cell.observed
        self.cell.ask_person(name, "자리가 찼습니다", also=tuple(others))
        self.assertEqual((keys.asked, person.calls), (1, [{"box": name, "why": "자리가 찼습니다", "count": 1 + len(others)}]))
        self.assertIn(f"상자를 {1 + len(others)}개 치워", "\n".join(self.said))
        self.assertFalse({name, *others} & {b.id for b in self.cell.pile()})  # 남아 있으면 새 이름으로 다시 본다

    def test_place_words(self):
        cfg = self.rig.cfg
        real = load_config("workcell_real_setup.yaml")
        for xy, words in (((280, -90), "정상 자리"), ((-289, 115), "왼쪽 격리 트레이"), ((275, 115), "오른쪽 격리 트레이")):
            self.assertIn(words, where_is(real, SimpleNamespace(center=np.array([*xy, 20.0]))))
        self.assertIn("5.5mm부터 164.5mm", run_check.spot_words(real["normal_spot"]))
        for xy, words in (((-150, 0), "벨트 왼쪽"), ((0, 0), "벨트 가운데"), ((0, 170), "턴테이블 위"), ((0, -100), "앞쪽(사람 쪽)")):
            box = SimpleNamespace(center=np.array([*xy, 90.0]))
            self.assertIn(words, where_is(cfg, box))
        self.assertIn("모르는", where_is(cfg, None))

    def test_keyboard_ignores_what_was_typed_before_the_question(self):
        reading, writing = os.pipe()
        with os.fdopen(reading, "rb", 0) as stream:
            keys = Keyboard(stream)
            os.write(writing, b"\n\n")
            keys.forget()
            self.assertIsNone(keys.line())
            os.write(writing, "확인\n".encode())
            self.assertEqual(keys.line(), "확인")
            os.close(writing)
            with self.assertRaises(EOFError):
                keys.line()


if __name__ == "__main__":
    unittest.main()

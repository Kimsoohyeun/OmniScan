"""실물 스캔 셀을 돌리는 명령.

  python -m real.run_line check         준비가 됐는지 본다. 아무것도 움직이지 않는다
  python -m real.run_line see           위 카메라로 상자를 찾아 그림으로 남긴다. 아무것도 움직이지 않는다
  python -m real.run_line run --slow    팔을 천천히 움직이며 끝까지 돌린다
  python -m real.run_line run           평소 속도로 돌린다

sim_isaac 폴더에서 실행한다. 처음이면 docs/실물/실행.md를 위에서부터 따라 한다.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import signal
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

from config import OUT
from real import run_check
from real.arms import ARM_NAMES, build_pair, open_drive
from real.clock import TickClock
from real.device import DeviceStopped, RealDevice
from real.person import Keyboard, Person, mark_boxes
from real.run_config import DEPTH_CAMERAS, resolve
from real.segment import Segmenter

DONE, STOPPED, NOT_READY = 0, 1, 2
SIGNALS = {signal.SIGINT: ("Ctrl-C를 눌러 멈췄습니다.", 130), signal.SIGTERM: ("종료 신호를 받아 멈췄습니다.", 143)}
if hasattr(signal, "SIGHUP"):
    SIGNALS[signal.SIGHUP] = ("터미널이 닫혀 멈췄습니다.", 129)
UNFINISHED = ("실패", "떨어뜨림", "배출 대기", "사람 호출")  # 흐름은 사람이 치운 것으로 치지만 실물에는 상자가 그대로 있다
RELEASE = "  팔은 그 자리에서 힘을 주고 있습니다. 상자를 들고 있으면 먼저 상자를 손으로 받치세요.\n" \
          "  힘을 풀려면 팔을 받친 뒤: python -m real.arms --config {arms} relax arm1 (arm2도 똑같이)"


class Hardware:
    """진짜 장치를 여는 곳. 시험에서는 이 객체만 가짜로 바꾼다."""

    threads = True

    def clock(self) -> TickClock:
        return TickClock()

    @contextlib.contextmanager
    def cameras_and_motion(self, got: run_check.Prepared, *, motion: bool = True):
        if got.run.connection == "jetson":
            from real.link import open_remote

            cameras, mover = open_remote(got.run.files["link"])
        else:
            from real.cameras import CameraManager
            from real.motion import MotionController

            cameras = CameraManager(got.cameras)
            mover = MotionController(got.motion) if motion else None
        with contextlib.ExitStack() as stack:
            stack.callback(getattr(cameras, "close", None) or cameras.close_all)
            if motion:
                stack.callback(mover.close)
                mover.connect()
            yield cameras, mover if motion else None

    @contextlib.contextmanager
    def arms(self, got: run_check.Prepared, clock: TickClock):
        with contextlib.ExitStack() as stack:
            drives = {n: stack.enter_context(open_drive(got.arms[n])) for n in ARM_NAMES}
            yield build_pair(got.arms, drives, got.run.files["arms"].parent, got.workcell, clock)

    def segmenter(self, got: run_check.Prepared):
        segment = Segmenter(got.run.segment["weights"], got.run.segment["device"], got.run.segment["score"])
        segment.load()
        return segment


class Tee:
    """화면에 나온 말을 파일에도 남긴다. 터미널이 닫혀 화면에 못 써도 프로그램은 이어진다."""

    def __init__(self, screen, file) -> None:
        self._screen, self._file = screen, file

    def write(self, text: str) -> int:
        for out in (self._screen, self._file):
            with contextlib.suppress(OSError, ValueError):
                out.write(text)
        return len(text)

    def flush(self) -> None:
        for out in (self._screen, self._file):
            with contextlib.suppress(OSError, ValueError):
                out.flush()

    def __getattr__(self, name):
        return getattr(self._screen, name)


class Signals:
    """Ctrl-C, 터미널 닫힘, 종료 신호. 처음 하나만 멈춤으로 바꾸고, 멈추는 동안 또 와도 하던 일을 끊지 않는다."""

    def __init__(self) -> None:
        self.device: RealDevice | None = None
        self.stopping = False
        self.exit_code: int | None = None

    def __enter__(self) -> "Signals":
        self._old = {}
        with contextlib.suppress(ValueError):  # 주 스레드가 아니면 신호를 받을 수 없다
            for number in SIGNALS:
                self._old[number] = signal.signal(number, self._handle)
        return self

    def __exit__(self, *_) -> None:
        for number, old in self._old.items():
            signal.signal(number, old)

    def _handle(self, number, frame) -> None:
        if self.stopping:
            with contextlib.suppress(Exception):
                print("멈추는 중입니다. 잠시 기다리세요.", flush=True)
            return
        self.stopping = True
        message, self.exit_code = SIGNALS[number]
        if self.device is not None:
            self.device.trip("signal", message)
        raise DeviceStopped("signal", message)


def show(report: run_check.Report, start: int = 0) -> int:
    for line in report.lines(start):
        print(line)
    return len(report.items)


def connect_failed(report: run_check.Report, what: str, exc: BaseException, todo: str) -> None:
    report.bad(f"{what}에 연결하지 못했습니다. {exc}", todo)


ARMS_TODO = "팔 전원과 USB 케이블을 보고 docs/실물/팔_연결.md의 4번(read)으로 확인하세요."


# ---- check ----
def command_check(args, hw: Hardware) -> int:
    report, got = run_check.check_files(args.config)
    done = show(report)
    if args.offline:
        print("장치 연결은 보지 않았습니다. 장치를 켠 뒤 --offline 없이 다시 하세요.")
    else:
        if got.cfg is not None and got.motion is not None:
            print("카메라와 벨트에 연결해 봅니다. 움직이지 않습니다.")
            try:
                with hw.cameras_and_motion(got) as (cameras, motion):
                    run_check.check_motion(report, motion, got.cfg["belt"]["speed"], got.run.connection)
                    run_check.check_cameras(report, cameras, got.cfg, list(got.cfg["cameras"]), got.run.connection)
            except Exception as exc:  # noqa: BLE001 - 무엇이 막혔든 다음 장치도 본다
                connect_failed(report, "카메라나 벨트", exc, run_check.CONNECT_TODO[got.run.connection])
        else:
            report.skip("카메라와 벨트 연결. 위의 설정을 먼저 채우세요.")
        if got.arms is not None:
            try:
                with hw.arms(got, hw.clock()) as pair:
                    run_check.check_arms(report, pair)
            except Exception as exc:  # noqa: BLE001
                connect_failed(report, "팔", exc, ARMS_TODO)
        else:
            report.skip("팔 연결. 위의 설정을 먼저 채우세요.")
        show(report, done)
    left = sum(i.state == "할 일" for i in report.items)
    print()
    if left:
        print(f"할 일이 {left}개 남았습니다. 맨 위의 것부터 하나씩 하고 다시 check를 하세요.")
        return NOT_READY
    print("설정은 다 됐습니다." if args.offline else "준비가 끝났습니다. 다음: python -m real.run_line run --slow")
    return DONE


# ---- see ----
def command_see(args, hw: Hardware) -> int:
    from tracked_cell import TrackedCell

    report, got = run_check.check_files(args.config, need_arms=False, need_motion=False)
    show(report)
    if not report.ready:
        print("\n위의 '할 일'을 먼저 하세요.")
        return NOT_READY
    folder = Path(args.out) if args.out else OUT / "real_see" / time.strftime("%Y%m%d-%H%M%S")
    print("상자 찾기 모델을 불러옵니다.")
    segment = hw.segmenter(got)
    with hw.cameras_and_motion(got, motion=False) as (cameras, _):
        device = RealDevice(got.cfg, cameras=cameras, depth_cameras=DEPTH_CAMERAS, clock=hw.clock(), threads=hw.threads)
        seen = {}

        def keep(shot):
            seen["shot"], seen["masks"] = shot, segment(shot)
            return seen["masks"]

        cell = TrackedCell(device, got.cfg, keep, depth_noise=False)
        cell.look()
    if not np.any(seen["shot"]["rgb"]):
        print("위 카메라 사진을 받지 못했습니다. 케이블을 보고 다시 하세요.")
        return STOPPED
    boxes = [cell.ledger.box(n).pose for n in cell.observed]
    folder.mkdir(parents=True, exist_ok=True)
    picture = seen["shot"]["rgb"].copy()
    for mask in seen["masks"]:
        edges, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(picture, edges, -1, (0, 200, 255), 1)
    import perception as perc

    picture = mark_boxes(picture, perc.camera(got.cfg, "top"), boxes)
    path = folder / "boxes.png"
    cv2.imwrite(str(path), cv2.cvtColor(picture, cv2.COLOR_RGB2BGR))
    np.save(folder / "depth_m.npy", seen["shot"]["depth"])
    print(f"\n모델이 찾은 모양 {len(seen['masks'])}개, 크기와 자리를 잰 상자 {len(boxes)}개")
    for i, b in enumerate(boxes, 1):
        size = " x ".join(f"{v:.0f}" for v in b.dims)
        print(f"  {i}. 가로 {b.center[0]:+.0f}mm, 앞뒤 {b.center[1]:+.0f}mm, 윗면 높이 {b.top - device.z0:.0f}mm, 크기 {size}mm")
    print(f"그림: {path}\n하늘색 선은 모델이 찾은 모양, 노란 네모는 잰 상자의 윗면입니다. 두 선이 상자와 겹치면 정상입니다.")
    return DONE


# ---- run ----
def command_run(args, hw: Hardware, keyboard: Keyboard) -> int:
    if not keyboard.is_terminal:
        print("키보드 입력을 받을 수 없는 곳에서 실행했습니다. 이 프로그램은 사람에게 확인을 받고 상자를 치워 달라고 묻습니다.\n"
              "터미널을 열어 직접 실행하세요. 다른 프로그램에 이어 붙이거나 뒤에서 돌리지 마세요.")
        return NOT_READY
    report, got = run_check.check_files(args.config)
    done = show(report)
    if not report.ready:
        print("\n위의 '할 일'을 먼저 하세요. 팔과 벨트는 움직이지 않았습니다.")
        return NOT_READY

    import flow_line

    flow = flow_line.flow
    folder = Path(args.out) if args.out else OUT / "real_run" / time.strftime("%Y%m%d-%H%M%S")
    flow._logger = None
    flow_line.configure_cli(["--config", got.run.workcell, "--out", str(folder), "--no-movie", "--human-remove"])
    with open(flow.OUT / "console.log", "a", encoding="utf-8") as file:
        with contextlib.redirect_stdout(Tee(sys.stdout, file)), contextlib.redirect_stderr(Tee(sys.stderr, file)):
            try:
                return Session(args, hw, keyboard, report, got, done).go()
            finally:
                flow.open_log().file.close()
                flow._logger = None


class Session:
    """run 한 번. 어떻게 끝나든 벨트가 서고, 팔이 자리를 지키고, 결과가 남는다."""

    def __init__(self, args, hw, keyboard, report, got, shown_items) -> None:
        import flow_line

        self.flow_line, self.flow = flow_line, flow_line.flow
        self.args, self.hw, self.keyboard = args, hw, keyboard
        self.report, self.got, self._shown = report, got, shown_items
        self.pace = got.run.slow if args.slow else 1.0
        self.device: RealDevice | None = None
        self.line = self.cell = self.person = None
        self.saved = False  # 흐름이 summary.json을 이미 남겼는가

    def go(self) -> int:
        stop: DeviceStopped | None = None
        with Signals() as signals, contextlib.ExitStack() as stack:
            try:
                try:
                    if not self._prepare(stack, signals):
                        self._try(lambda: stack.pop_all().close(), "연결 닫기")
                        return NOT_READY
                    self._work()
                except self.flow.CameraDown as exc:
                    self.saved = (self.flow.OUT / "summary.json").is_file()  # 흐름이 이미 남겼다
                    stop = DeviceStopped("camera", str(exc))
                except Exception as exc:  # noqa: BLE001 - 어떤 오류도 벨트를 세우고 팔을 지킨 뒤에 다룬다
                    stop = DeviceStopped("error", f"프로그램 오류로 멈췄습니다. {exc}" if str(exc) else f"프로그램 오류({type(exc).__name__})로 멈췄습니다.")
                    self._keep_trace()
            except DeviceStopped as exc:  # 위에서 오류를 다루는 사이에 온 신호도 여기서 받는다
                stop = stop or exc
            except BaseException as exc:  # noqa: BLE001 - SystemExit처럼 드문 것까지
                stop = DeviceStopped("error", f"프로그램이 끝나려 해서 멈췄습니다. ({type(exc).__name__})")
            # 여기부터는 신호가 또 와도 끝까지 한다.
            signals.stopping = True
            problems = []
            if stop is not None and self.device is not None:
                problems = self._try(lambda: self.device.stop(stop.kind, stop.message), "멈춤 확인") or []
            self._try(lambda: self._save(stop, problems), "결과 저장")
            self._goodbye(stop, problems)
            if self.device is not None:
                self._try(self.device.close, "연결 닫기")
            self._try(lambda: stack.pop_all().close(), "연결 닫기")
        if stop is None:
            return DONE
        return signals.exit_code or STOPPED

    def _keep_trace(self) -> None:
        with contextlib.suppress(OSError):
            (self.flow.OUT / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    def _try(self, fn, what: str):
        """멈추고 정리하는 일은 하나가 실패해도 다음 것을 한다."""
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001
            print(f"[알림] {what} 중 문제가 생겼습니다. {exc}")
            return None

    def _prepare(self, stack, signals) -> bool:
        """장치를 열어 점검하고, 움직이기 전에 실패할 수 있는 것을 모두 해 본다."""
        got, report = self.got, self.report
        print("\n모델을 불러옵니다. 1분쯤 걸릴 수 있습니다.")
        segment = self.hw.segmenter(got)
        print("장치에 연결합니다. 아직 움직이지 않습니다.")
        poses = {}
        try:
            cameras, motion = stack.enter_context(self.hw.cameras_and_motion(got))
            run_check.check_motion(report, motion, got.cfg["belt"]["speed"], got.run.connection)
            run_check.check_cameras(report, cameras, got.cfg, list(got.cfg["cameras"]), got.run.connection)
        except Exception as exc:  # noqa: BLE001
            connect_failed(report, "카메라나 벨트", exc, run_check.CONNECT_TODO[got.run.connection])
        clock = self.hw.clock()
        try:
            pair = stack.enter_context(self.hw.arms(got, clock))
            poses = run_check.check_arms(report, pair)
        except Exception as exc:  # noqa: BLE001
            connect_failed(report, "팔", exc, ARMS_TODO)
        show(report, self._shown)
        if not report.ready:
            print("\n위의 '할 일'을 먼저 하세요. 팔과 벨트는 움직이지 않았습니다.")
            return False
        self.device = signals.device = RealDevice(got.cfg, cameras=cameras, pair=pair, motion=motion, belt=got.belt,
                                                  depth_cameras=DEPTH_CAMERAS, clock=clock, threads=self.hw.threads)
        from tracked_cell import TrackedCell

        self.person = Person(self.device, got.cfg, self.keyboard, lambda: self.flow.OUT,
                             boxes=lambda: self.cell.pile() if self.cell is not None else [])
        self.cell = TrackedCell(self.device, got.cfg, segment, depth_noise=False, person=self.person)
        self.line = self.flow_line.LineFlow(got.cfg, cell=self.cell)
        speed = f"평소의 {self.pace:.0%} 속도로" if self.pace < 1 else "평소 속도로"
        print("\n" + "=" * 60 + "\n  이제 두 팔과 벨트, 턴테이블이 움직입니다.\n"
              f"  먼저 두 팔이 한 대씩 천천히 접히고, 그다음 {speed} 일합니다.\n\n"
              "  시작하기 전에 확인하세요.\n"
              "   1. 팔과 벨트가 닿는 곳에 사람과 공구가 없다.\n"
              "   2. 두 집게가 비어 있다. 시작할 때 쥐던 힘이 풀려 들고 있던 상자는 떨어진다.\n"
              f"   3. 턴테이블과 검사 카메라 위{'와 정상 자리(테이프 안)' if got.cfg.get('normal_spot') else ''}가 비어 있다. 빈 모습을 먼저 찍는다.\n"
              "   4. 처리할 상자는 벨트 위에 있다.\n"
              "   5. 팔과 벨트의 전원을 바로 끌 수 있는 곳에 서 있다.\n\n"
              "  멈추고 싶으면 언제든 Ctrl-C를 누르세요. 벨트가 서고 팔은 그 자리에 멈춥니다.\n" + "=" * 60)
        self.person.ask("다 확인했으면 '확인'이라고 쓰고 Enter를 누르세요. 그만두려면 q를 넣고 Enter를 누르세요.",
                        lambda answer: answer == "확인")
        self._poses = poses
        return True

    def _work(self) -> None:
        device = self.device
        print("두 팔에 힘을 주고 천천히 접습니다.")
        device.start(self._poses)
        device.park_slowly()
        print("턴테이블의 처음 자리를 찾습니다.")
        device.home()
        device.set_pace(self.pace)
        self.cell.look()
        if device.camera_failing("top"):
            self.cell.look()
            if device.camera_failing("top"):
                raise DeviceStopped("camera", "위 카메라(top)가 사진을 주지 않습니다. 케이블을 확인하세요.")
        count = len(self.cell.pile())
        if not count:
            print("벨트 위에서 상자를 찾지 못했습니다. 상자를 올리고 다시 하거나, see 명령으로 카메라가 상자를 찾는지 보세요.")
        else:
            print(f"벨트 위에서 상자 {count}개를 찾았습니다. 일을 시작합니다.")
            self.line.run()
            self.saved = True
            if dead := [n for n in self.got.cfg["cameras"] if device.camera_failing(n)]:
                # 셀이 스스로 찍는 확인 사진은 흐름의 CameraDown에 세지 않아, 꺼진 채 끝까지 올 수 있다.
                raise DeviceStopped("camera", f"{', '.join(dead)} 카메라가 꺼진 채 끝났습니다. 결과를 믿지 말고 케이블을 확인하세요.")
        for arm in device.arms.values():
            arm.park()
        device.finish()

    def _save(self, stop: DeviceStopped | None, problems: list[str]) -> None:
        path = self.flow.OUT / "summary.json"
        if not self.saved and self.device is not None and self.device.powered:
            reason = dict(reason=stop.kind if stop else "empty", message=stop.message if stop else "상자를 찾지 못함")
            self._try(lambda: self.line.finish_run(stopped=reason), "흐름 결과 정리")
        data = {}
        with contextlib.suppress(OSError, ValueError):
            data = json.loads(path.read_text(encoding="utf-8"))
        if stop is not None:
            data["stopped"] = dict(data.get("stopped") or {}, reason=stop.kind, message=stop.message, unconfirmed=problems)
        clock = self.device.clock if self.device is not None else None
        data["real_run"] = dict(
            finished=stop is None, arm_pace=self.pace, device=self.device.report if self.device is not None else None,
            control_ticks=clock.ticks if clock else 0, late_ticks=clock.late_ticks if clock else 0,
            slowest_tick_ms=round(clock.max_delay_s * 1000, 1) if clock else 0,
            person_calls=self.person.calls if self.person is not None else [],
            settings={k: run_check.fingerprint(p) for k, p in dict(run=self.got.run.path, workcell=resolve(self.got.run.workcell),
                                                                   **self.got.run.files).items()})
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1, default=self.flow._jsonable), encoding="utf-8")

    def _goodbye(self, stop: DeviceStopped | None, problems: list[str]) -> None:
        print()
        if stop is None:
            print("끝났습니다. 벨트는 섰고 두 팔은 접혀 있습니다.")
        else:
            print(f"멈췄습니다. 까닭: {stop.message}")
            if self.device is None or not self.device.powered:
                print("팔에 힘을 주기 전이라 팔은 움직이지 않았습니다.")
            if self.device is not None and not problems:
                print("벨트와 턴테이블이 선 것을 확인했습니다.")
        for problem in problems:
            print(f"[꼭 확인] {problem}")
        left = [o for o in self.line.outcomes if o["result"] in UNFINISHED] if self.line is not None else []
        if left:
            print(f"[꼭 확인] 끝까지 처리하지 못한 상자가 {len(left)}개 있습니다. 벨트나 팔 둘레에 남아 있으면 손으로 꺼내세요.")
            for o in left:
                print(f"  - {o['box']}: {o['result']}" + (f" ({o['note']})" if o.get("note") else ""))
        if self.device is not None and self.device.powered:
            print(RELEASE.format(arms=run_check.shown(self.got.run.files["arms"])))
        print(f"결과: {self.flow.OUT}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m real.run_line", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="실행 설정 (기본 real/run.yaml)")
    sub = parser.add_subparsers(dest="command", required=True, metavar="명령")
    check = sub.add_parser("check", parents=[common], help="준비가 됐는지 본다. 아무것도 움직이지 않는다")
    check.add_argument("--offline", action="store_true", help="설정 파일만 보고 장치에는 연결하지 않는다")
    see = sub.add_parser("see", parents=[common], help="위 카메라로 상자만 찾아 그림으로 남긴다. 움직이지 않는다")
    see.add_argument("--out", default="", help="결과 폴더 (비우면 out/real_see 아래 새 폴더)")
    run = sub.add_parser("run", parents=[common], help="두 팔과 벨트를 움직여 상자를 처리한다")
    run.add_argument("--slow", action="store_true", help="팔을 천천히 움직인다. 처음에는 꼭 붙인다")
    run.add_argument("--out", default="", help="결과 폴더 (비우면 out/real_run 아래 새 폴더)")
    return parser


def main(argv: list[str] | None = None, *, hardware: Hardware | None = None, keyboard: Keyboard | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.config = Path(args.config) if args.config else resolve("real/run.yaml")
    hw = hardware or Hardware()
    if args.command == "run":
        return command_run(args, hw, keyboard or Keyboard())
    try:
        return command_check(args, hw) if args.command == "check" else command_see(args, hw)
    except KeyboardInterrupt:
        print("\n그만두었습니다. 움직인 것은 없습니다.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

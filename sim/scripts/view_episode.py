"""MuJoCo 창을 띄워 더미 하나를 처리하는 모습을 눈으로 본다.

사용법: 레포 루트에서
  python sim/scripts/view_episode.py                                   # 고정 트레이, 1수준 붙음, 30mm 푸셔, 밀고 집기
  python sim/scripts/view_episode.py --level l2_stack --seed 3
  python sim/scripts/view_episode.py --pusher 0 --mode direct          # 닫은 그리퍼 그대로, 밀지 않고 바로 집기
  python sim/scripts/view_episode.py --config default --level medium   # 기존 벨트 위 두 팔 구조
  python sim/scripts/view_episode.py --speed 0.5                       # 절반 속도로
  python sim/scripts/view_episode.py --config conveyor                 # 움직이는 벨트 라인. 창을 닫을 때까지 박스가 계속 들어온다
  python sim/scripts/view_episode.py --config conveyor --belt-speed 0.05 --interval 6
  python sim/scripts/view_episode.py --config conveyor --count 12      # 12개만 들어오고 끝난다
  python sim/scripts/view_episode.py --config conveyor --belt-length 1.2    # 벨트를 상류 쪽으로 더 길게
  python sim/scripts/view_episode.py --config conveyor --no-push --no-slow  # 밀지 않고, 벨트도 늦추지 않고(비교용)
  python sim/scripts/view_episode.py --config conveyor --no-scan            # 바코드 읽기를 따지지 않고(전의 동작)
  python sim/scripts/view_episode.py --config conveyor --flip               # 안 보이는 바코드를 뒤집기 받침에서 굴려 읽기
  python sim/scripts/view_episode.py --config conveyor --perception-error 4 # 인지 오차를 잰 값의 4배로 씌워서
  python sim/scripts/view_episode.py --config conveyor_dual            # 두 팔 라인: Arm 1(노랑)이 떼어 놓고 Arm 2(주황)가 읽는다. 정상품은 벨트 끝으로

창에서 마우스 왼쪽 끌기는 돌리기, 오른쪽 끌기는 옮기기, 휠은 확대다. 스페이스는 일시 정지가 아니다(계산은 이 스크립트가 한다).
창을 닫으면 그 자리에서 멈춘다. 화면에 보이는 것은 시뮬레이션이며 실제 장비의 동작이 아니다.
"""

from __future__ import annotations

import argparse
import math
import sys
import time

import _bootstrap  # noqa: F401

import mujoco.viewer

from omniscan_sim.config import load_config, set_by_path
from omniscan_sim.conveyor_task import LineParams, run_line, summarize
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scan_display import ScanDisplay
from omniscan_sim.scene import DECOR_GROUP, LAYOUT_CONVEYOR, LAYOUT_TRAY, layout_of
from omniscan_sim.sim_conveyor import generate_stream, is_dual, make_dual_line, make_line, run_dual
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell
from omniscan_sim.task import MODE_DIRECT, MODE_PUSH, MODE_STRICT, TaskParams, process_pile

FRAME = 1.0 / 60.0  # 화면을 고치는 간격(초)
ENDLESS_POOL = 16  # 박스가 끝없이 들어올 때 돌려 쓰는 박스 몸체 수


class ViewerClosed(Exception):
    """창을 닫았다."""


def follow(world: SimWorld, viewer, speed: float, display=None):
    """물리 한 걸음마다 불리는 함수를 만든다. 화면을 고치고, 시뮬레이션 시간이 실제 시간보다 앞서면 기다린다.

    `display`(ScanDisplay)를 주면 화면을 고칠 때마다 읽힘 표시를 그린다.
    """
    every = max(1, round(FRAME / world.model.opt.timestep))
    state = {"count": 0, "wall": time.perf_counter(), "sim": float(world.data.time)}

    def hook(_world) -> None:
        state["count"] += 1
        if state["count"] % every:
            return
        if not viewer.is_running():
            raise ViewerClosed
        if display is not None:
            with viewer.lock():
                display.update(viewer)
        viewer.sync()
        ahead = (float(world.data.time) - state["sim"]) / speed - (time.perf_counter() - state["wall"])
        if ahead > 0:
            time.sleep(ahead)
        elif ahead < -0.5:  # 계산이 밀렸으면(인지 등) 따라잡으려 하지 않고 여기서부터 다시 맞춘다
            state["wall"], state["sim"] = time.perf_counter(), float(world.data.time)

    return hook


def describe(event: dict) -> str | None:
    kind = event["kind"]
    if kind == "push_round":
        pushes = ", ".join(f"박스 {d['target']}({d['status']})" for d in event["detail"])
        return f"밀기 {event['pushes']}회: {pushes} → 집을 수 있는 박스 {event.get('pickable_after', '?')}개 ({event['stop']})"
    if kind == "pick":
        forced = " (못 집는다고 본 박스를 억지로)" if event.get("forced") else ""
        return f"집기 박스 {event['box']}{forced}: {event['status']} {event.get('detail') or ''}".rstrip()
    if kind == "finish":
        return f"박스 {event['box']} 끝: {event['outcome']} {event.get('reason') or ''}".rstrip()
    return None


def hold_open(viewer, seconds: float) -> None:
    print("창을 닫으면 끝난다.")
    end = time.perf_counter() + seconds
    while viewer.is_running() and time.perf_counter() < end:
        viewer.sync()
        time.sleep(FRAME)


def view_conveyor(args, parser) -> int:
    """움직이는 벨트 라인을 창으로 본다."""
    overrides: dict = {}
    if args.belt_speed is not None:
        set_by_path(overrides, "conveyor.speed", float(args.belt_speed))
    if args.interval is not None:
        if args.interval <= 0:
            parser.error("--interval은 0보다 커야 한다")
        set_by_path(overrides, "conveyor.mean_interval", float(args.interval))
    endless = not args.count  # 수를 정하지 않으면 창을 닫을 때까지 계속 들어온다
    if endless:
        set_by_path(overrides, "conveyor.count", ENDLESS_POOL)
        set_by_path(overrides, "conveyor.task.time_limit", math.inf)
    else:
        set_by_path(overrides, "conveyor.count", int(args.count))
    if args.belt_length is not None:
        end = float(load_config(args.config).surface.x_range[1])
        if args.belt_length < end + 0.35:
            parser.error(f"--belt-length는 {end + 0.35:.2f} 이상이어야 한다(팔 앞의 집는 구간과 터널이 들어가야 한다)")
        set_by_path(overrides, "surface.x_range", [end - float(args.belt_length), end])
        set_by_path(overrides, "work_zone.x_range", [end - float(args.belt_length), end])  # 밀어도 되는 범위는 벨트 전체다
    if args.no_push:
        set_by_path(overrides, "conveyor.task.push", False)
    if args.no_slow:
        set_by_path(overrides, "conveyor.task.slow_ratio", None)
    if args.no_scan:
        set_by_path(overrides, "conveyor.scan.enabled", False)
    if args.flip:
        set_by_path(overrides, "conveyor.scan.hidden", "flip")
    if args.perception_error is not None:
        if args.perception_error < 0:
            parser.error("--perception-error는 0 이상이어야 한다")
        set_by_path(overrides, "conveyor.perception_error.scale", float(args.perception_error))
    cfg = load_config(args.config, overrides)
    line = cfg.conveyor
    sx = cfg.surface.x_range
    specs, feed = generate_stream(cfg, args.seed)
    amount = "창을 닫을 때까지 계속" if endless else f"{len(feed)}개"
    print(f"설정 {args.config}, 시드 {args.seed}, 벨트 길이 {(sx[1] - sx[0]) * 1000:.0f}mm, 속도 {float(line.speed) * 1000:.0f}mm/s, 박스 {amount}, 들어오는 간격 평균 {float(line.mean_interval):g}초(무작위, {100 * float(line.burst_ratio):.0f}%는 붙어서, 일부는 앞 박스 위에 겹쳐서)")
    params = LineParams.from_config(cfg)
    slow_note = "늦추지 않는다" if params.slow_ratio is None else f"혼잡하면 {100 * params.slow_ratio:.0f}%로 늦춘다"
    print(f"집을 수 없는 박스: {'밀어서 떼어 놓는다' if params.push else '밀지 않는다'}. 벨트: {slow_note}.")
    error_scale = float((line.get("perception_error") or {}).get("scale") or 0.0)
    if error_scale > 0:
        print(f"인지 오차: Isaac Sim 쪽 렌더 영상에서 잰 값의 {error_scale:g}배를 씌운다(박스를 못 찾음, 잘못 찾음, 위치·방향·크기·층을 잘못 앎).")
    if bool((line.get("scan") or {}).get("enabled")):
        if str(line.scan.get("hidden") or "show") == "flip":
            hidden = "안 보이면 팔이 집어 벨트 건너편 뒤집기 받침(청록색 경사판)에 놓고, 읽힐 때까지 한 번씩 굴린다"
        else:
            hidden = "안 보이면 팔이 집어 벨트 건너편 판독 자리에 들어 보인다"
        print(f"바코드: 위로 보이면 벨트 위에서 읽는다(판이 목적지 색으로 바뀐다). {hidden}. 끝내 못 읽으면 예외 받침(붉은색)에 놓는다.")
        print("읽는 순간: 읽은 카메라의 상태등이 초록으로 켜지고, 카메라에서 바코드까지 초록 빛줄기가 그려지며, 그 카메라가 본 영상(바코드 둘레를 초록으로 칠함)이 창 오른쪽 아래에 뜬다. 파손을 찾으면 빨강이다.")
    else:
        print("바코드: 읽기를 따지지 않는다(목적지를 처음부터 안다).")
    if bool((line.get("defect") or {}).get("enabled")):
        print("불량품: 겉면에 파손 자국(검붉은 조각)이 카메라에 보이면 불량 받침(자주색, 팔 옆)에 놓는다. 바코드가 훼손된(검은 판) 박스는 읽히지 않아 예외 받침으로 간다.")
    dual = is_dual(cfg)
    if dual:
        print("두 팔 라인: Arm 1(노랑, 상류)이 겹쳐 얹힌 박스를 내리고 나란히 붙은 박스를 떼어 한 줄로 만든다. "
              "Arm 2(주황, 하류)는 위에서 읽히지 않은 박스를 판독 자리에 들어 보여 읽고 벨트에 다시 놓는다. 읽힌 정상품은 벨트 끝(초록 출고)으로 나간다.")
    print("시뮬레이션 화면이다. 실제 장비의 동작이 아니다. 벨트 속도와 간격은 가정한 값이다. 창을 닫으면 멈춘다.", flush=True)
    names = {"placed": "놓음", "no_window": "집을 시간이 없음", "late": "늦음", "grasp_failed": "집기 실패", "double_pick": "두 개가 함께 들림", "dropped": "옮기다 놓침"}
    push_names = {"pushed": "밀었음", "stalled": "밀다가 막힘", "blocked": "내려가다 걸림", "no_window": "밀 시간이 없음", "late": "늦음"}
    reasons = {"blocked": "옆 박스에 막힘", "tilted": "기울어짐"}
    tally = {"placed": 0, "misplaced": 0, "failed": 0, "pushes": 0, "unread": 0}
    line_state: dict = {}

    def running_total(now: float) -> str:
        conveyor = line_state["conveyor"]
        attempted = line_state["attempted"]
        missed = sum(1 for box in conveyor.fell_at if box not in attempted and box not in conveyor.exited)
        rate = 3600.0 * tally["placed"] / now if now > 0 else 0.0
        if dual:
            shipped = sum(1 for box in conveyor.exited if box in conveyor.read_at)
            unread_out = len(conveyor.exited) - shipped
            return f"들어옴 {len(conveyor.fed_at)}, 읽혀서 출고 {shipped}, 읽히지 않고 나감 {unread_out}, Arm 2가 놓음(벨트에 다시, 불량 받침) {tally['placed']}, 못 읽어 예외 받침 {tally['unread']}, 놓침 {missed}"
        return f"들어옴 {len(conveyor.fed_at)}, 바르게 놓음 {tally['placed']}, 자리 벗어남 {tally['misplaced']}, 못 읽어 예외 받침 {tally['unread']}, 집기 실패 {tally['failed']}, 놓침 {missed}, 밀기 {tally['pushes']}회, 시간당 {rate:.0f}개"

    def show(event: dict) -> None:
        if event["kind"] in ("unstack", "separate"):
            what = "얹힌 박스를 내려" if event["kind"] == "unstack" else "나란히 붙은 박스를 떼어"
            print(f"  {event['t']:6.1f}초  Arm 1: 박스 {event['box']}을(를) {what} 벨트 ({event['to'][0]:.2f}, {event['to'][1]:.2f})에 놓았다: {event['status']} ({event['duration']:.1f}초)", flush=True)
            return
        if event["kind"] == "pick":
            line_state["attempted"].add(event["box"])
            status = names.get(event["status"], event["status"])
            if event["status"] != "placed":
                tally["failed"] += 1
            detail = event.get("detail") or ""
            destination = event["destination"]
            where = "예외 받침" if not destination else "불량 받침(파손이 보임)" if destination == "defect" else "벨트에 다시 놓아 출고" if pallets.ships(destination) else f"팔레트 {destination} {event['slot'] + 1}번 자리"
            tail = "" if event["status"] == "placed" else f" {detail}"
            if event.get("shown"):  # 집어서 판독 자리에 들어 보였다
                how = "다시 잡아 보여 읽음" if "regrasp" in detail else "들어 보여 읽음" if detail.startswith("read") else "들어 보였지만 못 읽음" if detail == "unread" else "들어 보이려 함"
                print(f"  {event['t']:6.1f}초  박스 {event['box']} ({how}) → {where}: {status} ({event['duration']:.1f}초){tail}", flush=True)
            elif event.get("how") == "flip":  # 뒤집기 받침에서 굴렸다
                if detail == "flip:hand":
                    how = "받침으로 가져가며 읽음"
                elif detail.endswith(":tilt"):
                    how = "받침에서 기울이며 읽음"
                elif detail == "flip:0":
                    how = "받침에 놓자마자 읽음"
                else:
                    how = f"받침에서 {detail.split(':')[1]}번 굴려 읽음" if detail.startswith("flip:") else "굴려도 못 읽음" if detail in ("unread", "unreadable") else "받침으로 옮기려 함"
                print(f"  {event['t']:6.1f}초  박스 {event['box']} ({how}) → {where}: {status} ({event['duration']:.1f}초){tail}", flush=True)
            else:
                why = {"unreadable": " (바코드가 보이는데 읽히지 않음)", "cannot_flip": " (받침에서 굴릴 수 없는 박스)"}.get(detail, "")
                print(f"  {event['t']:6.1f}초  박스 {event['box']} → {where}{why}: {status} ({event['duration']:.1f}초){'' if why else tail}".rstrip(), flush=True)
        elif event["kind"] == "to_plate":
            print(f"  {event['t']:6.1f}초  박스 {event['box']}: 바코드가 위에서 안 보여 뒤집기 받침에 놓았다 ({event['duration']:.1f}초)", flush=True)
        elif event["kind"] == "roll":
            how = "돌려서 굴림" if event["switch"] else "굴림"
            print(f"  {event['t']:6.1f}초  박스 {event['box']}: 받침에서 {how} {'' if event['status'] == 'rolled' else '실패 ' + event['detail']}({event['duration']:.1f}초)", flush=True)
        elif event["kind"] == "plate_blocked":
            print(f"  {event['t']:6.1f}초  박스 {event['box']}을(를) 뒤집기 받침에서 치우지 못했다. 받침을 더 쓰지 않는다", flush=True)
        elif event["kind"] == "push":
            tally["pushes"] += 1
            why = reasons.get(event["reason"], event["reason"])
            print(f"  {event['t']:6.1f}초  {'Arm 1: ' if event.get('arm') == 'arm1' else ''}박스 {event['stuck']}을(를) 집을 수 없어({why}) 박스 {event['box']}을(를) 밀었다: {push_names.get(event['status'], event['status'])} ({event['duration']:.1f}초)", flush=True)
        elif event["kind"] == "belt":
            why = {"show": "바코드가 한 번에 읽히지 않아 동작이 길어진다", "flip": "받침에서 굴리는 동안"}.get(event.get("why"), "팔 앞이 혼잡하다")
            print(f"  {event['t']:6.1f}초  벨트를 {f'늦춘다({why})' if event['slow'] else '원래 속도로 되돌린다'}", flush=True)
        elif event["kind"] == "judge":
            tally["unread" if event.get("unread") else "placed" if event["success"] else "misplaced"] += 1
            if not event["success"] and not event.get("unread"):
                print(f"  {event['t']:6.1f}초  박스 {event['box']}: 자리에서 벗어남 ({event['detail']})", flush=True)
            if endless and (tally["placed"] + tally["misplaced"]) % 5 == 0:
                print(f"  --- {event['t']:.0f}초까지: {running_total(event['t'])}", flush=True)

    with SimWorld(cfg, specs) as world:
        with mujoco.viewer.launch_passive(world.model, world.data, show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.lookat[:] = ((sx[0] + sx[1]) / 2.0, -0.04, 0.03)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.55 + 0.9 * (sx[1] - sx[0]), -115.0, -32.0
            viewer.opt.geomgroup[DECOR_GROUP] = 1  # 카메라 몸체와 받침대(창에만 보인다)
            if dual:
                cell1, cell, conveyor, pallets = make_dual_line(world, feed, args.seed if endless else None, seed=args.seed)
            else:
                cell, conveyor, pallets = make_line(world, feed, args.seed if endless else None, seed=args.seed)
            line_state.update(conveyor=conveyor, attempted=set())
            display = ScanDisplay(world, conveyor) if conveyor.scan or bool((line.get("defect") or {}).get("enabled")) else None
            world.step_hooks.append(follow(world, viewer, max(0.05, args.speed), display))
            try:
                if dual:
                    result, _ = run_dual(world, cell1, cell, show, make_policy("rule", cfg, args.seed))
                else:
                    result = run_line(cell, params, show, policy=make_policy("rule", cfg, args.seed))
            except ViewerClosed:
                print(f"창을 닫아 멈췄다. {conveyor.now():.0f}초까지: {running_total(conveyor.now())}, 팔레트 교체 {pallets.exchanges}회")
                return 0
            s = summarize(result, conveyor.fed_at, conveyor.fell_at)
            print(
                f"들어온 박스 {s['fed']}개 가운데 {s['placed']}개를 목적지 팔레트에 바르게 놓았다. "
                f"자리에서 벗어남 {s['misplaced']}, 놓침(집지 못하고 벨트 끝으로 나감) {s['missed']}, 집으려다 잃음 {s['lost']}."
            )
            cycle = "-" if s["cycle_time"] is None else f"{s['cycle_time']:.1f}초"
            print(f"시뮬레이션 시간 {s['duration']:.1f}초, 시간당 {s['throughput_per_hour']}개(들어온 양은 시간당 {s['fed_per_hour']}개), 한 개에 평균 {cycle}, 팔레트 교체 {pallets.exchanges}회, 끝난 이유 {s['stop_reason']}")
            print(f"밀기 {s['pushes']}회, 벨트를 늦춰 돌린 시간 {100 * s['slow_ratio_of_time']:.0f}%")
            hold_open(viewer, args.hold)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="tray", help="tray(고정 트레이 + 한 팔), default(벨트 위 두 팔), conveyor(움직이는 벨트 라인)")
    parser.add_argument("--level", default=None, help="더미 난이도. tray: l1_stuck, l1_covered, l2_stack / default: low, medium, high")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mode", default=MODE_PUSH, choices=(MODE_STRICT, MODE_DIRECT, MODE_PUSH))
    parser.add_argument("--pusher", type=float, default=0.030, help="납작 푸셔의 폭(m). 0은 닫은 그리퍼 그대로. tray 설정에서만 쓴다")
    parser.add_argument("--speed", type=float, default=1.0, help="재생 속도. 1이 실제 시간")
    parser.add_argument("--hold", type=float, default=600.0, help="끝난 뒤 창을 열어 두는 시간(초). 창을 닫으면 바로 끝난다")
    parser.add_argument("--belt-speed", type=float, default=None, help="벨트 속도(m/s). conveyor 설정에서만 쓴다")
    parser.add_argument("--interval", type=float, default=None, help="박스가 들어오는 간격의 평균(초). conveyor 설정에서만 쓴다")
    parser.add_argument("--count", type=int, default=None, help="들어오는 박스 수. 주지 않거나 0이면 창을 닫을 때까지 계속 들어온다. conveyor 설정에서만 쓴다")
    parser.add_argument("--belt-length", type=float, default=None, help="벨트 길이(m). 하류 끝은 그대로 두고 상류 쪽으로 늘인다. conveyor 설정에서만 쓴다")
    parser.add_argument("--no-push", action="store_true", help="집을 수 없는 박스를 밀지 않는다. conveyor 설정에서만 쓴다")
    parser.add_argument("--no-slow", action="store_true", help="혼잡해도 벨트를 늦추지 않는다. conveyor 설정에서만 쓴다")
    parser.add_argument("--no-scan", action="store_true", help="바코드 읽기를 따지지 않는다(모두 위를 향해 들어오고 목적지를 처음부터 안다). conveyor 설정에서만 쓴다")
    parser.add_argument("--flip", action="store_true", help="바코드가 안 보이는 박스를 들어 보이는 대신 뒤집기 받침에서 굴려 읽는다. conveyor 설정에서만 쓴다")
    parser.add_argument("--perception-error", type=float, default=None, help="인지 오차의 배수. 1이 Isaac Sim 쪽에서 잰 값, 0은 오차 없음. conveyor 설정에서만 쓴다")
    args = parser.parse_args()

    overrides: dict = {}
    cfg = load_config(args.config)
    if layout_of(cfg) == LAYOUT_CONVEYOR:
        return view_conveyor(args, parser)
    tray = layout_of(cfg) == LAYOUT_TRAY
    if tray:
        set_by_path(overrides, "pusher.plate_width", float(args.pusher))
        cfg = load_config(args.config, overrides)
    level = args.level or ("l1_stuck" if tray else "medium")
    if level not in cfg.density:
        parser.error(f"--level은 {', '.join(cfg.density.keys())} 가운데 하나여야 한다")

    print(f"설정 {args.config}, 더미 {level}, 시드 {args.seed}, 방식 {args.mode}" + (f", 푸셔 폭 {args.pusher * 1000:.0f}mm" if tray else ""))
    print("시뮬레이션 화면이다. 실제 장비의 동작이 아니다. 창을 닫으면 멈춘다.")
    with SimWorld.from_density(cfg, level, args.seed) as world:
        with mujoco.viewer.launch_passive(world.model, world.data, show_left_ui=False, show_right_ui=False) as viewer:
            viewer.cam.lookat[:] = (0.05, 0.0, 0.03)
            viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.95, 125.0, -35.0
            world.step_hooks.append(follow(world, viewer, max(0.05, args.speed)))
            try:
                world.settle()
                workcell = make_workcell(world)
                policy = make_policy("rule", cfg, args.seed) if args.mode == MODE_PUSH else None
                result = process_pile(workcell, policy, TaskParams.from_config(cfg), args.mode)
            except ViewerClosed:
                print("창을 닫아 멈췄다.")
                return 0
            for event in result.events:
                line = describe(event)
                if line:
                    print(f"  {event['t']:6.1f}초  {line}")
            placed = sum(item.outcome == "scanned" for item in result.items)
            print(f"박스 {len(result.items)}개 가운데 {placed}개를 놓을 자리에 올렸다. 밀기 {result.pushes}회, 시뮬레이션 시간 {result.duration:.1f}초, 끝난 이유 {result.stop_reason}")
            hold_open(viewer, args.hold)
    return 0


if __name__ == "__main__":
    sys.exit(main())

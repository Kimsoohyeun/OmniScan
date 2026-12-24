"""벨트 라인이 도는 모습을 GIF로 녹화한다(창 없이). 포트폴리오와 발표 자료용이다.

사용법: 레포 루트에서
  python sim/scripts/record_conveyor.py                                   # 두 팔 라인, 시드 0, 박스 12개
  python sim/scripts/record_conveyor.py --config conveyor --count 8       # 한 팔 라인
  python sim/scripts/record_conveyor.py --start 30 --seconds 60 --speed 3 # 30초부터 60초 동안, 3배 빠르게
  python sim/scripts/record_conveyor.py --view station                    # 판독 자리 가까이에서

화면에는 창(view_episode.py)과 같은 표시가 들어간다: 카메라 몸체와 상태등, 읽은 카메라에서 바코드까지의 빛줄기,
그 카메라가 본 영상(오른쪽 아래), 무엇을 어디서 읽었는지(왼쪽 위). 결과는 sim/out/record/ 에 쌓인다.
화면은 시뮬레이션이며 실제 장비의 동작이 아니다.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import _bootstrap  # noqa: F401

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from omniscan_sim.config import load_config, set_by_path
from omniscan_sim.conveyor_task import LineParams, run_line
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scan_display import ScanDisplay
from omniscan_sim.scene import DECOR_GROUP
from omniscan_sim.sim_backend import SimWorld, release_gl
from omniscan_sim.sim_conveyor import generate_stream, is_dual, make_dual_line, make_line, run_dual

FONTS = ("C:/Windows/Fonts/malgun.ttf", "/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc")
PLACE_NAMES = {"belt": "벨트 위 상단 카메라", "hand": "판독 자리", "plate": "뒤집기 받침"}
LENS_NAMES = {"top": "상단", "bottom": "아래", "side_y": "옆(벨트 쪽)", "side_x": "옆(벨트 방향)", "over": "위", "far": "먼 쪽", "left": "상류 쪽", "right": "하류 쪽"}
VIEWS = {  # 이름 → (보는 점, 거리, 방위각, 앙각)
    "line": None,  # 벨트 전체(벨트 길이로 정한다)
    "station": ((-0.02, 0.02, 0.05), 0.55, -120.0, -24.0),
    "arm1": ((-0.30, -0.02, 0.04), 0.55, -112.0, -30.0),
}


class Done(Exception):
    """녹화할 시간을 다 찍었다."""


def font(size: int):
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="conveyor_dual")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--count", type=int, default=12, help="들어오는 박스 수")
    parser.add_argument("--start", type=float, default=0.0, help="녹화를 시작할 시뮬레이션 시각(초)")
    parser.add_argument("--seconds", type=float, default=90.0, help="녹화할 시뮬레이션 시간(초)")
    parser.add_argument("--speed", type=float, default=3.0, help="재생 배속")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--width", type=int, default=880)
    parser.add_argument("--height", type=int, default=495)
    parser.add_argument("--view", choices=tuple(VIEWS), default="line")
    parser.add_argument("--colors", type=int, default=160, help="GIF 색 수. 줄이면 파일이 작아진다")
    parser.add_argument("--out", default=None, help="GIF 경로. 주지 않으면 sim/out/record/<설정>_<시드>_<보기>.gif")
    args = parser.parse_args()

    overrides: dict = {}
    set_by_path(overrides, "conveyor.count", int(args.count))
    cfg = load_config(args.config, overrides)
    specs, feed = generate_stream(cfg, args.seed)
    dual = is_dual(cfg)
    sx = cfg.surface.x_range
    out = Path(args.out) if args.out else out_dir("record") / f"{args.config}_{args.seed}_{args.view}.gif"
    title_font, body_font, small_font = font(22), font(17), font(14)
    frames: list[Image.Image] = []
    notes: list[tuple[float, str]] = []  # (시각, 팔이 한 일)

    with SimWorld(cfg, specs) as world:
        world.model.vis.global_.offwidth = max(int(world.model.vis.global_.offwidth), args.width)
        world.model.vis.global_.offheight = max(int(world.model.vis.global_.offheight), args.height)
        renderer = mujoco.Renderer(world.model, height=args.height, width=args.width)
        release_gl()  # 만든 문맥을 이 스레드에서 놓는다. 두 팔 라인은 팔의 스레드에서 그린다
        camera = mujoco.MjvCamera()
        view = VIEWS[args.view]
        if view is None:
            camera.lookat[:] = ((sx[0] + sx[1]) / 2.0, -0.04, 0.03)
            camera.distance, camera.azimuth, camera.elevation = 0.30 + 0.72 * (sx[1] - sx[0]), -112.0, -30.0
        else:
            camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = view
        option = mujoco.MjvOption()
        option.geomgroup[DECOR_GROUP] = 1
        if dual:
            cell1, cell, conveyor, pallets = make_dual_line(world, feed, seed=args.seed)
        else:
            cell, conveyor, pallets = make_line(world, feed, seed=args.seed)
        display = ScanDisplay(world, conveyor)
        every = max(1, round(args.speed / args.fps / world.model.opt.timestep))
        state = {"count": 0}

        def on_event(event: dict) -> None:
            now = float(world.data.time)
            if event["kind"] == "unstack":
                notes.append((now, f"Arm 1: 겹쳐 얹힌 박스 {event['box']}을(를) 내려 벨트에 떼어 놓음"))
            elif event["kind"] == "separate":
                notes.append((now, f"Arm 1: 나란히 붙은 박스 {event['box']}을(를) 떼어 한 줄로"))
            elif event["kind"] == "push":
                notes.append((now, f"{'Arm 1' if event.get('arm') == 'arm1' else '팔'}: 붙은 박스 {event['stuck']}을(를) 밀어 떼어 놓음"))
            elif event["kind"] == "pick":
                where = "예외 받침(사람 확인)" if not event["destination"] else "불량 받침" if event["destination"] == "defect" else "벨트에 다시 놓아 출고" if pallets.ships(event["destination"]) else f"팔레트 {event['destination']}"
                who = "Arm 2" if dual else "팔"
                notes.append((now, f"{who}: 박스 {event['box']} → {where}"))

        def shoot(_world) -> None:
            state["count"] += 1
            if state["count"] % every:
                return
            now = float(world.data.time)
            display.step()
            if now < args.start:
                return
            if now > args.start + args.seconds:
                raise Done
            renderer.update_scene(world.data, camera=camera, scene_option=option)
            display.draw_beams(renderer.scene)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image, "RGBA")
            flash = display.current()
            if flash is not None and flash.image is not None:
                inset = Image.fromarray(flash.image).resize((int(args.width * 0.34), int(args.width * 0.34 * 0.75)))
                image.paste(inset, (args.width - inset.width - 10, args.height - inset.height - 10))
                where = PLACE_NAMES.get(flash.place, flash.place)
                lens = LENS_NAMES.get(flash.lens, flash.lens)
                label = f"{lens} 카메라 영상"
                draw.rectangle((args.width - inset.width - 10, args.height - inset.height - 34, args.width - 10, args.height - inset.height - 10), fill=(0, 0, 0, 150))
                draw.text((args.width - inset.width - 4, args.height - inset.height - 32), label, font=small_font, fill=(255, 255, 255))
            lines = []
            if flash is not None:
                color = (60, 235, 110) if flash.found == "read" else (240, 70, 70)
                head = "바코드 읽음" if flash.found == "read" else "파손 발견 → 불량 받침"
                where = PLACE_NAMES.get(flash.place, flash.place) if flash.place == "belt" else f"{PLACE_NAMES.get(flash.place, flash.place)}, {LENS_NAMES.get(flash.lens, flash.lens)} 카메라"
                lines.append((f"{head}  ·  박스 {flash.box}  ·  {where}", title_font, color))
            recent = [text for at, text in notes if now - at < 5.0][-2:]
            for text in recent:
                lines.append((text, body_font, (255, 255, 255)))
            counts = display.counts
            shipped = sum(1 for box in conveyor.exited if box in conveyor.read_at) if dual else None
            status = f"{now:5.0f}초  ·  들어옴 {len(conveyor.fed_at)}  ·  벨트 위에서 읽음 {counts['belt']}  ·  들어 보여 읽음 {counts['hand'] + counts['plate']}  ·  파손 발견 {counts['defect']}"
            if shipped is not None:
                status += f"  ·  출고 {shipped}"
            lines.append((status, small_font, (220, 220, 220)))
            y = 10
            box_h = sum(f.size + 8 for _, f, _ in lines) + 8
            draw.rectangle((8, 8, args.width - 8 if flash is None else args.width - 8, 8 + box_h), fill=(0, 0, 0, 120))
            for text, f, color in lines:
                draw.text((16, y + 4), text, font=f, fill=color)
                y += f.size + 8
            frames.append(image.convert("P", palette=Image.ADAPTIVE, colors=args.colors))

        world.step_hooks.append(shoot)
        started = time.perf_counter()
        try:
            if dual:
                run_dual(world, cell1, cell, on_event, make_policy("rule", cfg, args.seed))
            else:
                run_line(cell, LineParams.from_config(cfg), on_event, policy=make_policy("rule", cfg, args.seed))
        except Done:
            pass
        renderer.close()
    if not frames:
        print("찍은 화면이 없다. --start가 끝난 뒤의 시각인지 본다.")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(round(1000 / args.fps)), loop=0, optimize=True)
    size = out.stat().st_size / 1e6
    shown = out.relative_to(REPO_DIR) if out.is_relative_to(REPO_DIR) else out
    print(f"{len(frames)}장, {len(frames) / args.fps:.0f}초({args.speed:g}배속), {size:.1f}MB → {shown} (계산 {time.perf_counter() - started:.0f}초)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

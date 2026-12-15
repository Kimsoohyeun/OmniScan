"""M5: 더미 하나를 끝까지 처리하고 일어난 일을 순서대로 출력한다.

사용법: 레포 루트에서
  python sim/scripts/run_episode.py --density medium --seed 0 --condition push
  python sim/scripts/run_episode.py --density high --seed 3 --condition direct --images
"""

from __future__ import annotations

import argparse
import sys

import _bootstrap  # noqa: F401

import yaml
from PIL import Image

from omniscan_sim.config import load_config, set_by_path
from omniscan_sim.metrics import CONDITION_DIRECT, CONDITION_LABELS, CONDITION_NONE, CONDITION_PUSH, CONDITIONS
from omniscan_sim.paths import REPO_DIR, out_dir
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import DENSITY_LEVELS
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_workcell import make_workcell
from omniscan_sim.task import MODE_DIRECT, MODE_PUSH, PileResult, TaskParams, initial_records, process_pile


def run_pile(cfg, density: str, seed: int, condition: str, policy_name: str = "rule", image_prefix: str | None = None) -> PileResult:
    """더미 하나를 한 조건으로 처리한다. 같은 밀집도·시드·조건이면 같은 결과가 나온다."""
    with SimWorld.from_density(cfg, density, seed) as world:
        world.settle()
        workcell = make_workcell(world)
        params = TaskParams.from_config(cfg)
        if image_prefix:
            Image.fromarray(world.render(world.camera.name)).save(f"{image_prefix}_before.png")
        if condition == CONDITION_NONE:
            # (가) 개입 없음: 처음 상태만 보고 판정한다. 로봇은 움직이지 않는다.
            return PileResult(mode=condition, items=initial_records(workcell.perception.observe(), params), stop_reason="done")
        mode = MODE_PUSH if condition == CONDITION_PUSH else MODE_DIRECT
        policy = make_policy(policy_name, cfg, seed) if condition == CONDITION_PUSH else None
        result = process_pile(workcell, policy, params, mode)
        if image_prefix:
            Image.fromarray(world.render(world.camera.name)).save(f"{image_prefix}_after.png")
        return result


def parse_overrides(pairs: list[str]) -> dict:
    """`surface.friction=0.5` 형식의 값을 설정 덮어쓰기로 바꾼다."""
    overrides: dict = {}
    for pair in pairs:
        key, _, text = pair.partition("=")
        try:
            value = float(text) if "." in text or "e" in text.lower() else int(text)
        except ValueError:
            value = yaml.safe_load(text)  # 목록([0.0, -0.2, 0.05]), true/false, null, 그 밖의 글자
        set_by_path(overrides, key, value)
    return overrides


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--density", default="medium", choices=DENSITY_LEVELS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--condition", default=CONDITION_PUSH, choices=CONDITIONS)
    parser.add_argument("--policy", default="rule", choices=["rule", "random"])
    parser.add_argument("--images", action="store_true", help="처리 전·후 상단 카메라 이미지를 저장")
    parser.add_argument("--set", nargs="*", default=[], metavar="경로=값", help="설정 값 덮어쓰기. 예: surface.friction=0.5")
    args = parser.parse_args()
    cfg = load_config(overrides=parse_overrides(args.set))
    prefix = str(out_dir("episode") / f"{args.density}_seed{args.seed}_{args.condition}") if args.images else None
    result = run_pile(cfg, args.density, args.seed, args.condition, args.policy, prefix)

    print(f"밀집도 {args.density}, 시드 {args.seed}, 조건 {CONDITION_LABELS[args.condition]}")
    for event in result.events:
        rest = ", ".join(f"{k}={v}" for k, v in event.items() if k not in ("t", "kind") and v not in ("", [], None))
        print(f"  {event['t']:7.2f}초  {event['kind']:<10s} {rest}")
    print("박스별 결과")
    for item in result.items:
        if args.condition == CONDITION_NONE:
            print(f"  박스 {item.box_id}: {'통과' if item.passive_ok else '통과 못 함'} {item.passive_reason}")
        else:
            print(
                f"  박스 {item.box_id}: {item.outcome} {item.reason} (집기 시도 {item.pick_attempts}회, "
                f"앞선 밀기 {item.pushes_before}회, {item.time_spent:.1f}초)"
            )
    if args.condition != CONDITION_NONE:
        print(f"밀기 {result.pushes}회, 전체 {result.duration:.1f} 시뮬레이션 초, 종료 사유 {result.stop_reason}")
    if prefix:
        print(f"이미지: {(out_dir('episode')).relative_to(REPO_DIR).as_posix()}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

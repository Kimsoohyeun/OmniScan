"""움직이는 컨베이어 라인의 작업 논리: 흘러오는 박스를 보고, 집을 것을 골라, 목적지 팔레트에 놓는다.

`interfaces.py`와 `line_interfaces.py`만 쓴다. 시뮬레이션인지 실제 장비인지 모른다.

흐름
  1. 벨트를 본다. 팔 앞이 혼잡하면(박스가 둘 이상 몰렸거나, 집을 수 없는 박스가 있으면) 벨트를 늦춘다.
  2. 집을 수 있다고 본 박스 가운데 가장 하류에 있는 것(먼저 나가 버릴 것)부터, 닿는 범위를 벗어나기 전에
     집을 수 있는 첫 박스를 고른다. 겹쳐 얹힌 박스는 위의 것이 먼저 집을 수 있는 박스로 보이므로 위에서부터 집게 된다.
  3. 집을 수 없는 박스(옆 박스에 막혔거나 기울었다)는 밀어 본다. 밀기 정책이 낸 밀기 가운데 그 무더기를 겨냥한 것을 쓴다.
     밀기는 확실하지 않은 일이라, 지금 집을 것이 없거나 집을 박스가 오기까지 시간이 남을 때만 한다.
     집거나 밀고 나면 처음부터 다시 본다(배치가 달라지므로).
  4. 할 것이 없으면 잠깐 기다렸다 다시 본다.
  5. 들어올 박스가 없고 벨트가 비면 끝낸다.

바코드를 읽어야 목적지를 안다(`Sorter.destination`). 벨트 위에서 바코드가 위로 보이는 박스는 상단 카메라가 읽는다.
위에서 읽히지 않는 박스(바코드가 옆이나 아래를 향한다)는 집어서 판독 자리의 카메라에 들어 보이고, 읽힌 목적지에 놓는다.
판독 자리 대신 뒤집기 받침이 있으면(`LineCell.flip`), 받침으로 가져가며 읽고, 안 읽히면 받침에 놓고 굴려서 받침 카메라로 읽는다.
상품 DB가 있으면(`LineCell.products`), DB에 없는 바코드의 박스(신상품)는 판독 자리나 받침에서 여러 면을 찍어 등록하고,
등록된 목적지에 놓는다. 등록하지 못하면 예외 받침에 놓는다. 바코드를 못 읽은 박스는 외관으로 어느 상품인지 알아봐 적어 둔다.
집고 놓는 사이에는 대기 자세로 돌아가지 않는다. 놓은 자리에서 바로 다음 박스로 가고, 할 일이 없을 때만 대기 자세로 간다.
끝내 읽히지 않으면 예외 받침에 놓는다. 다른 박스에 덮여 바코드가 가려진 박스는 위의 박스를 치운 뒤에 읽힌다.

인지가 박스를 잠깐 놓칠 때를 위해, 보이지 않게 된 박스를 얼마 동안 잊지 않는다(`BoxMemory`, 설정으로 켠다).
분할 모델이 한두 장면 박스를 놓쳐도 벨트가 실어 간 자리에 있다고 본다.

두 팔 라인(계획서의 Arm 1, Arm 2 분업)
  - Arm 1(`run_singulator`): 상류에서 겹쳐 얹힌 박스를 내려 벨트의 빈자리에 떼어 놓고, 붙거나 기운 박스를 민다. 바코드는 보지 않는다.
  - Arm 2(`run_line`): 위의 흐름 그대로다. 다만 정상품의 목적지가 벨트 끝(출고, `PalletStation.ships`)이면 위에서 읽힌 박스는
    건드리지 않고, 들어 보여 읽은 박스는 벨트에 다시 놓아 내보낸다. Arm 1이 맡는 상류(`LineParams.claim_from` 앞)의 박스는 보지 않는다.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field, replace
from typing import Callable

from .config import Config
from .interfaces import BarcodeFace, BoxObservation, Observation, PlaceTarget, SkillResult
from .line_interfaces import DEFECT, EXCEPTION, NEW_PRODUCT, LineCell
from .push_policy import PushPolicy

STUCK_REASONS = ("blocked", "tilted")  # 밀어서 나아질 수 있는 "집을 수 없는" 이유

PLACED = "placed"  # 목적지 팔레트의 자리에 바르게 놓았다
MISPLACED = "misplaced"  # 놓았지만 자리에서 벗어났다
PICK_FAILED = "pick_failed"  # 집으려 했지만 끝내 놓지 못했다
NO_DESTINATION = "no_destination"  # 목적지를 몰라 건드리지 않았다
UNREAD = "unread"  # 끝내 바코드를 읽지 못해 예외 받침에 놓았다(들어 보여도 읽히지 않았거나, 위로 보이는데도 읽히지 않았다)

HIDDEN_FACES = (BarcodeFace.SIDE, BarcodeFace.BOTTOM)  # 위에서는 읽을 수 없어, 집어서 들어 보여야 하는 면
CONFIRM_SIGHTINGS = 2  # 읽히지 않은 박스는 이만큼 거듭 보인 뒤에 믿는다(한 장면에만 나타나는 잘못 찾은 것을 걸러 낸다)
UNREADABLE_SIGHTINGS = 3  # 바코드가 위로 보이는데 읽히지 않는 박스는 이만큼 거듭 보이고, 아래 시간이 지난 뒤에 훼손으로 본다


@dataclass(frozen=True)
class LineParams:
    idle_wait: float
    max_attempts: int
    time_limit: float
    push: bool = False  # 집을 수 없는 박스를 밀어 본다(밀기 정책과 미는 기술이 있을 때)
    max_pushes: int = 2  # 박스 하나를 겨냥해 미는 횟수
    push_slack: float = 6.0  # 집을 박스가 오기까지 이만큼 남아 있으면 그사이에 민다(밀기 한 번에 드는 시간)
    cluster_radius: float = 0.10  # 이 거리 안의 박스는 한 무더기로 본다
    slow_ratio: float | None = None  # 혼잡할 때 벨트 속도의 비율. None이면 늦추지 않는다
    work_window: tuple[float, float] = (-0.30, 0.24)  # 팔이 일하는 구간(벨트 진행 방향 좌표). 이 안에서만 혼잡을 따지고 민다
    settle_wait: float = 0.15  # 벨트 속도를 바꾼 뒤 다시 보기까지 기다리는 시간
    slow_horizon: float = 18.0  # 이 시간(두 개를 처리할 시간) 안에 구간을 빠져나갈 박스가 둘 이상이면 혼잡하다고 본다
    track_memory: float = 0.0  # 보이지 않게 된 박스를 이 시간(초)까지는 벨트가 실어 간 자리에 있다고 본다. 0이면 기억하지 않는다
    inspect_all: bool = False  # 목적지를 아는 박스도 판독 자리에 들어 보여 모든 면의 파손을 본다(판독 자리가 있을 때)
    inspect_cycle: float = 0.0  # 박스 하나를 처리하는 시간(초)의 어림. 뒤의 박스들이 이 간격으로 제때 집히지 않을 만큼 밀려 있으면 모든 면을 보지 않는다. 0이면 따지지 않는다
    unreadable_wait: float = 2.0  # 바코드가 위로 보이는데 이 시간(초) 넘게 읽히지 않으면 훼손으로 보고 예외 받침에 놓는다
    register_new: bool = True  # 신상품을 찍어 등록한다. 거짓이면 등록하지 않고 예외 받침에 놓는다(상품 DB가 있을 때)
    flip_max_rolls: int = 2  # 뒤집기 받침에서 박스 하나를 굴리는 횟수의 상한
    flip_settle: float = 0.1  # 놓거나 굴린 뒤 받침을 보기까지 기다리는 시간(초)
    flip_belt_ratio: float | None = None  # 받침에서 굴리는 동안의 벨트 속도 비율. None이면 slow_ratio와 같다
    claim_from: float | None = None  # 두 팔 라인에서 이 팔이 맡는 구간의 시작(벨트 진행 방향 좌표). 이보다 상류의 박스는 다른 팔이 맡는다

    @classmethod
    def from_config(cls, cfg: Config) -> "LineParams":
        task = cfg.conveyor.task
        slow = task.get("slow_ratio")
        flip = (cfg.conveyor.get("scan") or {}).get("flip") or {}
        return cls(
            idle_wait=float(task.idle_wait),
            max_attempts=int(task.max_attempts),
            time_limit=float(task.time_limit),
            push=bool(task.get("push")),
            max_pushes=int(task.get("max_pushes") or 0),
            push_slack=float(task.get("push_slack") or 6.0),
            cluster_radius=float(task.get("cluster_radius") or 0.10),
            slow_ratio=None if slow is None else float(slow),
            work_window=tuple(float(v) for v in (task.get("work_window") or (-0.30, 0.24))),
            settle_wait=float(task.get("settle_wait") or 0.15),
            slow_horizon=float(task.get("slow_horizon") or 18.0),
            track_memory=float(task.get("track_memory") or 0.0),
            inspect_all=str((cfg.conveyor.get("defect") or {}).get("inspect") or "seen") == "all" and bool((cfg.conveyor.get("defect") or {}).get("enabled")),
            inspect_cycle=float((cfg.conveyor.get("defect") or {}).get("inspect_cycle") or 0.0),
            unreadable_wait=float(task.get("unreadable_wait") or 2.0),
            register_new=bool((cfg.conveyor.get("products") or {}).get("register", True)),
            flip_max_rolls=int(flip.get("max_rolls") or 2),
            flip_settle=float(flip.get("settle") or 0.1),
            flip_belt_ratio=None if flip.get("belt_ratio") is None else float(flip["belt_ratio"]),
            claim_from=float(cfg.conveyor.dual.handoff) if cfg.conveyor.get("dual") else None,
        )


@dataclass
class LineRecord:
    """작업 논리가 손댄 박스 하나의 기록."""

    box_id: int
    destination: str | None
    outcome: str = PICK_FAILED
    attempts: int = 0
    last_status: str = ""
    slot: int | None = None
    position_error: float | None = None
    yaw_error: float | None = None
    read_by: str = ""  # 바코드를 읽은 곳: belt(벨트 위 상단 카메라), hand(집어서 들어 보임), plate(뒤집기 받침에서 굴린 뒤), 읽지 못했으면 빈 값. 읽기를 따지지 않으면 빈 값
    show_detail: str = ""  # 들어 보였을 때 읽힌 자세(`read:<번호>`, `read:regrasp:<번호>`), 받침에서 읽혔을 때 `flip:<굴린 횟수>`, 못 읽었으면 `unread`, `unreadable`, `cannot_flip`. 등록하지 않은 신상품은 `new_product`
    shown: bool = False  # 판독 자리에 들어 보였다(읽으려고, 또는 모든 면의 파손을 보려고)
    rolls: int = 0  # 뒤집기 받침에서 굴린 횟수
    new_product: bool = False  # 읽은 바코드가 그때의 상품 DB에 없었다
    registered: bool = False  # 이 박스를 찍어 신상품으로 등록했다
    identified: int | None = None  # 바코드를 못 읽었을 때 외관으로 알아본 상품. 모르면 None
    similarity: float | None = None  # 그때의 유사도
    defect_seen: str = ""  # 파손을 찾은 때: belt(집기 전에 벨트 위에서), hand(들어 보이는 동안), plate(받침에서 굴리는 동안). 찾지 못했으면 빈 값
    started_at: float | None = None  # 집기 시작한 시각
    finished_at: float | None = None  # 놓고 손을 뗀 시각(대기 자세로 돌아가는 설정이면 돌아온 시각)


@dataclass
class LineResult:
    records: dict[int, LineRecord] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    duration: float = 0.0
    stop_reason: str = ""
    skipped: dict[int, int] = field(default_factory=dict)  # 박스 → "집을 시간이 없다"고 본 횟수
    pushes: int = 0  # 민 횟수
    pushes_on: dict[int, int] = field(default_factory=dict)  # 박스 → 그 박스를 겨냥해 민 횟수
    slow_time: float = 0.0  # 벨트를 늦춰 돌린 시간(초)
    # 아래 둘은 팔이 쉬는 동안 본 것만 담는다. 팔이 다른 박스를 처리하는 동안 지나간 박스는 빠진다.
    seen_graspable: set[int] = field(default_factory=set)  # 한 번이라도 집을 수 있다고 본 박스
    reasons: dict[int, set[str]] = field(default_factory=dict)  # 박스 → 집을 수 없다고 본 이유들(가려짐은 뺀다)

    def count(self, outcome: str) -> int:
        return sum(record.outcome == outcome for record in self.records.values())


def downstream_first(boxes: list[BoxObservation], velocity: tuple[float, float]) -> list[BoxObservation]:
    """벨트가 가는 방향으로 가장 멀리 간 박스부터."""
    return sorted(boxes, key=lambda box: -(box.position[0] * velocity[0] + box.position[1] * velocity[1]))


def has_time(obs: Observation, target: int, done: set[int], velocity, window_end: float, cycle: float) -> bool:
    """`target`을 처리하는 데 `cycle`초를 쓰고, 뒤의 박스도 하나에 `cycle`초씩 써도 모두 구간을 빠져나가기 전에 집을 수 있는가.

    카메라에 보이는 박스만 센다. 하류의 것부터 차례로 처리한다고 본다.
    """
    speed = float(velocity[0])
    if cycle <= 0 or speed <= 1e-6:
        return True
    left = sorted((window_end - float(b.position[0])) / speed for b in obs.boxes if b.id != target and b.id not in done)
    return all(time >= cycle * order for order, time in enumerate((t for t in left if t > 0), start=1))


def congested(obs: Observation, done: set[int], zone: tuple[float, float], count_zone: tuple[float, float] | None = None) -> bool:
    """팔 앞이 혼잡한가: 구간(`zone`) 안에 집을 수 없는 박스가 있거나, 처리할 박스가 `count_zone` 안에 둘 이상이다.

    `count_zone`을 주지 않으면 `zone`과 같다. 빠른 벨트에서는 더 상류까지 세려고 따로 준다.
    """
    count_zone = zone if count_zone is None else count_zone
    todo = [b for b in obs.boxes if b.id not in done]
    if any(not b.graspable and b.reason != "too_wide" for b in todo if zone[0] <= b.position[0] <= zone[1]):
        return True
    return sum(1 for b in todo if count_zone[0] <= b.position[0] <= count_zone[1]) >= 2


class BoxMemory:
    """잠깐 보이지 않은 박스를 잊지 않는다.

    분할 모델은 같은 박스를 어떤 장면에서는 찾고 어떤 장면에서는 놓친다. 놓친 순간에 그 박스가 없다고 보면
    혼잡한데 벨트를 다시 빠르게 돌리거나, 먼저 나갈 박스를 두고 뒤의 박스를 집으러 간다.
    그래서 마지막으로 본 모습을 `hold`초 동안 간직하고, 그동안은 벨트가 실어 간 자리에 그대로 있다고 본다.
    팔이 건드린 박스는 자리가 바뀌었을 수 있으므로 `forget`으로 지운다.
    """

    def __init__(self, hold: float, x_max: float):
        self.hold, self.x_max = hold, x_max
        self._kept: dict[int, tuple[BoxObservation, float, float]] = {}  # 박스 → (지금 자리로 옮긴 마지막 모습, 마지막으로 본 시각, 옮긴 시각)

    def update(self, obs: Observation, velocity: tuple[float, float], keep: Callable[[int], bool]) -> Observation:
        """이번에 본 것을 기억하고, 보이지 않는 박스 가운데 아직 기억하는 것을 더해서 돌려준다.

        `velocity`는 지난번에 부른 뒤로 벨트가 돈 속도다. `keep`이 거짓인 박스(끝난 박스, 목적지를 모르는 박스)는 기억하지 않는다.
        """
        seen = {box.id for box in obs.boxes}
        extra = []
        for box_id, (box, last_seen, moved_at) in list(self._kept.items()):
            if box_id in seen:
                continue
            dt = obs.stamp - moved_at
            moved = replace(box, position=(box.position[0] + velocity[0] * dt, box.position[1] + velocity[1] * dt, box.position[2]))
            if obs.stamp - last_seen > self.hold or moved.position[0] > self.x_max or not keep(box_id):
                del self._kept[box_id]
                continue
            self._kept[box_id] = (moved, last_seen, obs.stamp)
            extra.append(moved)
        for box in obs.boxes:
            if keep(box.id):
                self._kept[box.id] = (box, obs.stamp, obs.stamp)
            else:
                self._kept.pop(box.id, None)
        return replace(obs, boxes=obs.boxes + tuple(extra)) if extra else obs

    def forget(self, ids) -> None:
        for box_id in ids:
            self._kept.pop(box_id, None)

    def advance(self, stamp: float, velocity: tuple[float, float]) -> None:
        """기억한 박스를 `stamp`까지 그 속도로 옮겨 둔다. 벨트 속도를 보지 않는 동안에 바꿀 때, 바꾸기 직전에 부른다."""
        for box_id, (box, last_seen, moved_at) in list(self._kept.items()):
            dt = stamp - moved_at
            moved = replace(box, position=(box.position[0] + velocity[0] * dt, box.position[1] + velocity[1] * dt, box.position[2]))
            self._kept[box_id] = (moved, last_seen, stamp)


def run_line(
    cell: LineCell,
    params: LineParams,
    on_event: Callable[[dict], None] | None = None,
    policy: PushPolicy | None = None,
    others_busy: Callable[[], bool] | None = None,
) -> LineResult:
    """들어올 박스가 없고 벨트가 빌 때까지 돌린다.

    `on_event`를 주면 일이 생길 때마다 불러 준다. `policy`(밀기 정책)를 주고 `params.push`가 참이면
    집을 수 없는 박스를 밀어 본다. `others_busy`를 주면(두 팔 라인) 다른 팔이 박스를 들고 있는 동안은 끝내지 않는다.
    """
    result = LineResult()
    clock = cell.clock
    started = clock.now()
    pushing = params.push and policy is not None and cell.pusher is not None
    slow = False
    ratio = 1.0  # 지금 벨트에 지령한 속도 비율
    # 박스 수를 세는 구간: 원래 속도로 `slow_horizon` 안에 일하는 구간을 빠져나갈 박스까지. 벨트가 빠를수록 상류로 길어진다.
    nominal = cell.belt.velocity()
    reach_back = math.hypot(nominal[0], nominal[1]) * params.slow_horizon
    count_zone = (min(params.work_window[0], params.work_window[1] - reach_back), params.work_window[1])

    def log(kind: str, **data) -> None:
        event = {"t": round(clock.now() - started, 3), "kind": kind, **data}
        result.events.append(event)
        if on_event is not None:
            on_event(event)

    def given_up(box_id: int) -> bool:
        record = result.records.get(box_id)
        return record is not None and (record.outcome in (PLACED, MISPLACED, NO_DESTINATION, UNREAD) or record.attempts >= params.max_attempts)

    memory = BoxMemory(params.track_memory, params.work_window[1] + 0.02) if params.track_memory > 0 else None
    # 판독 자리가 있으면 위에서 읽히지 않는 박스를 집어서 들어 보인다. 없으면 목적지를 모르는 박스는 건드리지 않는다.
    hand_scan = cell.scanner is not None and cell.station is not None
    # 뒤집기 받침이 있으면 그런 박스를 받침에 놓고 굴려 가며 읽는다.
    flipping = cell.flip is not None and cell.flipper is not None
    reads = hand_scan or flipping  # 위에서 읽히지 않는 박스를 읽을 방법이 있다
    registering = reads and cell.products is not None and params.register_new  # 신상품을 판독 자리나 뒤집기 받침에서 찍어 등록한다
    plate_left: int | None = None  # 받침에 남겨 둔 박스(굴리다가, 또는 받침에서 집다가 실패했다). 다음 바퀴에 다시 해 본다
    plate_blocked = False  # 받침에 치우지 못한 박스가 있다. 더는 받침을 쓰지 않는다
    sightings: dict[int, int] = {}  # 박스 → 인지에 잡힌 횟수
    unread_top: dict[int, float] = {}  # 박스 → 바코드가 위로 보이는데 읽히지 않은 채로 처음 보인 시각

    def shipping(box_id: int) -> bool:
        """벨트가 실어 내보낼 박스인가(목적지를 알고, 그 목적지가 출고다)."""
        return cell.pallets.ships(cell.sorter.destination(box_id))

    def known(box_id: int) -> bool:
        """처리할 박스로 믿는가: 목적지를 알거나, 아직 읽지 못했어도 거듭 보였다."""
        if cell.sorter.destination(box_id) is not None:
            return True
        return reads and sightings.get(box_id, 0) >= CONFIRM_SIGHTINGS

    whole: dict[str, Observation] = {}  # 마지막으로 본 장면 전체(다른 팔이 맡는 상류까지). 벨트를 늦출지 정할 때 곧 올 박스를 센다

    def look() -> Observation:
        seen = cell.perception.observe()
        for box in seen.boxes:
            sightings[box.id] = sightings.get(box.id, 0) + 1
            if reads and box.barcode_face == BarcodeFace.TOP and cell.sorter.destination(box.id) is None:
                unread_top.setdefault(box.id, seen.stamp)
            else:
                unread_top.pop(box.id, None)
        if memory is not None:
            seen = memory.update(seen, cell.belt.velocity(), lambda i: known(i) and not given_up(i))
        whole["obs"] = seen
        if params.claim_from is not None:  # 상류는 다른 팔이 맡는다
            seen = replace(seen, boxes=tuple(b for b in seen.boxes if b.position[0] >= params.claim_from))
        return seen

    def slow_down(why: str, to: float | None = None) -> None:
        """팔이 한 박스에 오래 매인다. 그동안 뒤따르는 박스가 일하는 구간을 지나가 버리지 않게 벨트를 늦춘다.
        `to`를 주면 혼잡할 때보다 더 늦춘다. 동작이 끝나면 혼잡 판단이 다시 정한다."""
        nonlocal slow, slow_from, ratio
        if params.slow_ratio is None:
            return
        target = params.slow_ratio if to is None else min(to, params.slow_ratio)
        if slow and ratio <= target:
            return
        if memory is not None:
            memory.advance(clock.now(), cell.belt.velocity())
        if not slow:
            slow, slow_from = True, clock.now()
        ratio = target
        cell.belt.set_speed_ratio(target)
        log("belt", slow=True, why=why)

    def plate_reader(box_id: int, record: LineRecord, found: dict) -> Callable:
        """팔이 받침 위에 박스를 든 채로 부르는 읽기. 읽혔으면 `found`에 자리를 적고 놓을 자리를 돌려준다."""

        def read():
            cell.flip.read(box_id)
            return resolve(box_id, record, found)

        return read

    def resolve(box_id: int, record: LineRecord, found: dict):
        name = cell.sorter.destination(box_id)
        if name == NEW_PRODUCT:  # 읽었지만 DB에 없는 상품이다. 등록해야 놓을 자리를 안다
            record.new_product, record.read_by = True, record.read_by or "plate"
            return None
        slot = None if name is None else cell.pallets.next_slot(name)
        if slot is None:
            return None
        found["slot"], found["destination"] = slot, name
        if name == DEFECT:
            record.defect_seen = record.defect_seen or "plate"
        else:
            record.read_by = record.read_by or "plate"
        return slot.target

    def flip_until_read(box_id: int, record: LineRecord, spare) -> tuple[SkillResult, object, str | None]:
        """받침에 놓인 박스를 읽힐 때까지 굴리고, 읽힌 목적지(끝내 못 읽으면 예외 받침)에 놓는다. 사이에 대기 자세로 돌아가지 않는다.

        (마지막 동작의 결과, 놓은 자리, 목적지)를 돌려준다. 놓자마자 윗면, 먼 쪽 옆면, 양 끝면을 본다. 안 읽히면 박스를 90° 돌려
        굴린다. 그러면 남은 두 면(아랫면, 팔 쪽 옆면)이 함께 드러난다. 돌려 굴릴 수 없는 박스는 그대로 두 번 굴린다.
        """
        rolled, fails, note, found = 0, 0, "unread", {}
        read = plate_reader(box_id, record, found)
        while True:
            cell.picker.wait(params.flip_settle)
            seen = next((b for b in cell.flip.look() if b.id == box_id), None)
            if seen is None:
                cell.picker.rest()
                return SkillResult(False, "dropped", 0.0, "받침에서 벗어났다"), spare, None
            target = resolve(box_id, record, found)
            if target is None and record.new_product and registering:
                if cell.products.photograph(box_id):  # 사진이 모자라면 굴려서 다른 면을 더 찍는다
                    record.registered = True
                    target = resolve(box_id, record, found)  # 이제 아는 상품이다
            elif target is None and not record.new_product and cell.products is not None:
                cell.products.look(box_id, True)
            if target is not None:
                note = f"flip:{record.rolls}"
                break
            if record.new_product and not registering:
                break
            if cell.flip.seen_all(box_id):
                note = "unreadable"  # 여섯 면을 다 보았는데도 읽히지 않는다. 바코드가 훼손된 것이다
                break
            ways = [switch for switch in ((True, False) if rolled == 0 else (False, True)) if cell.flipper.can_roll(seen, switch)]
            if not ways or rolled >= params.flip_max_rolls or fails >= 2:
                break
            slow_down("flip", params.flip_belt_ratio)
            outcome = cell.flipper.roll(seen, ways[0], read)
            log("roll", box=box_id, switch=ways[0], status=outcome.status, detail=outcome.detail, duration=round(outcome.duration, 3))
            if outcome.status == "placed":  # 기울이는 동안 읽혀서 그대로 목적지에 놓았다
                record.destination = found["destination"]
                return replace(outcome, detail=f"flip:{record.rolls}:tilt"), found["slot"], found["destination"]
            if outcome.status == "rolled":
                rolled += 1
                record.rolls += 1
            else:
                fails += 1
        if record.new_product and not found:
            note = "new_product"
        slot, destination = found.get("slot", spare), found.get("destination")
        record.destination = destination
        outcome = cell.flipper.take(seen, slot.target)
        return SkillResult(outcome.success, outcome.status, outcome.duration, note if outcome.status == "placed" else outcome.detail, outcome.extra_ids), slot, destination

    def settle_pick(box_id: int, record: LineRecord, outcome: SkillResult, slot, destination: str | None, how: str) -> None:
        """집어서 놓는 동작이 끝난 뒤의 기록과 판정."""
        record.last_status = outcome.status
        record.finished_at = round(clock.now() - started, 3)
        if memory is not None:
            memory.forget((box_id, *outcome.extra_ids))  # 집었거나 건드린 박스는 자리가 바뀌었다
        log(
            "pick", box=box_id, destination=destination, slot=slot.index, status=outcome.status, detail=outcome.detail,
            duration=round(outcome.duration, 3), shown=how == "show", how=how,
        )
        if outcome.status == "placed":
            judgement = cell.pallets.judge(box_id, slot)
            cell.pallets.commit(slot, box_id)
            record.slot = slot.index
            record.position_error = round(judgement.position_error, 5)
            record.yaw_error = round(judgement.yaw_error, 5)
            if destination is None and cell.products is not None and not record.new_product:
                product, similarity = cell.products.identify(box_id)
                record.identified, record.similarity = product, round(similarity, 4)
            if destination is None:
                record.outcome = UNREAD  # 예외 받침에 놓았다. 사람이 처리한다
            else:
                record.outcome = PLACED if judgement.success else MISPLACED
            log("judge", box=box_id, success=judgement.success, detail=judgement.detail, unread=destination is None)

    while True:
        if clock.now() - started > params.time_limit:
            result.stop_reason = "time_limit"
            break
        loop_started = clock.now()
        slow_from = loop_started  # 이번 바퀴에서 벨트가 느리게 돈 시간을 세기 시작하는 시각
        if plate_left is not None:
            # 받침에 남겨 둔 박스가 있다. 한 번 더 해 본다. 그래도 안 되면 받침을 더 쓰지 않는다(사람이 치워야 한다).
            record, spare = result.records[plate_left], cell.pallets.next_slot(EXCEPTION)
            if spare is not None and record.attempts < params.max_attempts and any(b.id == plate_left for b in cell.flip.look()):
                record.attempts += 1
                outcome, slot, destination = flip_until_read(plate_left, record, spare)
                record.show_detail = outcome.detail if outcome.status == "placed" else record.show_detail
                settle_pick(plate_left, record, outcome, slot, destination, "flip")
            if any(b.id == plate_left for b in cell.flip.look()):
                plate_blocked = True
                log("plate_blocked", box=plate_left)
            plate_left = None
            if slow:
                result.slow_time += clock.now() - slow_from
            continue
        obs = look()
        if params.slow_ratio is not None:
            ahead = whole.get("obs", obs)  # 두 팔 라인에서는 아직 맡지 않은 상류의 박스도 곧 온다
            done = {b.id for b in ahead.boxes if given_up(b.id) or shipping(b.id)}
            want = congested(ahead, done, params.work_window, count_zone)
            target = params.slow_ratio if want else 1.0
            if want != slow or ratio != target:  # 굴리는 동안 더 늦춰 둔 것도 여기서 되돌린다
                if want != slow:
                    log("belt", slow=want)
                slow, ratio = want, target
                cell.belt.set_speed_ratio(target)
                cell.picker.wait(params.settle_wait)  # 박스가 새 속도를 따라간 뒤에 다시 본다
                obs = look()
        velocity = cell.belt.velocity()
        for box in obs.boxes:
            if box.graspable:
                result.seen_graspable.add(box.id)
            elif box.reason != "occluded":  # 터널 안이나 카메라 밖은 세지 않는다
                result.reasons.setdefault(box.id, set()).add(box.reason)

        def thorough(box_id: int, obs: Observation = whole.get("obs", obs), velocity=velocity) -> bool:  # 이 박스의 모든 면을 볼 것인가
            # 두 팔 라인에서는 아직 맡지 않은 상류의 박스도 곧 와서 시간을 쓴다. 그래서 장면 전체로 따진다
            finished = {b.id for b in obs.boxes if given_up(b.id) or (b.id != box_id and shipping(b.id))}
            return params.inspect_all and has_time(obs, box_id, finished, velocity, params.work_window[1], params.inspect_cycle)

        # 1) 집을 수 있는 박스: 가장 하류의 것부터, 닿는 범위 안에서 집을 수 있는 첫 박스를 고른다.
        pick = None  # (박스, 자리, 목적지, 집기 시작까지 남은 시간, 하는 일: place·show·flip, 예외 받침의 자리)
        for box in downstream_first([b for b in obs.boxes if b.graspable], velocity):
            record = result.records.get(box.id)
            if record is not None and (record.outcome in (PLACED, MISPLACED, UNREAD) or record.attempts >= params.max_attempts):
                continue
            destination = cell.sorter.destination(box.id)
            if destination is None and reads:
                # 아직 바코드를 읽지 못했다. 가려진 박스는 상단 카메라가 읽을 때까지 둔다(가린 박스를 치우면 읽힌다).
                # 옆이나 아래를 향한 박스는 집어서 판독 자리에 들어 보인다. 읽히지 않으면 예외 받침에 놓는다.
                # 바코드가 위로 다 보이는데도 읽히지 않는 박스는 바코드가 훼손된 것이다. 들어 보일 것 없이 예외 받침에 놓는다.
                if box.barcode_face == BarcodeFace.TOP:
                    since = unread_top.get(box.id)
                    if since is None or obs.stamp - since < params.unreadable_wait or sightings.get(box.id, 0) < UNREADABLE_SIGHTINGS:
                        continue
                    spare = cell.pallets.next_slot(EXCEPTION)
                    delay = None if spare is None else cell.picker.pick_delay(box, obs.stamp, velocity, spare.target)
                    if delay is None:
                        result.skipped[box.id] = result.skipped.get(box.id, 0) + 1
                        continue
                    pick = (box, spare, None, delay, "place", spare)
                    break
                if box.barcode_face not in HIDDEN_FACES or sightings.get(box.id, 0) < CONFIRM_SIGHTINGS:
                    continue
                spare = cell.pallets.next_slot(EXCEPTION)
                if spare is None:
                    continue
                if not flipping:
                    how, delay = "show", cell.picker.show_delay(box, obs.stamp, velocity, cell.station)
                elif plate_blocked or not cell.flipper.can_flip(box):
                    # 받침에서 굴릴 수 없는 박스다(집을 면이 그리퍼보다 넓다). 읽을 방법이 없으니 바로 예외 받침에 놓는다
                    how, delay = "place", cell.picker.pick_delay(box, obs.stamp, velocity, spare.target)
                else:
                    how, delay = "flip", cell.picker.pick_delay(box, obs.stamp, velocity, cell.flipper.landing(box))
                if delay is None:
                    result.skipped[box.id] = result.skipped.get(box.id, 0) + 1
                    continue
                pick = (box, spare, None, delay, how, spare)
                break
            if destination == NEW_PRODUCT:
                # DB에 없는 상품이다. 판독 자리에 들어 보이며 찍어 등록한다. 등록하지 않는 설정이거나 자리가 없으면 예외 받침에 놓는다.
                spare = cell.pallets.next_slot(EXCEPTION)
                how = "place" if not registering else "show" if hand_scan else "flip" if not plate_blocked and cell.flipper.can_flip(box) else "place"
                if spare is None:
                    delay = None
                elif how == "show":
                    delay = cell.picker.show_delay(box, obs.stamp, velocity, cell.station)
                else:
                    delay = cell.picker.pick_delay(box, obs.stamp, velocity, cell.flipper.landing(box) if how == "flip" else spare.target)
                if delay is None:
                    result.skipped[box.id] = result.skipped.get(box.id, 0) + 1
                    continue
                pick = (box, spare, None, delay, how, spare)
                break
            slot = None if destination is None else cell.pallets.next_slot(destination)
            if slot is None:
                if record is None:
                    result.records[box.id] = LineRecord(box.id, destination, NO_DESTINATION)
                    log("skip", box=box.id, reason=NO_DESTINATION)
                continue
            if hand_scan and destination != DEFECT and thorough(box.id):
                # 목적지는 알지만, 아직 보지 못한 면의 파손을 보려고 판독 자리에 들어 보인다.
                # 그럴 시간이 없거나 뒤에 박스가 밀려 있으면 바로 놓는다.
                spare = cell.pallets.next_slot(EXCEPTION)
                delay = None if spare is None else cell.picker.show_delay(box, obs.stamp, velocity, cell.station)
                if delay is not None:
                    pick = (box, slot, destination, delay, "show", spare)
                    break
            if cell.pallets.ships(destination):
                continue  # 벨트가 실어 내보낸다. 팔이 옮기지 않는다
            delay = cell.picker.pick_delay(box, obs.stamp, velocity, slot.target)
            if delay is None:
                result.skipped[box.id] = result.skipped.get(box.id, 0) + 1
                continue
            pick = (box, slot, destination, delay, "place", None)
            break

        # 2) 집을 수 없는 박스를 미는 것은 확실하지 않은 일이다. 지금 집을 것이 없거나, 집을 박스가 오기까지
        #    밀 시간이 남을 때만 한다. 가장 하류의 무더기부터 본다.
        action, stuck, cluster = None, None, set()
        if pushing and (pick is None or pick[3] >= params.push_slack):
            proposals = None
            for box in downstream_first([b for b in obs.boxes if not b.graspable], velocity):
                if box.reason not in STUCK_REASONS or given_up(box.id):
                    continue
                if not params.work_window[0] <= box.position[0] <= params.work_window[1]:
                    continue  # 아직 멀다(터널 근처의 박스는 덮개 때문에 막힌 것처럼 보일 뿐이다)
                if proposals is None:
                    proposals = policy.propose(obs)
                near = {
                    o.id for o in obs.boxes
                    if (o.position[0] - box.position[0]) ** 2 + (o.position[1] - box.position[1]) ** 2 <= params.cluster_radius ** 2
                }
                action = next(
                    (
                        a for a in proposals
                        if a.target_id in near
                        and result.pushes_on.get(a.target_id, 0) < params.max_pushes
                        and cell.pusher.can_push_moving(a, obs.stamp, velocity)
                    ),
                    None,
                )
                if action is not None:
                    stuck, cluster = box, near
                    break

        acted = True
        if action is not None:
            outcome = cell.pusher.push_moving(action, obs.stamp, velocity)
            result.pushes += 1
            result.pushes_on[action.target_id] = result.pushes_on.get(action.target_id, 0) + 1
            log("push", box=action.target_id, stuck=stuck.id, reason=stuck.reason, status=outcome.status, duration=round(outcome.duration, 3))
            if memory is not None:
                memory.forget(cluster)  # 밀린 박스들은 자리가 바뀌었다
        elif pick is not None:
            box, slot, destination, _, how, spare = pick
            shown = how == "show"
            record = result.records.get(box.id)
            if record is None:
                record = result.records[box.id] = LineRecord(box.id, destination)
            record.attempts += 1
            record.started_at = round(clock.now() - started, 3)
            record.destination = destination
            fresh = destination is None and cell.sorter.destination(box.id) == NEW_PRODUCT  # 벨트 위에서 읽혔는데 DB에 없다
            if fresh:
                record.new_product, record.read_by = True, record.read_by or "belt"
            if destination == DEFECT:
                record.defect_seen = record.defect_seen or "belt"
            elif destination is not None and reads:
                record.read_by = record.read_by or "belt"
            if shown:
                # 판독 자리에 들어 보인다. 목적지를 모르는 박스는 읽으려고, 아는 박스는 모든 면의 파손을 보려고 보인다.
                # 자세마다 카메라가 본 뒤의 목적지를 다시 묻는다(읽혔으면 팔레트, 파손이 보였으면 불량 받침).
                unknown = destination is None
                full = thorough(box.id)
                found: dict = {}

                def read(box_id: int = box.id, found: dict = found, record: LineRecord = record):
                    cell.scanner.read(box_id)
                    name = cell.sorter.destination(box_id)
                    if name == NEW_PRODUCT:
                        record.new_product, record.read_by = True, record.read_by or "hand"
                        if registering and cell.products.photograph(box_id):
                            record.registered = True
                            name = cell.sorter.destination(box_id)  # 이제 아는 상품이다
                        else:
                            slow_down("register")  # 아직 사진이 모자라다. 다음 자세에서 더 찍는다
                            return None
                    if name is None:
                        if cell.products is not None:
                            cell.products.look(box_id, True)
                        slow_down("show")  # 한 번에 읽히지 않았다. 자세를 바꾸거나 다시 잡느라 팔이 오래 비운다
                        return None
                    read_slot = cell.pallets.next_slot(name)
                    if read_slot is None:
                        return None
                    found["slot"], found["destination"] = read_slot, name
                    return read_slot.target

                def glance(box_id: int = box.id, full: bool = full) -> bool:  # 자세를 바꾸는 도중에 읽혔는가
                    cell.scanner.read(box_id)
                    name = cell.sorter.destination(box_id)
                    if full:
                        return name == DEFECT  # 파손이 보였으면 남은 면은 볼 것 없다. 아니면 끝까지 돌려 본다
                    return name not in (None, NEW_PRODUCT)  # 신상품은 자세마다 멈춰서 찍는다

                outcome = cell.picker.pick_show_place(
                    box, obs.stamp, velocity, cell.station, read, spare.target, regrasp=unknown, show_all=full,
                    glance=glance,
                )
                record.shown = True
                if found:
                    slot, destination = found["slot"], found["destination"]
                    if destination == DEFECT:
                        record.defect_seen = record.defect_seen or "hand"
                    elif unknown:
                        record.read_by = record.read_by or "hand"
                    record.destination = destination
                elif not unknown:
                    slot = spare  # 목적지를 알던 박스인데 놓을 자리를 다시 받지 못했다(일어나지 않아야 한다). 예외 받침에 놓였다
                    destination = None
                record.show_detail = outcome.detail if outcome.status == "placed" else record.show_detail
                if record.new_product and destination is None:
                    record.show_detail = "new_product"  # 읽었지만 사진을 다 모으지 못해 등록하지 못했다
            elif how == "flip":
                # 뒤집기 받침으로 가져가며 읽는다. 안 읽히면 받침에 놓고, 읽힐 때까지 굴린 뒤, 읽힌 목적지에 놓는다.
                found = {}
                outcome = cell.flipper.bring(box, obs.stamp, velocity, plate_reader(box.id, record, found))
                if outcome.status == "placed":  # 가져가는 동안 읽혔다. 받침에 내려놓지 않고 목적지에 놓았다
                    slot, destination = found["slot"], found["destination"]
                    record.destination, record.show_detail = destination, "flip:hand"
                elif outcome.status == "landed":
                    log("to_plate", box=box.id, duration=round(outcome.duration, 3))
                    outcome, slot, destination = flip_until_read(box.id, record, spare)
                    record.show_detail = outcome.detail if outcome.status == "placed" else record.show_detail
                    if outcome.status not in ("placed", "dropped"):
                        plate_left = box.id  # 받침에서 집지 못했다. 박스가 받침에 남아 있다
            else:
                if destination is None and not fresh and cell.products is not None and box.barcode_face == BarcodeFace.TOP:
                    cell.products.look(box.id, False)  # 바코드가 훼손된 박스다. 집기 전에 겉모습을 봐 둔다
                outcome = cell.picker.pick_moving(box, obs.stamp, velocity, slot.target)
                if fresh:
                    record.show_detail = "new_product"
                elif destination is None:
                    # 바로 예외 받침에 놓았다: 바코드가 위로 보이는데 읽히지 않거나, 받침에서 굴릴 수 없는 박스다
                    record.show_detail = "unreadable" if box.barcode_face == BarcodeFace.TOP else "cannot_flip"
            settle_pick(box.id, record, outcome, slot, destination, how)
        else:
            acted = False
        if not acted:
            if not cell.belt.more_coming() and not obs.boxes and not (others_busy is not None and others_busy()):
                result.stop_reason = "done"
                break
            cell.picker.rest()  # 집을 것이 없을 때만 대기 자세로 간다. 있으면 놓은 자리에서 바로 다음 박스로 간다
            cell.picker.wait(params.idle_wait)
        if slow:
            result.slow_time += clock.now() - slow_from
    if slow:
        cell.belt.set_speed_ratio(1.0)
    result.duration = clock.now() - started
    cell.picker.rest()
    return result


@dataclass(frozen=True)
class SingulateParams:
    """두 팔 라인의 Arm 1(상류)이 박스를 떼어 놓는 일의 값."""

    window: tuple[float, float]  # 박스를 내리거나 미는 구간(벨트 진행 방향 좌표)
    limit: float  # 손이 이보다 하류로 가지 않는다(Arm 2가 맡는 구간과 겹치지 않게)
    spots: tuple[tuple[float, float], ...]  # 내린 박스를 놓을 벨트 위 자리의 후보 (x, y). 앞의 것부터 본다
    place_lead: float  # 고른 뒤 벨트에 놓기까지 걸리는 시간의 어림(초)
    margin: float  # 내려놓을 자리와 다른 박스 사이에 남길 거리
    idle_wait: float
    max_attempts: int
    max_pushes: int
    cluster_radius: float
    time_limit: float
    stacked_gap: float = 0.012  # 박스 아랫면이 벨트보다 이만큼 높으면 다른 박스 위에 얹힌 것으로 본다
    crowd_gap: float = 0.03  # 두 박스의 윗면 둘레가 이보다 가까우면 나란히 붙어 오는 것으로 보고 하나를 떼어 놓는다

    @classmethod
    def from_config(cls, cfg: Config) -> "SingulateParams":
        dual, task = cfg.conveyor.dual, cfg.conveyor.task
        arm_x, arm_y = float(cfg.arms.arm1.base_pos[0]), 0.0
        window = tuple(float(v) for v in dual.arm1_window)
        return cls(
            window=window,
            limit=float(dual.get("arm1_limit") or window[1]),
            spots=tuple((arm_x + float(dx), arm_y + float(dy)) for dx, dy in dual.place_spots),
            place_lead=float(dual.place_lead),
            margin=float(dual.place_margin),
            idle_wait=float(task.idle_wait),
            max_attempts=int(task.max_attempts),
            max_pushes=int(task.get("max_pushes") or 0),
            cluster_radius=float(task.get("cluster_radius") or 0.10),
            time_limit=float(task.time_limit),
        )


@dataclass
class SingulateResult:
    unstacked: int = 0  # 얹힌 박스를 내리거나 붙은 박스를 집어 벨트에 떼어 놓은 횟수
    unstack_failed: int = 0
    pushes: int = 0
    busy_time: float = 0.0  # 팔이 일한 시간(초)
    events: list[dict] = field(default_factory=list)


def free_spot(obs: Observation, box: BoxObservation, velocity, params: SingulateParams) -> PlaceTarget | None:
    """얹힌 박스를 내려놓을 벨트 위 자리. 놓을 때(`place_lead`초 뒤) 다른 박스가 오는 자리와 겹치지 않는 첫 후보.

    다른 박스는 지금 자리에서 벨트 속도로 흘러간다고 본다. 내린 박스는 벨트 방향으로 길게 놓는다.
    """
    from .geometry import rects_overlap  # noqa: PLC0415  여기서만 쓴다

    half = (box.size[0] / 2.0, box.size[1] / 2.0)
    shift = (velocity[0] * params.place_lead, velocity[1] * params.place_lead)
    for x, y in params.spots:
        clear = True
        for other in obs.boxes:
            if other.id == box.id:
                continue
            center = (other.position[0] + shift[0], other.position[1] + shift[1])
            if rects_overlap((x, y), half, 0.0, center, (other.size[0] / 2.0, other.size[1] / 2.0), other.yaw, params.margin):
                clear = False
                break
        if clear:
            return PlaceTarget((x, y), 0.0)
    return None


def run_singulator(
    cell: LineCell,
    params: SingulateParams,
    stop: Callable[[], bool],
    on_event: Callable[[dict], None] | None = None,
    policy: PushPolicy | None = None,
    busy: list[bool] | None = None,
) -> SingulateResult:
    """두 팔 라인의 Arm 1: 상류에서 박스를 한 줄로 떼어 놓는다. `stop()`이 참이 될 때까지 돈다.

    1. 다른 박스 위에 얹힌 박스(아랫면이 벨트보다 높다)를 집어, 놓을 때 비어 있을 벨트 위 자리에 내려놓는다.
       위의 박스를 내리면 아래 박스의 바코드 면도 드러나고, 두 박스가 따로 흘러가 Arm 2가 하나씩 다룬다.
    2. 나란히 붙어 오는 두 박스(둘레 사이가 `crowd_gap`보다 가깝다)는 하나를 집어 빈자리에 놓아 한 줄로 만든다.
       붙은 채로 Arm 2에 가면 손가락이 옆 박스에 걸려 집지 못한다.
    3. 집을 수 없는 박스(붙거나 기울었다)는 밀기 정책으로 민다.
    3. 할 일이 없으면 대기 자세에서 기다린다. 손이 `limit`보다 하류로 가는 일은 하지 않는다.
    `busy`를 주면 박스를 들고 있는 동안 `busy[0]`을 참으로 둔다(Arm 2가 그동안 끝내지 않게).
    """
    result = SingulateResult()
    clock = cell.clock
    started = clock.now()
    tried: dict[int, int] = {}
    pushed_on: dict[int, int] = {}
    busy = busy if busy is not None else [False]

    def log(kind: str, **data) -> None:
        event = {"t": round(clock.now() - started, 3), "kind": kind, "arm": "arm1", **data}
        result.events.append(event)
        if on_event is not None:
            on_event(event)

    def ahead(box: BoxObservation, delay: float, velocity) -> float:
        """집는 순간의 박스 자리(벨트 진행 방향)."""
        return box.position[0] + velocity[0] * (delay + 1.0)

    from .geometry import rects_overlap  # noqa: PLC0415  여기서만 쓴다

    def crowded(box: BoxObservation, boxes) -> bool:
        half = (box.size[0] / 2.0, box.size[1] / 2.0)
        return any(
            other.id != box.id and rects_overlap(box.position[:2], half, box.yaw, other.position[:2], (other.size[0] / 2.0, other.size[1] / 2.0), other.yaw, params.crowd_gap)
            for other in boxes
        )

    while not stop() and clock.now() - started < params.time_limit:
        obs = cell.perception.observe()
        velocity = cell.belt.velocity()
        near = [b for b in obs.boxes if params.window[0] <= b.position[0] <= params.window[1]]
        acted = False
        stacked = [b for b in downstream_first(near, velocity) if b.position[2] - b.size[2] / 2.0 >= params.stacked_gap]
        # 나란히 붙은 둘 가운데 상류의 것을 옮긴다(하류의 것은 그대로 흘러간다)
        side = [b for b in sorted(near, key=lambda b: b.position[0]) if b not in stacked and crowded(b, obs.boxes)]
        for box in stacked + side:
            if not box.graspable or tried.get(box.id, 0) >= params.max_attempts:
                continue
            target = free_spot(obs, box, velocity, params)
            if target is None:
                continue
            delay = cell.picker.pick_delay(box, obs.stamp, velocity, target)
            if delay is None or ahead(box, delay, velocity) > params.limit:
                continue
            tried[box.id] = tried.get(box.id, 0) + 1
            busy[0] = True
            begun = clock.now()
            try:
                outcome = cell.picker.pick_moving(box, obs.stamp, velocity, target)
            finally:
                busy[0] = False
            result.busy_time += clock.now() - begun
            if outcome.status == "placed":
                result.unstacked += 1
            else:
                result.unstack_failed += 1
            log("unstack" if box in stacked else "separate", box=box.id, status=outcome.status, detail=outcome.detail, to=target.center, duration=round(outcome.duration, 3))
            acted = True
            break
        if not acted and policy is not None and cell.pusher is not None:
            proposals = None
            for box in downstream_first([b for b in near if not b.graspable and b.reason in STUCK_REASONS], velocity):
                if proposals is None:
                    proposals = policy.propose(obs)
                cluster = {
                    o.id for o in obs.boxes
                    if (o.position[0] - box.position[0]) ** 2 + (o.position[1] - box.position[1]) ** 2 <= params.cluster_radius ** 2
                }
                action = next(
                    (
                        a for a in proposals
                        if a.target_id in cluster and pushed_on.get(a.target_id, 0) < params.max_pushes
                        and a.start[0] <= params.limit and cell.pusher.can_push_moving(a, obs.stamp, velocity)
                    ),
                    None,
                )
                if action is None:
                    continue
                begun = clock.now()
                outcome = cell.pusher.push_moving(action, obs.stamp, velocity)
                result.busy_time += clock.now() - begun
                result.pushes += 1
                pushed_on[action.target_id] = pushed_on.get(action.target_id, 0) + 1
                log("push", box=action.target_id, stuck=box.id, reason=box.reason, status=outcome.status, duration=round(outcome.duration, 3))
                acted = True
                break
        if not acted:
            cell.picker.rest()
            cell.picker.wait(params.idle_wait)
    cell.picker.rest()
    return result


def summarize(result: LineResult, fed: dict[int, float], fell: dict[int, float]) -> dict:
    """한 번 돌린 결과의 지표.

    `fed`는 박스가 벨트에 들어온 시각, `fell`은 벨트나 팔레트 밖으로 떨어진 시각이다(둘 다 시작한 뒤의 초).
    실제 장비에서는 벨트 입구와 끝의 감지 센서가 주는 값이다.

      placed            목적지 팔레트의 자리에 바르게 놓은 박스
      misplaced         놓았지만 자리에서 벗어난 박스
      missed            한 번도 집으려 하지 못하고 벨트 끝으로 나간 박스
      lost              집으려 했지만 끝내 놓지 못한 박스 (떨어뜨렸거나, 집기에 실패한 뒤 벨트 끝으로 나갔다)
      unread            끝내 바코드를 읽지 못해 예외 받침에 놓은 박스 (들어 보여도 읽히지 않았거나, 위로 보이는데도 읽히지 않았다)
      to_defect         파손을 찾아 불량 받침에 놓은 박스 (placed와 misplaced에 들어 있다)
      read_on_belt      벨트 위에서 읽혀 바로 놓은 박스 (놓기를 마친 것만. 읽기를 따지지 않으면 0)
      read_in_hand      집어서 들어 보여 읽힌 뒤 놓은 박스 (놓기를 마친 것만)
      read_on_plate     뒤집기 받침에서 굴려서 읽힌 뒤 놓은 박스 (놓기를 마친 것만)
      rolls             뒤집기 받침에서 굴린 횟수
      registered        찍어서 새로 등록한 상품 수 (상품 DB가 있을 때)
      unaccounted       위의 어디에도 들지 않는 박스 (끝났을 때 아직 벨트 위에 있었거나 행방을 모른다). 0이어야 정상이다
      throughput_per_hour   바르게 놓은 수를 걸린 시간으로 나눠 한 시간으로 환산한 값. 들어오는 양보다 클 수 없다
      cycle_time        집기 시작부터 놓고 손을 뗄 때까지의 평균 시간(성공한 것만. 대기 자세로 돌아가는 설정이면 돌아올 때까지)
      dwell_time        벨트에 들어와서 집기 시작할 때까지 기다린 평균 시간(성공한 것만)
    """
    records = result.records
    placed = [r for r in records.values() if r.outcome == PLACED]
    attempted = {i for i, r in records.items() if r.attempts > 0}
    done = {i for i, r in records.items() if r.outcome in (PLACED, MISPLACED, UNREAD)}
    sorted_out = [r for r in records.values() if r.outcome in (PLACED, MISPLACED)]
    missed = [i for i in fed if i in fell and i not in attempted]
    lost = [i for i in fed if i in attempted and i not in done]
    cycles = [r.finished_at - r.started_at for r in placed if r.started_at is not None and r.finished_at is not None]
    dwells = [r.started_at - fed[r.box_id] for r in placed if r.started_at is not None and r.box_id in fed]
    attempts = sum(r.attempts for r in records.values())
    hours = result.duration / 3600.0

    def mean(values: list[float]) -> float | None:
        return round(sum(values) / len(values), 3) if values else None

    return {
        "fed": len(fed),
        "placed": len(placed),
        "misplaced": result.count(MISPLACED),
        "missed": len(missed),
        "lost": len(lost),
        "unread": result.count(UNREAD),
        "read_on_belt": sum(r.read_by == "belt" for r in sorted_out),
        "read_in_hand": sum(r.read_by == "hand" for r in sorted_out),
        "read_on_plate": sum(r.read_by == "plate" for r in sorted_out),
        "rolls": sum(r.rolls for r in records.values()),
        "to_defect": sum(r.destination == DEFECT for r in sorted_out),
        "registered": sum(r.registered for r in records.values()),
        "unaccounted": len(fed) - len(done) - len(missed) - len(lost),
        "pick_attempts": attempts,
        "pick_failures": attempts - len(done),
        "pushes": result.pushes,
        "slow_ratio_of_time": round(result.slow_time / result.duration, 3) if result.duration > 0 else 0.0,
        "placed_ratio": round(len(placed) / len(fed), 4) if fed else None,
        "duration": round(result.duration, 2),
        "fed_per_hour": round(len(fed) / hours, 1) if hours > 0 else None,
        "throughput_per_hour": round(len(placed) / hours, 1) if hours > 0 else None,
        "cycle_time": mean(cycles),
        "dwell_time": mean(dwells),
        "max_position_error": max((r.position_error for r in placed if r.position_error is not None), default=None),
        "stop_reason": result.stop_reason,
    }

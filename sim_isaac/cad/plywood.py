"""12 mm 합판 팔 받침의 치수. CAD 패키지 없이 읽을 수 있다.

좌표는 출력용 받침(arms.arm)과 같다. 받침 로컬 X·Y, 바닥판 윗면이 Z0, 벨트는 -Y 쪽이다.
흰 팔 받침의 원점은 팔 축이고, 검은 팔 받침의 원점은 specs.ARM2_STAND_Y다.
"""

from dataclasses import dataclass
from math import cos, radians, sin

from . import specs

THICKNESS = 12.0
WALL_HEIGHT = specs.ARM_Z - THICKNESS
BOARD = (900.0, 600.0)
BELT_ON_BOARD = (450.0, 220.0)  # 바닥판 왼쪽 앞 모서리에서 벨트 가운데까지
SHEET = (2440.0, 1220.0)
KERF = 4.0
BATTEN = 20.0
ARM_HOLE_D = 5.0  # M4가 지나가는 구멍. 드릴날 하나로 끝내려고 두 팔에 같이 쓴다
EDGE_SCREW = (3.5, 35.0)  # 옆판끼리: 앞뒤 판 바깥에서 옆판 마구리로
FACE_SCREW = (3.5, 25.0)  # 옆판·윗판에서 각재로
EDGE_SCREW_Z = (30.0, 58.0, 86.0)
BRACKET = (25.0, 20.0, 2.0)  # ㄱ자 꺾쇠 다리 길이, 폭, 두께 (다리 길이의 상한으로 검사)
BRACKET_HOLE = 13.0  # 꺾인 모서리에서 구멍까지
BRACKET_BOLT = 25.0  # M4×25
M4_HEAD_H = 4.8  # 렌치볼트 머리 높이의 여유를 포함한 값
ARM_BOLT = {"white": 35.0, "black": 40.0}
WASHER_T, LOCK_NUT_H = 1.0, 5.0
SOCKET_D = specs.ARM_SOCKET_D


@dataclass(frozen=True)
class Block:
    """축에 나란한 직육면체. 합판 조각과 각재에 쓴다."""

    name: str
    x: tuple[float, float]
    y: tuple[float, float]
    z: tuple[float, float]

    @property
    def size(self):
        return tuple(high - low for low, high in (self.x, self.y, self.z))

    @property
    def center(self):
        return tuple((high + low) / 2 for low, high in (self.x, self.y, self.z))


@dataclass(frozen=True)
class Batten:
    """윗판 바로 아래 각재. side는 붙는 옆판, offset은 나사 자리의 각재 가운데에서 잰 거리."""

    block: Block
    side: str
    wall_screws: tuple[float, ...]
    top_screws: tuple[float, ...]

    @property
    def axis(self):
        return 0 if self.side in ("앞", "뒤") else 1

    @property
    def length(self):
        return self.block.size[self.axis]

    def top_points(self):
        cx, cy, _ = self.block.center
        return tuple((cx + d, cy) if self.axis == 0 else (cx, cy + d) for d in self.top_screws)


@dataclass(frozen=True)
class Stand:
    key: str
    name: str
    origin: tuple[float, float]  # 셀 좌표에서 로컬 원점
    box_x: tuple[float, float]  # 옆판 바깥면
    box_y: tuple[float, float]
    top_x: tuple[float, float]
    turntable: int  # 턴테이블이 있는 X 방향
    axis: tuple[float, float]  # 팔 회전축
    holes: tuple[tuple[float, float], ...]
    brackets: tuple[tuple[str, float], ...]  # 붙는 옆판, 옆판을 따라 잰 로컬 좌표
    battens: tuple[Batten, ...]

    @property
    def top(self):
        return Block("윗판", self.top_x, self.box_y, (WALL_HEIGHT, specs.ARM_Z))

    @property
    def walls(self):
        (x0, x1), (y0, y1), t, z = self.box_x, self.box_y, THICKNESS, (0.0, WALL_HEIGHT)
        return (Block("앞", self.box_x, (y0, y0 + t), z), Block("뒤", self.box_x, (y1 - t, y1), z),
                Block("왼쪽", (x0, x0 + t), (y0 + t, y1 - t), z),
                Block("오른쪽", (x1 - t, x1), (y0 + t, y1 - t), z))

    def wall(self, side):
        return next(wall for wall in self.walls if wall.name == side)

    def board_rect(self):
        """옆판 바깥 네모의 왼쪽·오른쪽·앞·뒤를 바닥판 왼쪽 앞 모서리에서 잰 거리."""
        ox, oy = (o + b for o, b in zip(self.origin, BELT_ON_BOARD))
        return (ox + self.box_x[0], ox + self.box_x[1], oy + self.box_y[0], oy + self.box_y[1])


def _batten(side, along, box_x, box_y, wall_screws, top_screws):
    t, b, z = THICKNESS, BATTEN, (WALL_HEIGHT - BATTEN, WALL_HEIGHT)
    if side in ("앞", "뒤"):
        y = (box_y[0] + t, box_y[0] + t + b) if side == "앞" else (box_y[1] - t - b, box_y[1] - t)
        block = Block(f"{side} 각재", along, y, z)
    else:
        x = (box_x[0] + t, box_x[0] + t + b) if side == "왼쪽" else (box_x[1] - t - b, box_x[1] - t)
        block = Block(f"{side} 각재", x, along, z)
    return Batten(block, side, wall_screws, top_screws)


_WHITE_R = sum(specs.ARM1_HOLE_RADII) / 2
_WHITE_X, _WHITE_Y = (-83.0, 43.0), (-82.0, 82.0)
_BLACK_X, _BLACK_Y = (-58.0, 58.0), (-55.0, 55.0)

# 흰 팔: 턴테이블 쪽 볼트 두 개는 옆판 바로 위에 오므로 옆판을 안으로 물리고 윗판만 내민다.
WHITE = Stand(
    "white", "흰 팔", (specs.ARM_AXES_X[0], specs.ARM_AXES_Y), _WHITE_X, _WHITE_Y, (-83.0, 72.0), 1, (0.0, 0.0),
    tuple((round(_WHITE_R * cos(radians(a)), 2), round(_WHITE_R * sin(radians(a)), 2)) for a in specs.ARM1_ARC_CENTERS),
    (("뒤", -40.0), ("뒤", 0.0), ("왼쪽", 14.0), ("왼쪽", 40.0)),
    (_batten("앞", (-42.0, 2.0), _WHITE_X, _WHITE_Y, (-14, 14), (-6, 6)),
     _batten("뒤", (-42.0, 2.0), _WHITE_X, _WHITE_Y, (-14, 14), (-6, 6)),
     _batten("왼쪽", (-40.0, 40.0), _WHITE_X, _WHITE_Y, (-28, 28), (-12, 12)),
     _batten("오른쪽", (-40.0, 40.0), _WHITE_X, _WHITE_Y, (-28, 28), (-12, 12))))
BLACK = Stand(
    "black", "검은 팔", (specs.ARM_AXES_X[1], specs.ARM2_STAND_Y), _BLACK_X, _BLACK_Y, _BLACK_X, -1,
    (0.0, specs.ARM2_BASE_Y_OFFSET - specs.ARM2_BASE_AXIS_X), specs.ARM2_MOUNT_HOLES,
    (("앞", 0.0), ("뒤", 0.0), ("오른쪽", -22.0), ("오른쪽", 22.0)),
    (_batten("앞", (-18.0, 18.0), _BLACK_X, _BLACK_Y, (-9, 9), (0,)),
     _batten("뒤", (-18.0, 18.0), _BLACK_X, _BLACK_Y, (-9, 9), (0,)),
     _batten("왼쪽", (-25.0, 25.0), _BLACK_X, _BLACK_Y, (-16, 16), (-6, 6)),
     _batten("오른쪽", (-25.0, 25.0), _BLACK_X, _BLACK_Y, (-16, 16), (-6, 6))))
STANDS = (WHITE, BLACK)


@dataclass(frozen=True)
class Cut:
    mark: str
    name: str
    width: float
    depth: float
    qty: int
    note: str = ""


def cut_list():
    rows = [Cut("A", "바닥판", *BOARD, 1)]
    for mark, stand in zip(("B", "C"), STANDS):
        top, front, side = stand.top.size, stand.wall("앞").size, stand.wall("왼쪽").size
        rows += [Cut(f"{mark}1", f"{stand.name} 윗판", top[0], top[1], 1),
                 Cut(f"{mark}2", f"{stand.name} 앞·뒤 옆판", front[0], front[2], 2, "높이 113"),
                 Cut(f"{mark}3", f"{stand.name} 왼쪽·오른쪽 옆판", side[1], side[2], 2, "높이 113")]
    return tuple(rows)


def batten_list():
    """(길이, 개수) 목록. 긴 것부터."""
    lengths = [batten.length for stand in STANDS for batten in stand.battens]
    return tuple((length, lengths.count(length)) for length in sorted(set(lengths), reverse=True))


def sheet_layout():
    """원장 왼쪽 아래에서 잰 (조각 기호, x, y, 가로, 세로). 원장의 긴 변이 X다."""
    cuts = {cut.mark: cut for cut in cut_list()}
    placed = [("A", 0.0, 0.0, *BOARD)]
    y = BOARD[1] + KERF
    # 높이 113 mm 띠 두 줄을 같은 톱 설정으로 켠 다음 길이만 자른다.
    for marks in (("B3", "B3", "B2", "B2"), ("C2", "C2", "C3", "C3")):
        x = 0.0
        for mark in marks:
            placed.append((mark, x, y, cuts[mark].width, cuts[mark].depth))
            x += cuts[mark].width + KERF
        y += WALL_HEIGHT + KERF
    x = 0.0
    for mark in ("B1", "C1"):
        placed.append((mark, x, y, cuts[mark].width, cuts[mark].depth))
        x += cuts[mark].width + KERF
    return tuple(placed)


def screw_counts():
    """(옆판끼리 나사, 각재 나사) 필요 개수."""
    edge = sum(4 * len(EDGE_SCREW_Z) for _ in STANDS)
    face = sum(len(b.wall_screws) + len(b.top_screws) for s in STANDS for b in s.battens)
    return edge, face


def collision_envelope(stand: Stand) -> tuple[Block, ...]:
    """팔이 피할 외곽 상자. 나사 머리는 묻고, 안쪽 각재와 체결부는 몸통 안에 있다."""
    blocks = [Block("몸통", stand.box_x, stand.box_y, (0.0, WALL_HEIGHT)), stand.top]
    leg, width, thick = BRACKET
    for i, (side, along) in enumerate(stand.brackets, 1):
        axis = 0 if side in ("왼쪽", "오른쪽") else 1
        sign = -1 if side in ("왼쪽", "앞") else 1
        edge = (stand.box_x, stand.box_y)[axis][sign > 0]
        along_bounds = (along - width / 2, along + width / 2)
        for part, reach, height in (("바닥", leg, thick + M4_HEAD_H), ("벽", thick + M4_HEAD_H, leg)):
            across = tuple(sorted((edge, edge + sign * reach)))
            x, y = (across, along_bounds) if axis == 0 else (along_bounds, across)
            blocks.append(Block(f"꺾쇠{i} {part}", x, y, (0.0, height)))
    if stand.key == "white":
        # 흰 팔의 귀 위에는 와셔와 렌치볼트 머리가 있다. 검은 팔은 접시머리가 바닥판에 묻힌다.
        # 내민 윗판 아래에는 턴테이블 쪽 두 볼트의 끝과 너트가 노출된다.
        washer_r = specs.ARM_WASHER_D / 2
        bolt_seat = specs.ARM_Z + specs.ARM1_EAR_THICKNESS + WASHER_T
        for i, (x, y) in enumerate(stand.holes, 1):
            bx, by = (x - washer_r, x + washer_r), (y - washer_r, y + washer_r)
            blocks.append(Block(f"귀 위 볼트{i}", bx, by, (specs.ARM_Z, bolt_seat + M4_HEAD_H)))
            if x + washer_r > stand.box_x[1]:
                bottom = min(bolt_seat - ARM_BOLT[stand.key], WALL_HEIGHT - WASHER_T - LOCK_NUT_H)
                blocks.append(Block(f"윗판 아래 볼트{i}", bx, by, (bottom, WALL_HEIGHT)))
    return tuple(Block(b.name, tuple(x + stand.origin[0] for x in b.x),
                       tuple(y + stand.origin[1] for y in b.y), b.z) for b in blocks)

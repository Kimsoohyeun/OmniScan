"""합판 받침의 실제 크기 도면, 재단표, 벌려 놓은 조립 그림.

실행: python -m sim_isaac.cad.plywood_drawings <출력 폴더>
"""

from math import cos, radians, sin
from pathlib import Path
import sys

from . import specs
from .plywood import (ARM_HOLE_D, BATTEN, BELT_ON_BOARD, BLACK, BOARD, BRACKET, BRACKET_HOLE, EDGE_SCREW_Z, KERF,
                      SHEET, STANDS, THICKNESS, WALL_HEIGHT, WHITE, Block, batten_list, cut_list, screw_counts,
                      sheet_layout)
from .plywood_loads import GRID_FEET, bracket_points, stand_feet

A4 = (210.0, 297.0)
# 외곽선·구멍·자는 저마다 한 가지 색만 쓴다. 시험이 이 색으로 위치를 잰다.
OUTLINE, HOLE, RULER = "#c00020", "#0050c0", "#007040"
INK, SOFT, WOOD = "#1a1a1a", "#8a8a8a", "#e9d3a8"
# 실제 크기 쪽에서 로컬 원점이 종이 왼쪽 아래 모서리로부터 놓이는 자리
TOP_ORIGIN = {"white": (121.0, 166.0), "black": (112.0, 171.0)}
TEMPLATES, CUT_LIST, ASSEMBLY = "arm_stand_templates_A4.pdf", "cut_list", "assembly.png"


def _font():
    from matplotlib import font_manager

    for name in ("NotoSansCJK-Regular.ttc", "NotoSansCJK-Bold.ttc"):
        path = Path("/usr/share/fonts/opentype/noto") / name
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
    return ["Noto Sans CJK KR", "Noto Sans CJK JP", "DejaVu Sans"]


def _page(size=A4):
    """단위가 mm인 종이 한 장. 축 좌표가 곧 종이 왼쪽 아래에서 잰 거리다."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.family": _font(), "axes.unicode_minus": False})
    figure = plt.figure(figsize=tuple(v / 25.4 for v in size))
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, size[0]), ylim=(0, size[1]))
    axes.axis("off")
    return figure, axes


def _text(axes, x, y, text, size=9, color=INK, ha="center", va="center", **options):
    axes.text(x, y, text, fontsize=size, color=color, ha=ha, va=va, **options)


def _rect(axes, x, y, width, height, edge=SOFT, face="none", lw=0.5, style="-", z=2):
    from matplotlib.patches import Rectangle

    axes.add_patch(Rectangle((x, y), width, height, edgecolor=edge, facecolor=face, lw=lw, ls=style, zorder=z))


def _circle(axes, x, y, diameter, edge=SOFT, face="none", lw=0.5, style="-", z=3):
    from matplotlib.patches import Circle

    axes.add_patch(Circle((x, y), diameter / 2, edgecolor=edge, facecolor=face, lw=lw, ls=style, zorder=z))


def _line(axes, points, color=SOFT, lw=0.5, style="-", z=2):
    axes.plot(*zip(*points), color=color, lw=lw, ls=style, zorder=z, solid_capstyle="butt")


def _arrow(axes, start, end, color=INK, lw=1.2, style="-|>"):
    axes.annotate("", end, start, arrowprops={"arrowstyle": style, "color": color, "lw": lw, "shrinkA": 0, "shrinkB": 0})


def _ruler(axes, x, y, vertical=False):
    def at(along, across):
        return (x - across, y + along) if vertical else (x + along, y + across)

    _line(axes, [at(0, 0), at(100, 0)], RULER, 0.7)
    for mm in range(0, 101, 5):
        _line(axes, [at(mm, 0), at(mm, 4 if mm % 50 == 0 else 2.5 if mm % 10 == 0 else 1.5)], RULER, 0.4)
    for mm in (0, 50, 100):
        _text(axes, *at(mm, 6.5), str(mm), 7, INK, rotation=90 if vertical else 0)


def _header(axes, title, full_size=True):
    _text(axes, 105, 285, title, 15, weight="bold")
    if full_size:
        _text(axes, 105, 276, "100% 크기로 인쇄 (‘실제 크기’, 용지 맞춤 끄기)", 13, OUTLINE_TEXT, weight="bold")
        _text(axes, 105, 269, "인쇄한 뒤 가로·세로 자 두 개가 모두 100 mm인지 진짜 자로 먼저 잽니다. 다르면 쓰지 않습니다.", 8)


OUTLINE_TEXT = "#a05000"


def _hole(axes, x, y, diameter, arm=7, color=HOLE):
    _circle(axes, x, y, diameter, color, lw=0.6, z=5)
    _line(axes, [(x - arm, y), (x + arm, y)], color, 0.3, z=5)
    _line(axes, [(x, y - arm), (x, y + arm)], color, 0.3, z=5)


def _white_base(axes, ox, oy):
    _circle(axes, ox, oy, 100, SOFT, lw=0.7)
    half, tip = specs.ARM1_EAR_WIDTH / 2, specs.ARM1_EAR_TIP_RADIUS - specs.ARM1_EAR_WIDTH / 2
    for degree in specs.ARM1_ARC_CENTERS:
        c, s = cos(radians(degree)), sin(radians(degree))
        start = (50**2 - half**2) ** 0.5
        local = [(start, -half), (tip, -half)]
        local += [(tip + half * cos(radians(a)), half * sin(radians(a))) for a in range(-90, 91, 6)]
        local += [(tip, half), (start, half)]
        _line(axes, [(ox + c * u - s * v, oy + s * u + c * v) for u, v in local], SOFT, 0.7)


def _black_base(axes, ox, oy):
    (x0, y0), (x1, y1) = specs.ARM2_BASE_BOUNDS
    _rect(axes, ox + x0, oy + y0, x1 - x0, y1 - y0, SOFT, lw=0.7)


def _top_page(stand):
    figure, axes = _page()
    ox, oy = TOP_ORIGIN[stand.key]
    top = stand.top
    _header(axes, f"{stand.name} 윗판 {top.size[0]:g} × {top.size[1]:g} mm (위에서 본 모습)")
    for wall in stand.walls:
        _rect(axes, ox + wall.x[0], oy + wall.y[0], wall.size[0], wall.size[1], "#b8b8b8", lw=0.4, style=(0, (4, 3)))
    for batten in stand.battens:
        block = batten.block
        _rect(axes, ox + block.x[0], oy + block.y[0], block.size[0], block.size[1], "#d0b070", "#fbf4e4", 0.4, z=1)
        for x, y in batten.top_points():
            _line(axes, [(ox + x - 1.6, oy + y - 1.6), (ox + x + 1.6, oy + y + 1.6)], "#a07020", 0.9)
            _line(axes, [(ox + x - 1.6, oy + y + 1.6), (ox + x + 1.6, oy + y - 1.6)], "#a07020", 0.9)
    (_white_base if stand is WHITE else _black_base)(axes, ox, oy)
    ax, ay = ox + stand.axis[0], oy + stand.axis[1]
    _line(axes, [(ax, oy + top.y[0]), (ax, oy + top.y[1])], INK, 0.3, (0, (8, 3, 1, 3)))
    _line(axes, [(ox + top.x[0], ay), (ox + top.x[1], ay)], INK, 0.3, (0, (8, 3, 1, 3)))
    _circle(axes, ax, ay, 3, INK, INK)
    _text(axes, ax + 3, ay + 4, "팔 회전축", 8, ha="left")
    for x, y in stand.holes:
        _hole(axes, ox + x, oy + y, ARM_HOLE_D)
    hx, hy = stand.holes[0]
    _text(axes, ox + hx - 5, oy + hy + 9, f"구멍 4개 지름 {ARM_HOLE_D:g}", 7, ha="right",
          bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=8)
    _rect(axes, ox + top.x[0], oy + top.y[0], top.size[0], top.size[1], OUTLINE, lw=0.8, z=6)
    # 방향
    front = oy + top.y[0]
    middle = ox + sum(top.x) / 2
    _arrow(axes, (middle, front - 3), (middle, front - 15), lw=2.2)
    _text(axes, middle + 5, front - 9, "앞 = 벨트 쪽", 12, ha="left", weight="bold")
    side = ox + (top.x[1] + 7 if stand.turntable > 0 else top.x[0] - 7)
    _text(axes, side, oy + 40, "턴테이블 쪽 (여기에는 꺾쇠를 달지 않음)", 9, OUTLINE_TEXT, rotation=90, weight="bold")
    _ruler(axes, 18, oy - 50, vertical=True)
    _ruler(axes, 55, 42)
    note = ("팔을 이 종이 위에 올려 귀 4개가 회색 선에 겹치게 맞추고, 실제 팔 구멍을 연필로 다시 표시합니다.\n"
            "마주 보는 구멍 중심 간격: 도면 155 mm. 실제 팔이 152~158 mm이면 표시한 자리에 뚫습니다."
            if stand is WHITE else
            "팔 바닥을 회색 네모에 맞춰 올리고, 실제 팔 구멍을 연필로 다시 표시합니다.\n"
            "구멍 중심 간격: 뒤 두 개 63.5 mm, 앞 두 개 55.6 mm, 앞줄과 뒷줄 사이 69.8 mm.")
    _text(axes, 105, 26, note, 8.5, linespacing=1.6)
    _text(axes, 105, 13, "빨간 선 = 윗판 외곽   파란 원 = 팔 볼트 구멍   갈색 X = 윗판을 각재에 고정하는 나사 자리   점선 = 아래 옆판", 7.5, SOFT)
    return figure


def wall_drawings(stand):
    """(제목, 가로, 관통 구멍 [(가로 위치, 높이)], 각재 (시작, 끝), 꺾쇠 가운데들). 바깥에서 본 모습이다."""
    battens = {b.side: b for b in stand.battens}
    brackets = {}
    for side, along in stand.brackets:
        brackets.setdefault(side, []).append(along)
    front, width = battens["앞"], stand.wall("앞").size[0]
    screw_z = WALL_HEIGHT - BATTEN / 2
    x0 = stand.box_x[0]
    holes = [(x, z) for x in (THICKNESS / 2, width - THICKNESS / 2) for z in EDGE_SCREW_Z]
    holes += [(front.block.center[0] + d - x0, screw_z) for d in front.wall_screws]
    # 앞·뒤 판은 좌우 대칭이라 한 장의 도면을 같이 쓴다.
    rows = [("앞·뒤 옆판 (2장 같음)", width, holes, tuple(v - x0 for v in front.block.x),
             [a - x0 for a in brackets["뒤"]])]
    side = "왼쪽" if stand.turntable > 0 else "오른쪽"
    batten, depth = battens[side], stand.wall(side).size[1]
    y0 = stand.box_y[0] + THICKNESS
    # 왼쪽 판을 바깥에서 보면 오른손 쪽이 벨트(-Y)다.
    flip = (lambda y: depth - (y - y0)) if side == "왼쪽" else (lambda y: y - y0)
    rows.append(("왼쪽·오른쪽 옆판 (2장 같음)", depth,
                 [(flip(batten.block.center[1] + d), screw_z) for d in batten.wall_screws],
                 tuple(sorted(flip(v) for v in batten.block.y)), [flip(a) for a in brackets[side]]))
    return rows


WALL_Y = (142.0, 18.0)


def _wall_page(stand):
    figure, axes = _page()
    _header(axes, f"{stand.name} 옆판 구멍 자리 (바깥에서 본 모습)")
    for (title, width, holes, batten, brackets), y in zip(wall_drawings(stand), WALL_Y):
        x = (A4[0] - width) / 2
        _rect(axes, x + batten[0], y + WALL_HEIGHT - BATTEN, batten[1] - batten[0], BATTEN, "#d0b070", "#fbf4e4", 0.4)
        for hx, hz in holes:
            _hole(axes, x + hx, y + hz, 3.5, 4)
        for along in brackets:
            _rect(axes, x + along - BRACKET[1] / 2, y, BRACKET[1], BRACKET[0], "#606060", "#f0f0f0", 0.5, (0, (3, 2)))
            _circle(axes, x + along, y + BRACKET_HOLE, ARM_HOLE_D, "#606060")
        _rect(axes, x, y, width, WALL_HEIGHT, OUTLINE, lw=0.8, z=6)
        first = title.startswith("앞")
        if stand is WHITE:
            where = "꺾쇠는 뒤판 바깥에만" if first else "꺾쇠는 왼쪽(트레이 쪽) 판에만. 이 그림의 오른쪽이 벨트 쪽"
        else:
            where = "꺾쇠는 앞판과 뒤판 모두" if first else "꺾쇠는 오른쪽(트레이 쪽) 판에만"
        _text(axes, 105, y + WALL_HEIGHT + 4, f"{title}  {width:g} × {WALL_HEIGHT:g} mm", 10, weight="bold")
        _text(axes, 105, y + 48, where, 8.5, OUTLINE_TEXT)
        _text(axes, x + sum(batten) / 2, y + WALL_HEIGHT - BATTEN - 4, "안쪽 각재 자리", 7, "#a07020")
        _text(axes, 105, y + 40, "회색 점선 = 꺾쇠 자리. 구멍은 산 꺾쇠를 대고 옮겨 그림", 7, SOFT)
    _ruler(axes, 18, 150, vertical=True)
    _ruler(axes, 55, 5)
    _text(axes, 105, 264.5, "파란 원: 지름 3.5 mm 관통 구멍. 그림의 위가 윗판 쪽입니다.", 8)
    return figure


BOARD_SCALE = 6.0


def _board_page():
    figure, axes = _page()
    _header(axes, "바닥판에 받침을 놓을 자리", full_size=False)
    _text(axes, 105, 276, "이 쪽만 6분의 1로 줄인 그림입니다. 그림을 재지 말고 숫자대로 바닥판에 자로 그립니다.", 10, OUTLINE_TEXT, weight="bold")
    left, bottom = 30.0, 128.0

    def at(x, y):
        return left + x / BOARD_SCALE, bottom + y / BOARD_SCALE

    def rect(x0, x1, y0, y1, **options):
        _rect(axes, *at(x0, y0), (x1 - x0) / BOARD_SCALE, (y1 - y0) / BOARD_SCALE, **options)

    rect(0, BOARD[0], 0, BOARD[1], edge=INK, face="#fbf6ea", lw=1.0)
    bx, by = BELT_ON_BOARD
    half = specs.FRAME_LENGTH / 2
    rect(bx - half, bx + half, by - 50, by + 50, edge=SOFT, face="#e8e8e8")
    _line(axes, [at(bx - half - 30, by), at(bx + half + 30, by)], SOFT, 0.5, (0, (8, 3, 1, 3)))
    _text(axes, *at(bx, by - 25), "벨트", 9)
    _circle(axes, *at(bx, by), 1.6, INK, INK)
    _text(axes, *at(bx + 8, by + 18), "벨트 가운데", 7, ha="left")
    _circle(axes, *at(bx, by + specs.TABLE_CENTER_Y), 120 / BOARD_SCALE, SOFT, "#e8e8e8")
    _text(axes, *at(bx, by + specs.TABLE_CENTER_Y), "턴테이블", 7)
    for x, y in GRID_FEET + stand_feet(WHITE) + stand_feet(BLACK):
        _circle(axes, *at(x, y), 20 / BOARD_SCALE, "#7090b0", "#dbe7f3", 0.4, z=4)
    for stand in STANDS:
        x0, x1, y0, y1 = stand.board_rect()
        rect(x0, x1, y0, y1, edge=OUTLINE, face="none", lw=1.4, z=5)
        _text(axes, *at((x0 + x1) / 2, (y0 + y1) / 2 + 12), stand.name, 9, weight="bold")
        _text(axes, *at((x0 + x1) / 2, (y0 + y1) / 2 - 16), f"{x1 - x0:g}×{y1 - y0:g}", 7)
        for x, y in bracket_points(stand):
            px, py = x + stand.origin[0] + bx, y + stand.origin[1] + by
            _circle(axes, *at(px, py), 1.4, HOLE, HOLE, z=6)
    white, black = WHITE.board_rect(), BLACK.board_rect()
    for row, (label, values) in enumerate((("흰 팔", white), ("검은 팔", black))):
        y = 660 + row * 45
        for value in values[:2]:
            _line(axes, [at(value, values[3]), at(value, y + 5)], SOFT, 0.3)
            _text(axes, *at(value, y + 16), f"{value:g}", 9, OUTLINE_TEXT, weight="bold")
        _line(axes, [at(0, y), at(values[1], y)], SOFT, 0.4)
        _text(axes, *at(6, y + 16), f"{label}: 왼쪽 끝에서", 7, ha="left")
    for row, (label, values) in enumerate((("흰 팔", white), ("검은 팔", black))):
        x = -30 if row == 0 else 930
        for value in values[2:]:
            edge = values[0] if row == 0 else values[1]
            _line(axes, [at(x, value), at(edge, value)], SOFT, 0.3)
            _text(axes, *at(x - 40 if row == 0 else x + 45, value), f"{value:.4g}", 9, OUTLINE_TEXT, weight="bold")
        _text(axes, *at(x - 40 if row == 0 else x + 45, sum(values[2:]) / 2), f"{label}:\n앞 끝에서", 7)
    _text(axes, *at(BOARD[0] / 2, -18), "앞 (사람이 서는 쪽)  900 mm", 9, weight="bold")
    rows = [("", "왼쪽 끝에서 (mm)", "앞 끝에서 (mm)"),
            ("벨트 가운데", f"{bx:g}", f"{by:g}"),
            ("흰 팔 받침 옆판 바깥", f"{white[0]:g} ~ {white[1]:g}", f"{white[2]:g} ~ {white[3]:g}"),
            ("검은 팔 받침 옆판 바깥", f"{black[0]:g} ~ {black[1]:g}", f"{black[2]:.1f} ~ {black[3]:.1f}"),
            ("흰 팔 회전축", f"{bx + WHITE.origin[0]:g}", f"{by + WHITE.origin[1]:g}"),
            ("검은 팔 회전축", f"{bx + BLACK.origin[0]:g}", f"{by + BLACK.origin[1] + BLACK.axis[1]:g}")]
    for index, row in enumerate(rows):
        y = 100 - index * 7.5
        for x, value in zip((52, 110, 160), row):
            _text(axes, x, y, value, 10, weight="bold" if index == 0 else "normal")
        _line(axes, [(20, y - 3.7), (190, y - 3.7)], "#d0d0d0", 0.4)
    _text(axes, 105, 40, "파란 점 = 꺾쇠 볼트(T너트) 8곳. 받침을 제자리에 놓고 실제 꺾쇠 구멍을 옮겨 그린 뒤 뚫습니다.\n"
          "연한 파란 원 = 고무발. 바둑판 9개에 더해 받침 옆판 귀퉁이 아래마다 1개씩, 모두 17개.\n"
          "흰 팔 윗판은 옆판보다 턴테이블 쪽으로 29 mm 더 나옵니다. 위 숫자는 윗판이 아니라 옆판 기준입니다.", 8.5, linespacing=1.8)
    return figure


def _cut_page():
    figure, axes = _page((A4[1], A4[0]))
    _text(axes, 148.5, 200, "합판 재단 요청서", 18, weight="bold")
    _text(axes, 148.5, 191, "두께 12 mm 자작합판 (없으면 휘지 않은 12 mm 내수합판) · 모든 변 직각 · 단위 mm", 10.5)
    _rect(axes, 10, 163, 277, 21, OUTLINE_TEXT, "#fff4e0", 1.4)
    _text(axes, 148.5, 177.5, "높이 113인 옆판 8장(B2·B3·C2·C3)은 높이가 서로 똑같아야 합니다", 13.5, OUTLINE_TEXT, weight="bold")
    _text(axes, 148.5, 168.5, "톱 폭을 113에 한 번 맞춘 채로 띠를 먼저 다 켜고, 그다음 길이로 잘라 주세요. 8장끼리 차이 0.3 이내.", 10)
    columns = (20, 60, 104, 132)
    for x, title in zip(columns, ("기호", "이름", "가로 × 세로", "장수")):
        _text(axes, x, 154, title, 10, weight="bold")
    _line(axes, [(10, 149.5), (142, 149.5)], INK, 0.8)
    for index, cut in enumerate(cut_list()):
        y = 143.5 - index * 10
        for x, value in zip(columns, (cut.mark, cut.name, f"{cut.width:g} × {cut.depth:g}", f"{cut.qty}장")):
            _text(axes, x, y, value, 11 if x != 60 else 9, weight="bold" if x == 104 else "normal")
        _line(axes, [(10, y - 5), (142, y - 5)], "#d0d0d0", 0.4)
    notes = ("치수 허용차: 바닥판 ±1, 나머지 ±0.5",
             "직각: 대각선 두 개의 차이 0.5 이내 (바닥판은 2 이내)",
             "나뭇결: 바닥판만 긴 변(900) 방향. 나머지는 상관없음",
             "구멍은 뚫지 않습니다. 모서리 가루만 털어 주세요",
             "실제 합판 두께를 재서 알려 주세요 (11.5~12.5면 사용 가능)")
    for index, note in enumerate(notes):
        _text(axes, 11, 66 - index * 8, f"· {note}", 9.5, ha="left")
    scale, left, bottom = 1 / 9.6, 158.0, 20.0
    # 원장에서 필요한 절반만 그린다.
    shown = SHEET[1]
    _rect(axes, left, bottom, shown * scale, SHEET[1] * scale, INK, "#fbf6ea", 0.9)
    for mark, x, y, width, height in sheet_layout():
        _rect(axes, left + x * scale, bottom + y * scale, width * scale, height * scale, INK, WOOD, 0.6)
        small = min(width, height) < 200
        _text(axes, left + (x + width / 2) * scale, bottom + (y + height / 2) * scale,
              f"{mark}\n{width:g}×{height:g}", 5.6 if small else 13, linespacing=1.15)
    _text(axes, left + shown * scale / 2, bottom + shown * scale + 4,
          f"배치 예: 1220 × 2440 원장의 절반(1220 × 1220) 안에 모두 들어감. 톱날 {KERF:g} mm 포함", 8.5)
    _text(axes, left + shown * scale - 14, bottom + 55, "남는 자리", 8, SOFT, rotation=90)
    _text(axes, left + 51, bottom - 5, "나뭇결 방향 (원장의 긴 변)  →", 8.5)
    return figure


# ---------------------------------------------------------------- 조립 그림
class _Iso:
    """등각 투영. view는 보는 사람이 서 있는 X·Y 방향의 부호다."""

    def __init__(self, axes, view):
        self.axes, self.view = axes, view
        self.blocks = []

    def at(self, x, y, z):
        sx, sy = self.view
        return (y * sx - x * sy) * cos(radians(30)), z - (x * sx + y * sy) * 0.5

    def add(self, block, move=(0, 0, 0), color=WOOD, marks=()):
        moved = Block(block.name, *(tuple(v + d for v in span) for span, d in zip((block.x, block.y, block.z), move)))
        self.blocks.append((moved, color, marks))
        return moved

    def _behind(self, a, b):
        sx, sy = self.view
        ahead = back = False
        for (a0, a1), (b0, b1), sign in ((a.x, b.x, sx), (a.y, b.y, sy), (a.z, b.z, 1)):
            if sign < 0:
                a0, a1, b0, b1 = -a1, -a0, -b1, -b0
            back |= a1 <= b0 + 1e-6
            ahead |= b1 <= a0 + 1e-6
        return back and not ahead

    def draw(self):
        from matplotlib.colors import to_rgb
        from matplotlib.patches import Polygon

        left = list(self.blocks)
        while left:
            index = next((i for i, item in enumerate(left)
                          if not any(self._behind(other[0], item[0]) for other in left if other is not item)), 0)
            block, color, marks = left.pop(index)
            (x0, x1), (y0, y1), (z0, z1) = block.x, block.y, block.z
            fx = x1 if self.view[0] > 0 else x0
            fy = y1 if self.view[1] > 0 else y0
            faces = (([(fx, y0, z0), (fx, y1, z0), (fx, y1, z1), (fx, y0, z1)], 0.78),
                     ([(x0, fy, z0), (x1, fy, z0), (x1, fy, z1), (x0, fy, z1)], 0.9),
                     ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], 1.06))
            for corners, tone in faces:
                self.axes.add_patch(Polygon([self.at(*p) for p in corners], closed=True, edgecolor="#4a3c20", lw=0.7,
                                            facecolor=tuple(min(1, c * tone) for c in to_rgb(color))))
            for kind, a, b, diameter in marks:
                r = diameter / 2
                ring = [(cos(radians(t)) * r, sin(radians(t)) * r) for t in range(0, 360, 10)]
                points = {"top": [(a + u, b + v, z1) for u, v in ring], "x": [(fx, a + u, b + v) for u, v in ring],
                          "y": [(a + u, fy, b + v) for u, v in ring]}[kind]
                self.axes.add_patch(Polygon([self.at(*p) for p in points], closed=True, facecolor="#3a3a3a", lw=0))


def _assembly_figure(stand):
    figure, axes = _page((240, 250))
    # 꺾쇠를 다는 면이 보이는 쪽에서 그린다.
    view = (-1, 1) if stand is WHITE else (1, -1)
    iso = _Iso(axes, view)
    out = 62
    shift = {"앞": (0, -out, 0), "뒤": (0, out, 0), "왼쪽": (-out, 0, 0), "오른쪽": (out, 0, 0)}
    lift = 105
    marks = [("top", x, y, ARM_HOLE_D + 1) for x, y in stand.holes]
    marks += [("top", *point, 3.5) for batten in stand.battens for point in batten.top_points()]
    top = iso.add(stand.top, (0, 0, lift), marks=marks)
    placed = {}
    for wall in stand.walls:
        dots = []
        batten = next(b for b in stand.battens if b.side == wall.name)
        kind, center = ("y", batten.block.center[0]) if batten.axis == 0 else ("x", batten.block.center[1])
        dots += [(kind, center + d, WALL_HEIGHT - BATTEN / 2, 3.5) for d in batten.wall_screws]
        if batten.axis == 0:
            dots += [(kind, x, z, 3.5) for x in (stand.box_x[0] + 6, stand.box_x[1] - 6) for z in EDGE_SCREW_Z]
        dots += [(kind, along, BRACKET_HOLE, 5) for side, along in stand.brackets if side == wall.name]
        placed[wall.name] = iso.add(wall, shift[wall.name], marks=dots)
    battens = {b.side: iso.add(b.block, tuple(v * 0.45 for v in shift[b.side]), "#d9a65a") for b in stand.battens}
    leg, width, t = BRACKET
    brackets = []
    for side, along in stand.brackets:
        gap = tuple(v * 1.0 + (45 if v > 0 else -45 if v < 0 else 0) for v in shift[side])
        sign = 1 if side in ("오른쪽", "뒤") else -1
        axis_x = side in ("왼쪽", "오른쪽")
        edge = (stand.box_x if axis_x else stand.box_y)[sign > 0]

        def span(a, b):
            return tuple(sorted((edge + sign * a, edge + sign * b)))

        across = (along - width / 2, along + width / 2)
        for name, reach, z in (("다리", (0, leg), (0, t)), ("벽", (0, t), (t, leg))):
            block = Block(name, span(*reach), across, z) if axis_x else Block(name, across, span(*reach), z)
            mark = ("top", *((edge + sign * BRACKET_HOLE + gap[0], along) if axis_x
                             else (along, edge + sign * BRACKET_HOLE + gap[1])), 5) if name == "다리" else (
                                 "x" if axis_x else "y", along, BRACKET_HOLE, 5)
            brackets.append(iso.add(block, gap, "#aeb8c2", [mark]))
    iso.draw()
    points = [iso.at(x, y, z) for block, _, _ in iso.blocks for x in block.x for y in block.y for z in block.z]
    xs, ys = zip(*points)
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    # 가로 여백에 이름을 적는다. 축척은 두 그림이 같다.
    half = 245
    axes.set(xlim=(cx - half, cx + half), ylim=(cy - half * 250 / 240, cy + half * 250 / 240))

    def label(block, text, dx, dy, corner=None):
        point = corner or block.center
        x, y = iso.at(*point)
        axes.annotate(text, (x, y), (cx + dx, cy + dy), fontsize=11, ha="center", va="center", zorder=9,
                      arrowprops={"arrowstyle": "-", "color": "#333333", "lw": 0.8, "shrinkA": 2, "shrinkB": 0},
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})

    names = {cut.name: f"{cut.mark}  {cut.width:g}×{cut.depth:g}" for cut in cut_list()}
    label(top, f"윗판 {names[f'{stand.name} 윗판']}", 0, 226, (top.x[0] + 20, sum(top.y) / 2, top.z[1]) if stand is BLACK else (sum(top.x) / 2, top.y[0] + 20, top.z[1]))
    fb, lr = names[f"{stand.name} 앞·뒤 옆판"], names[f"{stand.name} 왼쪽·오른쪽 옆판"]
    places = {"앞": (165, 95), "뒤": (-150, -120), "왼쪽": (165, -135), "오른쪽": (-165, 95)}
    if stand is BLACK:
        places = {"앞": (-150, -130), "뒤": (165, 100), "왼쪽": (-165, 100), "오른쪽": (170, -120)}
    where = {"앞": "앞판(벨트 쪽)", "뒤": "뒤판", "왼쪽": "왼쪽 판", "오른쪽": "오른쪽 판"}
    for side, block in placed.items():
        face = list(block.center)
        k = 1 if side in ("앞", "뒤") else 0
        visible = (side in ("뒤", "왼쪽")) if stand is WHITE else (side in ("앞", "오른쪽"))
        if visible:
            face[k] = (block.x, block.y)[k][view[k] > 0]
        else:
            face[2] = block.z[1]
        note = "\n(턴테이블 쪽)" if (side == "오른쪽") == (stand.turntable > 0) and side in ("왼쪽", "오른쪽") else ""
        label(block, f"{where[side]} {fb if k else lr}{note}", *places[side], tuple(face))
    first = battens["왼쪽" if stand is WHITE else "오른쪽"]
    label(first, "안쪽 각재 20×20, 4개", 178, 25, (first.center[0], first.center[1], first.z[1]))
    label(brackets[0], "ㄱ자 꺾쇠 4개 " + ("(뒤 2, 왼쪽 2)" if stand is WHITE else "(앞 1, 뒤 1, 오른쪽 2)"), 40, -215)
    axes.text(cx, cy + half * 250 / 240 - 14, f"{stand.name} 받침 벌려 놓은 그림", fontsize=16, ha="center", weight="bold")
    axes.text(cx, cy - half * 250 / 240 + 8, "검은 점은 구멍입니다. 그림의 위쪽이 팔이 앉는 면입니다.", fontsize=9, ha="center",
              color="#555555")
    return figure


def write(folder):
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fixed = {"CreationDate": None, "ModDate": None}
    with PdfPages(folder / TEMPLATES, metadata=fixed) as pdf:
        for figure in (_top_page(WHITE), _top_page(BLACK), _wall_page(WHITE), _wall_page(BLACK), _board_page()):
            pdf.savefig(figure)
            plt.close(figure)
    figure = _cut_page()
    figure.savefig(folder / f"{CUT_LIST}.pdf", metadata=fixed)
    figure.savefig(folder / f"{CUT_LIST}.png", dpi=200)
    plt.close(figure)
    images = []
    for stand in STANDS:
        figure = _assembly_figure(stand)
        path = folder / f"plywood_stand_{stand.key}.png"
        figure.savefig(path, dpi=130)
        plt.close(figure)
        images.append(Image.open(path).convert("RGB"))
    sheet = Image.new("RGB", (sum(i.width for i in images), images[0].height), "white")
    sheet.paste(images[0], (0, 0))
    sheet.paste(images[1], (images[0].width, 0))
    sheet.save(folder / ASSEMBLY, optimize=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    write(sys.argv[1])
    print("각재", batten_list(), "나사(옆판끼리, 각재)", screw_counts())

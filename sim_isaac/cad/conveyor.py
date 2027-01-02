"""벨트 정렬, 뒤집기와 프레임 부품."""

from build123d import Axis

from . import specs
from .geometry import Hole, Model, arch, box, cylinder, hex_prism, prism
from .specs import BELT_Z, FLIP_FAR_Z, FLIP_LENGTH, FLIP_RUNOUT


def flip(_):
    far, plate = FLIP_LENGTH, specs.FLIP_PLATE
    slope = (FLIP_FAR_Z - BELT_Z) / far
    ramp = prism([(-95, 0, BELT_Z - plate), (-95, far, FLIP_FAR_Z - plate),
                  (-95, far, FLIP_FAR_Z), (-95, 0, BELT_Z)], 190, (1, 0, 0))
    shape = ramp + box(190, FLIP_RUNOUT + 0.1, plate, y=-FLIP_RUNOUT / 2 + 0.05, z=BELT_Z - plate)
    shape += box(190, 5, 13, y=-22.5, z=62)
    x_cut, y_cut, z_cut = specs.FLIP_NOTCH
    # 세로 리브. 창 위 지붕이 경사판을 받치고, 앞쪽은 45°로 나와 립 체결면 밑을 받친다.
    half = specs.FLIP_RIB / 2
    for x in specs.FLIP_RIBS:
        notched = x < x_cut
        rib = prism([(x - half, -20, 0), (x - half, far, 0), (x - half, far, FLIP_FAR_Z - 1),
                     (x - half, 0, BELT_Z - 1), (x - half, -20 if notched else -25, BELT_Z - 1),
                     *(() if notched else ((x - half, -25, 62), (x - half, -20, 57)))],
                    specs.FLIP_RIB, (1, 0, 0))
        for first, last in specs.FLIP_RIB_WINDOWS:
            if notched and first < 0:
                continue
            top = BELT_Z - plate - 5 + slope * (first + last) / 2
            rib -= arch(first, last, 5, top, 10).rotate(Axis.Z, 90).translate((x, 0, 0))
        shape += rib
    # 가로벽 두 장이 네 M4 자리 사이를 잇고 리브가 옆으로 눕는 것을 막는다.
    for y in specs.FLIP_CROSS_Y:
        wall_top = BELT_Z + slope * y
        wall = box(188, specs.FLIP_RIB, wall_top - 2, y=y)
        for left, right in zip(specs.FLIP_RIBS, specs.FLIP_RIBS[1:]):
            wall -= arch(left + 7, right - 7, 8, wall_top - plate - 5, 10).translate((0, y, 0))
        shape += wall
    # 바닥은 M4 자리와 리브 끝을 잇는 띠만 남긴다.
    shape += box(190, 18, 5, y=-11) + box(190, 17, 5, y=91.5) + box(50, 21, 5, x=-70, y=3.5)
    # 크래들 자리를 비우고, 잘린 리브는 45°로 다시 이어 붙인다.
    shape -= prism([(-96, -20, -1), (-96, y_cut, -1), (-96, y_cut, z_cut),
                    (-96, -20, z_cut + 13)],
                   x_cut + 96, (1, 0, 0))
    model = Model(shape)
    for x in (-71, 71):
        model.bore("M3", (x, -25, 67), "y", 5)
    for x in (-82, 82):
        for y in ((specs.FLIP_MOVED_M4[1], 93) if x < 0 else (-13, 93)):
            model.bore("M4", (x, y, 0), "z", 5)
            model.shape -= hex_prism(7.2, 3.5, 2).translate((x, y, 0))
            # 매립 너트를 놓을 수 있도록 위쪽으로 연다.
            model.holes.pop()
            model.holes.append(Hole(4.5, (x, y, 0), (x, y, 1.9)))
    model.wall("평탄부", (14, -10, 70), (14, -10, 75))
    model.wall("경사판 상단", (14, 100-0.1, FLIP_FAR_Z-5-0.03),
               (14, 100-0.1, FLIP_FAR_Z-0.03))
    return model


def tray(_):
    width, depth = specs.TRAY_INNER
    wall, floor, lip = specs.TRAY_WALL, specs.TRAY_FLOOR, specs.TRAY_LIP
    model = Model(box(width + 2 * wall, depth + 2 * wall, floor + lip)
                  - box(width, depth, lip + 0.1, z=floor))
    model.wall("트레이 바닥", (0, 0, 0), (0, 0, floor))
    model.wall("트레이 턱", (width / 2, 0, floor + lip / 2), (width / 2 + wall, 0, floor + lip / 2))
    return model


def guide(_):
    # X는 벨트 길이 방향, Y=0은 옆벽, Z=0은 날개 윗면이다.
    half = specs.GUIDE_LENGTH / 2
    thickness, height = specs.GUIDE_THICKNESS, specs.GUIDE_HEIGHT
    ramp_start = half - specs.GUIDE_RAMP_LENGTH
    end_height = height - specs.GUIDE_RISE
    shape = prism([(-half, 0, 0), (half, 0, 0), (half, 0, end_height),
                   (ramp_start, 0, height), (-ramp_start, 0, height),
                   (-half, 0, end_height)], thickness, (0, 1, 0))
    chamfer = specs.GUIDE_BOTTOM_CHAMFER
    shape -= prism([(-half, 0, 0), (-half, chamfer, 0), (-half, 0, chamfer)],
                   specs.GUIDE_LENGTH, (1, 0, 0))
    tape_length, tape_depth, tape_width = specs.GUIDE_TAPE
    shape -= box(tape_length, tape_depth + 1, tape_width,
                 y=(tape_depth - 1) / 2, z=specs.GUIDE_TAPE_BOTTOM)
    model = Model(shape)
    tape_middle = specs.GUIDE_TAPE_BOTTOM + tape_width / 2
    model.wall("테이프 홈 바닥", (0, tape_depth, tape_middle), (0, thickness, tape_middle))
    return model


def cradle(lift):
    depth = specs.CRADLE_DEPTH[specs.CRADLE_LIFT.index(lift)]
    half_opening, wall = specs.CRADLE_INNER_WIDTH / 2, specs.CRADLE_WALL
    shape = box(2 * (half_opening + wall), depth, lift)
    for x in (-half_opening - wall / 2, half_opening + wall / 2):
        shape += box(wall, depth, specs.CRADLE_RIM + 0.1, x=x, z=lift-0.1)
    model = Model(shape)
    floor = specs.CRADLE_BOLT_FLOOR
    for x in (-40, 40):
        model.bore("M4", (x, 0, 0), "z", floor)
        model.shape -= cylinder(specs.CRADLE_CBORE_D, lift - floor + 0.1, x, 0, floor)
    model.wall("크래들 볼트 자리 바닥", (40, 3.5, 0), (40, 3.5, floor))
    model.wall("크래들 이탈방지 턱", (half_opening, 0, lift+6),
               (half_opening + wall, 0, lift+6))
    return model


def shim(height):
    model = Model(box(100, 23, height))
    model.wall("수평 보정 심", (0, 0, 0), (0, 0, height), minimum=min(1.2, height))
    return model

"""벨트 정렬, 뒤집기와 프레임 부품."""

from . import specs
from .geometry import Hole, Model, box, cylinder, hex_prism, prism
from .specs import BELT_Z, FLIP_FAR_Z, FLIP_LENGTH, FLIP_RUNOUT


def flip(_):
    near, far = 0, FLIP_LENGTH
    ramp = prism([(-95, near, BELT_Z - 5), (-95, far, FLIP_FAR_Z - 5),
                  (-95, far, FLIP_FAR_Z), (-95, near, BELT_Z)], 190, (1, 0, 0))
    shape = ramp + box(190, FLIP_RUNOUT + 0.1, 5, y=-FLIP_RUNOUT / 2 + 0.05, z=BELT_Z-5)
    shape += box(190, 5, 13, y=-22.5, z=62)
    for x in (-93, -62, -31, 0, 31, 62, 93):
        shape += prism([(x-2, -20, 4), (x-2, 100, 4), (x-2, 100, FLIP_FAR_Z-4),
                        (x-2, 0, BELT_Z-4), (x-2, -20, BELT_Z-4)], 4, (1, 0, 0))
    shape += box(190, 120, 5, y=40)
    # 립 뒤의 상판을 보존하고, 잘린 리브는 45°로 다시 이어 붙인다.
    x_cut, y_cut, z_cut = specs.FLIP_NOTCH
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


def lip(rise):
    # 뒷면을 경사판의 앞 수직면에 대면 전면 단차가 지정 높이가 된다.
    shape = box(176, 5, 10, y=3.5)
    shape += prism([(-88, -6, 8), (-88, 6, 8), (-88, 6, 12),
                    (-88, -6, 12+rise)], 176, (1, 0, 0))
    model = Model(shape)
    for x in (-71, 71):
        model.bore("M3", (x, 1, 4), "y", 5)
    model.wall("교환용 립", (0, 3, 0), (0, 3, 12 + rise / 4))
    return model


def tray(_):
    model = Model(box(108, 68, 20) - box(100, 60, 17.1, z=3))
    model.wall("트레이 바닥", (0, 0, 0), (0, 0, 3))
    model.wall("트레이 벽", (50, 0, 8), (54, 0, 8))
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
    for x in (-40, 40):
        model.bore("M4", (x, 0, 0), "z", lift - 4)
        model.shape -= cylinder(8.5, 4.1, x, 0, lift - 4)
    model.wall("크래들 이탈방지 턱", (half_opening, 0, lift+6),
               (half_opening + wall, 0, lift+6))
    return model


def shim(height):
    model = Model(box(100, 23, height))
    model.wall("수평 보정 심", (0, 0, 0), (0, 0, height), minimum=min(1.2, height))
    return model

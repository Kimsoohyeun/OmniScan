"""벨트 정렬, 뒤집기와 프레임 부품."""

from build123d import Axis

from .geometry import Hole, Model, box, cylinder, hex_prism, prism
from .specs import (BELT_Z, CLAMP_BACK_Y, CLAMP_M3_Z, CRADLE_LIFT, FLIP_FAR_Z,
                    FLIP_LENGTH, FLIP_RUNOUT, FRAME_WIDTH, GUIDE_CLAMP_X)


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
    model = Model(shape)
    for x in (-71, 71):
        model.bore("M3", (x, -25, 67), "y", 5)
    for x in (-82, 82):
        for y in (-13, 93):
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
    shape = box(110, 6, 22, y=-5) + box(98, 12, 4, y=2)
    model = Model(shape)
    for x in GUIDE_CLAMP_X:
        model.bore("M3", (x, -8, CLAMP_M3_Z), "y", 6)
    model.wall("가이드 직립부", (0, -8, 13), (0, -2, 13))
    return model


def clamp(_):
    # 열린 C턱을 판 끝에서 밀어 넣는다. 하부 M4 볼트와 너트로 조인다.
    shape = box(28, 27, 24) - box(28.2, 18, 6, y=-5, z=10)
    model = Model(shape)
    model.bore("M4", (0, -5, 0), "z", 6)
    model.shape -= hex_prism(7.2, 4.1, 6).translate((0, -5, 0))
    model.bore("M3", (0, 6.7, CLAMP_M3_Z), "y", CLAMP_BACK_Y - 6.7)
    # C턱의 6 mm 높이에 육각너트 맞변이 오도록 회전한다.
    nut = hex_prism(5.7, 2.8).rotate(Axis.Z, 30).rotate(Axis.X, -90)
    model.shape -= nut.translate((0, 3.95, CLAMP_M3_Z))
    model.wall("클램프 턱 등판", (8, 4, 13), (8, CLAMP_BACK_Y, 13))
    return model


def cradle(lift):
    depth = 25 if lift == CRADLE_LIFT[0] else 38
    width = FRAME_WIDTH + 14
    shape = box(width, depth, lift)
    for x in (-FRAME_WIDTH / 2 - 3.5, FRAME_WIDTH / 2 + 3.5):
        shape += box(7, depth, 12.1, x=x, z=lift-0.1)
    model = Model(shape)
    for x in (-40, 40):
        model.bore("M4", (x, 0, 0), "z", lift - 4)
        model.shape -= cylinder(8.5, 4.1, x, 0, lift - 4)
    model.wall("크래들 이탈방지 턱", (FRAME_WIDTH/2, 0, lift+6),
               (FRAME_WIDTH/2+7, 0, lift+6))
    return model


def shim(height):
    model = Model(box(100, 23, height))
    model.wall("수평 보정 심", (0, 0, 0), (0, 0, height), minimum=min(1.2, height))
    return model

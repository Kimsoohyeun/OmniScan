"""편의 형상과 조립 검증 위치. 이 모듈은 생성·검증 명령에서만 가져온다."""

from dataclasses import dataclass
from math import sqrt

from build123d import Align, Axis, Box, Cone, Cylinder, Face, Pos, RegularPolygon, Wire, extrude

from .specs import CLEARANCE

CLEARANCE_EPS = 0.05


def box(width, depth, height, x=0, y=0, z=0):
    """XY 중앙과 Z 바닥으로 사각형 솔리드를 놓는다."""
    return Pos(x, y, z) * Box(width, depth, height, align=(Align.CENTER, Align.CENTER, Align.MIN))


def cylinder(diameter, height, x=0, y=0, z=0):
    return Pos(x, y, z) * Cylinder(diameter / 2, height,
                                    align=(Align.CENTER, Align.CENTER, Align.MIN))


def cone(bottom, top, height, x=0, y=0, z=0):
    """아래·위 지름으로 원뿔대를 세운다."""
    return Pos(x, y, z) * Cone(bottom / 2, top / 2, height,
                               align=(Align.CENTER, Align.CENTER, Align.MIN))


def axial_cylinder(diameter, length, x, y, z, axis):
    """Z축 원통을 회전한 다음 이동한다. 시작점에서 양의 축 방향으로 뻗는다."""
    base = cylinder(diameter, length)
    if axis == "x":
        base = base.rotate(Axis.Y, 90)
    elif axis == "y":
        base = base.rotate(Axis.X, -90)
    return Pos(x, y, z) * base


def prism(points, distance, direction):
    return extrude(Face(Wire.make_polygon(points, close=True)), amount=distance, dir=direction)


def hex_prism(across_flats, height, z=0):
    radius = across_flats / sqrt(3)
    return Pos(0, 0, z) * extrude(RegularPolygon(radius, 6, rotation=30), height)


def slot(diameter, length, x, y, z, height):
    half_travel = (length - diameter) / 2
    return (box(length - diameter, diameter, height, x, y, z)
            + cylinder(diameter, height, x - half_travel, y, z)
            + cylinder(diameter, height, x + half_travel, y, z))


def arch(first, last, bottom, top, thickness, foot=8):
    """XZ 평면의 창을 Y로 뚫는 기둥. 위는 45° 지붕, 아래 모서리도 45°라 서포트 없이 찍힌다."""
    half = (last - first) / 2
    side = -thickness / 2
    return prism([(first + foot, side, bottom), (last - foot, side, bottom),
                  (last, side, bottom + foot), (last, side, top - half),
                  (first + half, side, top), (first, side, top - half),
                  (first, side, bottom + foot)], thickness, (0, 1, 0))


def double_d(flat, height, x=0, y=0, z=0, diameter=5.2):
    return cylinder(diameter, height, x, y, z) & box(6, flat, height + 0.2, x, y, z - 0.1)


@dataclass(frozen=True)
class Hole:
    diameter: float
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    # 장공 곡면 반원을 검사하는 방향. 일반 원형 홀은 빈 문자열이다.
    open_side: str = ""


@dataclass(frozen=True)
class Wall:
    name: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    minimum: float = 1.2


class Model:
    def __init__(self, shape):
        self.shape = shape
        self.holes = []
        self.walls = []

    def bore(self, size, start, axis, length):
        diameter = CLEARANCE[size] if isinstance(size, str) else size
        index = "xyz".index(axis)
        end = list(start)
        end[index] += length
        offset = list(start)
        offset[index] -= CLEARANCE_EPS
        self.shape -= axial_cylinder(diameter, length + 2 * CLEARANCE_EPS, *offset, axis)
        self.holes.append(Hole(diameter, start, tuple(end)))

    def wall(self, name, start, end, minimum=1.2):
        self.walls.append(Wall(name, start, end, minimum))

"""합판 받침의 휨과 나사·볼트가 받는 힘. numpy만 쓴다.

실행: python -m sim_isaac.cad.plywood_loads

가정(모두 낮춰 잡은 값이며 실물로 재지 않았다)
- 팔과 상자 1.5 kg이 350 mm 뻗은 상태의 2배를 모멘트로 건다. 바닥 고정에는 팔 어깨 높이(받침 위 200 mm)의
  옆 방향 힘 1 g(14.7 N)도 더한다. 받침과 팔의 자기 무게가 눌러 주는 효과는 뺀다.
- 합판 탄성계수 3000 MPa(결 직각 방향의 낮은 값), 푸아송비 0.3, 결 방향을 가리지 않는 판으로 본다.
- 나사가 뽑히는 힘은 가벼운 목재(비중 0.4)의 NDS 허용식 2850 G² D (lbf/in)를 쓴다.
  마구리에 박은 나사는 0으로 본다. 목공풀은 계산에서 빼고 여유로만 둔다.
"""

from math import pi

import numpy as np

from . import specs
from .plywood import BOARD, BRACKET, BRACKET_HOLE, FACE_SCREW, STANDS, THICKNESS

MASS, REACH, FACTOR, GRAVITY = 1.5, 350.0, 2.0, 9.81
SIDE_ARM = 200.0
PLY_E, PLY_NU, STEEL_E = 3000.0, 0.3, 200_000.0
CRUSH = 2.0  # 합판 면이 눌리는 허용 응력 (MPa)
TOP_MOMENT = MASS * GRAVITY * REACH * FACTOR
BASE_MOMENT = TOP_MOMENT + MASS * GRAVITY * (specs.ARM_Z + SIDE_ARM)
# 고무발: 3×3 기본 9개. 받침 둘레에 더 붙이는 자리는 stand_feet().
GRID_FEET = tuple((x, y) for y in (30.0, 300.0, 570.0) for x in (30.0, 450.0, 870.0))
DIRECTIONS = {"앞(벨트)": (0, -1), "뒤": (0, 1), "왼쪽(상류)": (-1, 0), "오른쪽(하류)": (1, 0)}


class Plate:
    """12자유도 직사각형 요소(ACM)로 푸는 얇은 판. 절점마다 처짐과 두 기울기를 둔다."""

    def __init__(self, x, y, thickness=THICKNESS, modulus=PLY_E, nu=PLY_NU):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        nx, ny = len(self.x), len(self.y)
        size = 3 * nx * ny
        self.K = np.zeros((size, size))
        d = modulus * thickness**3 / (12 * (1 - nu**2))
        D = d * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
        cache = {}
        for j in range(ny - 1):
            for i in range(nx - 1):
                a, b = round(self.x[i + 1] - self.x[i], 9), round(self.y[j + 1] - self.y[j], 9)
                if (a, b) not in cache:
                    cache[a, b] = self._element(a, b, D)
                nodes = (self.node(i, j), self.node(i + 1, j), self.node(i + 1, j + 1), self.node(i, j + 1))
                dof = [3 * n + k for n in nodes for k in range(3)]
                self.K[np.ix_(dof, dof)] += cache[a, b]

    @staticmethod
    def _powers():
        return ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3), (3, 1), (1, 3))

    def _element(self, a, b, D):
        def term(p, x, dp=0):
            if dp > p:
                return 0.0
            c = 1.0
            for k in range(dp):
                c *= p - k
            return c * x ** (p - dp)

        P = self._powers()
        C = np.array([[term(p, x, dx) * term(q, y, dy) for p, q in P]
                      for x, y in ((0, 0), (a, 0), (a, b), (0, b)) for dx, dy in ((0, 0), (1, 0), (0, 1))])
        inv = np.linalg.inv(C)
        gauss, weight = np.polynomial.legendre.leggauss(4)
        K = np.zeros((12, 12))
        for u, wu in zip((gauss + 1) * a / 2, weight * a / 2):
            for v, wv in zip((gauss + 1) * b / 2, weight * b / 2):
                B = np.array([[term(p, u, 2) * term(q, v) for p, q in P],
                              [term(p, u) * term(q, v, 2) for p, q in P],
                              [2 * term(p, u, 1) * term(q, v, 1) for p, q in P]]) @ inv
                K += wu * wv * B.T @ D @ B
        return K

    def node(self, i, j):
        return j * len(self.x) + i

    def nearest(self, x, y):
        return self.node(int(np.abs(self.x - x).argmin()), int(np.abs(self.y - y).argmin()))

    def solve(self, fixed, cases):
        """fixed 절점의 처짐을 0으로 둔다. cases의 [(x, y, 힘), …] 하나마다 처짐 배열(ny, nx)을 돌려준다."""
        F = np.zeros((len(self.K), len(cases)))
        for k, loads in enumerate(cases):
            for x, y, force in loads:
                F[3 * self.nearest(x, y), k] += force
        free = np.setdiff1d(np.arange(len(F)), 3 * np.unique(np.asarray(fixed, int)))
        u = np.zeros_like(F)
        u[free] = np.linalg.solve(self.K[np.ix_(free, free)], F[free])
        return [u[::3, k].reshape(len(self.y), len(self.x)) for k in range(len(cases))]


def group_tension(points, direction, edge, moment):
    """한쪽 모서리를 축으로 넘어질 때 각 고정점이 당겨지는 힘. 힘은 축에서 먼 만큼 커진다.
    넘어지는 쪽 바깥에 있는 고정점은 당겨지지 않으므로 0이다."""
    d = np.array(direction, float)
    arms = np.array([max(0.0, edge - np.dot(d, p)) for p in points])
    return moment * arms / (arms @ arms)


def _edge(stand, direction):
    span = stand.box_x if direction[0] else stand.box_y
    return max(direction[0] * v + direction[1] * w for v, w in zip(span, span))


def bracket_points(stand):
    """바닥판에 닿는 꺾쇠 볼트의 받침 로컬 좌표."""
    points = []
    for side, along in stand.brackets:
        points.append({"앞": (along, stand.box_y[0] - BRACKET_HOLE), "뒤": (along, stand.box_y[1] + BRACKET_HOLE),
                       "왼쪽": (stand.box_x[0] - BRACKET_HOLE, along),
                       "오른쪽": (stand.box_x[1] + BRACKET_HOLE, along)}[side])
    return tuple(points)


def top_screw_points(stand):
    return tuple(point for batten in stand.battens for point in batten.top_points())


def _couples(points, moment):
    """방향마다 모멘트를 점들의 힘 짝으로 나눈다. 넘어지는 쪽은 누르고 반대쪽은 들어 올린다."""
    cases = []
    for direction in DIRECTIONS.values():
        s = np.array(points) @ np.array(direction, float)
        s -= s.mean()
        cases.append([(x, y, -force) for (x, y), force in zip(points, moment * s / (s @ s))])
    return cases


def _tilt(plate, w, points, direction):
    s = np.array(points) @ np.array(direction, float)
    s -= s.mean()
    at = np.array([w.flat[plate.nearest(*point)] for point in points])
    return abs(float(s @ at / (s @ s)))


def top_tilt(stand, step=8.0):
    """윗판 휨으로 팔이 기우는 각(rad)과 윗판 최대 처짐(mm). 네 방향 중 가장 큰 값."""
    (x0, x1), (y0, y1) = stand.top_x, stand.box_y
    x = np.unique(np.r_[np.linspace(x0, x1, round((x1 - x0) / step) + 1), [h[0] for h in stand.holes]])
    y = np.unique(np.r_[np.linspace(y0, y1, round((y1 - y0) / step) + 1), [h[1] for h in stand.holes]])
    plate = Plate(x, y)
    fixed = [plate.node(i, j) for i, px in enumerate(x) for j, py in enumerate(y)
             if any(w.x[0] <= px <= w.x[1] and w.y[0] <= py <= w.y[1] for w in stand.walls)]
    solved = plate.solve(fixed, _couples(stand.holes, TOP_MOMENT))
    return (max(_tilt(plate, w, stand.holes, d) for w, d in zip(solved, DIRECTIONS.values())),
            max(float(np.abs(w).max()) for w in solved))


def stand_feet(stand):
    """받침 네 귀퉁이 아래에 더 붙이는 고무발 자리(바닥판 왼쪽 앞 모서리 기준)."""
    x0, x1, y0, y1 = stand.board_rect()
    return tuple((round(x), round(y)) for y in (y0 + 6, y1 - 6) for x in (x0 + 6, x1 - 6))


def board_tilt(stand, feet, step=40.0):
    """바닥판이 고무발 사이에서 휘어 받침이 기우는 각(rad) 중 가장 큰 값.
    받침이 바닥판을 뻣뻣하게 하는 효과는 빼고, 고무발은 책상에서 뜨지 않는 단단한 점으로 본다."""
    x0, x1, y0, y1 = stand.board_rect()
    corners = [(x, y) for x in (x0, x1) for y in (y0, y1)]
    lines = [np.unique(np.r_[np.arange(0, size + 1, step), size, [foot[k] for foot in feet], [c[k] for c in corners]])
             for k, size in enumerate(BOARD)]
    plate = Plate(*lines)
    solved = plate.solve([plate.nearest(*foot) for foot in feet], _couples(corners, BASE_MOMENT))
    return max(_tilt(plate, w, corners, d) for w, d in zip(solved, DIRECTIONS.values()))


def screw_allowable(diameter, depth):
    """나사 하나가 옆결에 박혔을 때 뽑힘 허용 힘(N)."""
    return 2850 * 0.4**2 * (diameter / 25.4) * 4.448 / 25.4 * depth


def report(stand):
    out = {"stand": stand.name, "top_moment_nm": TOP_MOMENT / 1000, "base_moment_nm": BASE_MOMENT / 1000}
    tilt, sag = top_tilt(stand)
    out["top_tilt_mrad"], out["top_sag_mm"] = tilt * 1e3, sag
    out["arm_bolt_n"] = max(abs(force) for case in _couples(stand.holes, TOP_MOMENT) for _, _, force in case)
    base = {n: group_tension(bracket_points(stand), d, _edge(stand, d), BASE_MOMENT)
            for n, d in DIRECTIONS.items()}
    out["bracket_n"] = {name: float(force.max()) for name, force in base.items()}
    screws = [group_tension(top_screw_points(stand), d, _edge(stand, d), TOP_MOMENT).max() for d in DIRECTIONS.values()]
    out["top_screw_n"] = float(max(screws))
    out["screw_allow_n"] = screw_allowable(FACE_SCREW[0], FACE_SCREW[1] - THICKNESS)
    pull = max(out["bracket_n"].values())
    # 꺾쇠 바닥 다리를 모서리에서 구멍까지 13 mm 뻗은 외팔보로 본다.
    lift = BRACKET_HOLE**3 / (3 * STEEL_E * BRACKET[1] * BRACKET[2]**3 / 12)
    out["bracket_tilt_mrad"] = 1e3 * lift * max(
        force.max() / max(_edge(stand, d) - np.dot(d, p) for p in bracket_points(stand))
        for force, d in zip(base.values(), DIRECTIONS.values()))
    out["bracket_stress_mpa"] = pull * BRACKET_HOLE / (BRACKET[1] * BRACKET[2]**2 / 6)
    washer = pi / 4 * (12**2 - 5**2)
    out["washer_allow_n"] = CRUSH * washer
    for label, feet in (("9", GRID_FEET), ("17", GRID_FEET + stand_feet(STANDS[0]) + stand_feet(STANDS[1]))):
        out[f"board_tilt_mrad_{label}"] = board_tilt(stand, feet) * 1e3
    for label in ("9", "17"):
        total = out["top_tilt_mrad"] + out["bracket_tilt_mrad"] + out[f"board_tilt_mrad_{label}"]
        out[f"tip_mm_{label}"] = total / 1e3 * REACH
    out["tip_mm_stand"] = (out["top_tilt_mrad"] + out["bracket_tilt_mrad"]) / 1e3 * REACH
    return out


if __name__ == "__main__":
    for item in STANDS:
        for key, value in report(item).items():
            print(key, value)
        print("받침 아래 고무발", stand_feet(item))

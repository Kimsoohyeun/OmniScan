"""합판 팔 받침의 치수, 하중 계산, 도면을 확인한다. 도면과 솔리드 시험은 CAD 도구가 있을 때만 돈다."""

import importlib.util
from math import dist
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from sim_isaac.cad import plywood, plywood_loads, specs
from sim_isaac.cad.plywood import BLACK, STANDS, WHITE

HAS_CAD = importlib.util.find_spec("build123d") is not None
HAS_DRAWING = all(importlib.util.find_spec(m) for m in ("matplotlib", "cv2")) and shutil.which("pdftoppm")
GUIDE = Path(__file__).resolve().parents[1] / "docs/실물/합판_팔받침_만들기.md"


class PlywoodTests(unittest.TestCase):
    def test_height_and_position(self):
        self.assertEqual(plywood.WALL_HEIGHT + plywood.THICKNESS, specs.ARM_Z)
        for stand in STANDS:
            self.assertEqual({wall.size[2] for wall in stand.walls}, {113.0})
            axis = [o + a for o, a in zip(stand.origin, stand.axis)]
            self.assertAlmostEqual(axis[0], specs.ARM_AXES_X[0 if stand is WHITE else 1])
            self.assertAlmostEqual(axis[1], specs.ARM_AXES_Y)

    def test_cut_list_builds_the_box(self):
        cuts = {cut.mark: cut for cut in plywood.cut_list()}
        self.assertEqual(sum(cut.qty for cut in cuts.values()), 11)
        for mark, stand in zip("BC", STANDS):
            top, front, side = (cuts[f"{mark}{n}"] for n in "123")
            self.assertEqual(top.depth, side.width + 2 * plywood.THICKNESS)
            self.assertEqual(front.width, stand.box_x[1] - stand.box_x[0])
        self.assertEqual(cuts["C1"].width, cuts["C2"].width)
        self.assertEqual(cuts["B1"].width - cuts["B2"].width, 29)  # 턴테이블 쪽으로 내민 길이

    def test_front_and_back_are_interchangeable(self):
        for stand in STANDS:
            center = sum(stand.box_x) / 2
            for batten in stand.battens:
                self.assertAlmostEqual(batten.block.center[batten.axis], center if batten.axis == 0 else 0)
                self.assertEqual(sorted(batten.wall_screws), sorted(-v for v in batten.wall_screws))

    def test_sheet_layout(self):
        placed = plywood.sheet_layout()
        for cut in plywood.cut_list():
            self.assertEqual(sum(row[0] == cut.mark for row in placed), cut.qty)
        for index, (_, x, y, w, h) in enumerate(placed):
            self.assertLessEqual(max(x + w, y + h), 1220)
            for _, a, b, c, d in placed[:index]:
                gap = max(x - a - c, a - x - w, y - b - d, b - y - h)
                self.assertGreaterEqual(gap, plywood.KERF)

    def test_holes(self):
        a, b, c, d = WHITE.holes
        self.assertAlmostEqual(dist(a, c), 155, places=1)
        self.assertAlmostEqual(dist(b, d), 155, places=1)
        self.assertEqual(BLACK.holes, specs.ARM2_MOUNT_HOLES)

    def test_no_bracket_beside_turntable(self):
        for stand in STANDS:
            self.assertNotIn("오른쪽" if stand.turntable > 0 else "왼쪽", [side for side, _ in stand.brackets])

    def test_plate_solver_against_textbook(self):
        side = np.linspace(0, 1000, 17)
        plate = plywood_loads.Plate(side, side, 10, 1000)
        edge = [plate.node(i, j) for i in range(17) for j in range(17) if i in (0, 16) or j in (0, 16)]
        w, = plate.solve(edge, [[(500, 500, 1.0)]])
        # 네 변을 받친 정사각형 판의 가운데 집중하중: w = 0.0116 P a² / D
        rigidity = 1000 * 10**3 / (12 * (1 - 0.3**2))
        self.assertAlmostEqual(w.max() * rigidity / 1000**2, 0.0116, delta=0.0002)

    def test_strength(self):
        for stand in STANDS:
            result = plywood_loads.report(stand)
            self.assertLess(result["tip_mm_17"], 0.5)
            self.assertLess(result["top_screw_n"], result["screw_allow_n"] / 2)
            self.assertLess(max(result["bracket_n"].values()), result["washer_allow_n"])
            self.assertLess(result["bracket_stress_mpa"], 235)

    def test_guide_uses_the_same_numbers(self):
        text = GUIDE.read_text(encoding="utf-8")
        for cut in plywood.cut_list():
            self.assertIn(f"| {cut.mark} | {cut.name} | {cut.width:g} × {cut.depth:g} | {cut.qty} |", text)
        for length, count in plywood.batten_list():
            self.assertIn(f"{length:g} mm {count}개", text)
        edge, face = plywood.screw_counts()
        self.assertIn(f"3.5×35 | {edge} |", text)
        self.assertIn(f"3.5×25 | {face} |", text)
        for stand in STANDS:
            self.assertIn(f"M4×{plywood.ARM_BOLT[stand.key]:g}", text)
            x0, x1, y0, y1 = stand.board_rect()
            self.assertIn(f"| {x0:g} ~ {x1:g} | {y0:.4g} ~ {y1:.4g} |", text)


@unittest.skipUnless(HAS_CAD, "CAD 패키지가 없음")
class PlywoodSolidTests(unittest.TestCase):
    def test_stands_are_clear(self):
        from sim_isaac.cad import plywood_check

        for stand in STANDS:
            failed = [row for row in plywood_check.verify_stand(stand) if not row["passed"]]
            self.assertEqual(failed, [])

    def test_check_finds_a_real_collision(self):
        from sim_isaac.cad import plywood_check, turntable

        housing = turntable.housing(0).shape.translate((0, specs.TABLE_CENTER_Y, 0))
        stand = plywood_check.fused(WHITE)
        at = (*WHITE.origin, 0)
        self.assertEqual(plywood_check._volume(stand.translate(at), housing), 0)
        self.assertGreater(plywood_check._volume(stand.translate((at[0] + 35, at[1], 0)), housing), 100)


@unittest.skipUnless(HAS_DRAWING, "그림 도구(matplotlib, cv2, pdftoppm)가 없음")
class PlywoodDrawingTests(unittest.TestCase):
    """PDF를 그림으로 바꿔 색으로 외곽·구멍·자를 찾고, 치수를 코드 값과 비교한다."""

    DPI = 300
    PX = 25.4 / DPI

    @classmethod
    def setUpClass(cls):
        import cv2

        from sim_isaac.cad import plywood_drawings as drawings

        cls.cv2, cls.drawings = cv2, drawings
        with TemporaryDirectory() as folder:
            drawings.write(folder)
            subprocess.run(["pdftoppm", "-r", str(cls.DPI), "-png", f"{folder}/{drawings.TEMPLATES}", f"{folder}/p"],
                           check=True)
            cls.pages = [cv2.imread(str(path)) for path in sorted(Path(folder).glob("p-*.png"))]

    def blobs(self, page, color):
        """(왼쪽, 아래, 가로, 세로) mm. 종이 왼쪽 아래가 원점이다."""
        bgr = np.array([int(color[i:i + 2], 16) for i in (5, 3, 1)])
        image = self.pages[page]
        mask = (np.abs(image.astype(int) - bgr).max(axis=2) < 70).astype(np.uint8)
        mask = self.cv2.dilate(mask, np.ones((3, 3), np.uint8))
        _, _, stats, _ = self.cv2.connectedComponentsWithStats(mask)
        found = [((x + 1) * self.PX, (image.shape[0] - y - h + 1) * self.PX, (w - 2) * self.PX, (h - 2) * self.PX)
                 for x, y, w, h, area in stats[1:] if area > 200]
        return found

    def test_page_size(self):
        self.assertEqual(len(self.pages), 5)
        for page in self.pages:
            self.assertAlmostEqual(page.shape[1] * self.PX, 210, delta=0.2)
            self.assertAlmostEqual(page.shape[0] * self.PX, 297, delta=0.2)

    def test_rulers(self):
        for page in range(4):
            sizes = [blob[2:] for blob in self.blobs(page, self.drawings.RULER)]
            self.assertAlmostEqual(max(w for w, _ in sizes), 100, delta=0.35)
            self.assertAlmostEqual(max(h for _, h in sizes), 100, delta=0.35)

    def test_top_outline_and_holes(self):
        for page, stand in enumerate(STANDS):
            outline = max(self.blobs(page, self.drawings.OUTLINE), key=lambda b: b[2] * b[3])
            ox, oy = outline[0] - stand.top_x[0], outline[1] - stand.box_y[0]
            self.assertAlmostEqual(outline[2], stand.top.size[0], delta=0.45)
            self.assertAlmostEqual(outline[3], stand.top.size[1], delta=0.45)
            holes = [b for b in self.blobs(page, self.drawings.HOLE) if b[2] > 10]
            self.assertEqual(len(holes), 4)
            centers = sorted((x + w / 2 - ox, y + h / 2 - oy) for x, y, w, h in holes)
            for found, expected in zip(sorted(centers), sorted(stand.holes)):
                self.assertLess(dist(found, expected), 0.4, (found, expected))

    def test_wall_outline_and_holes(self):
        for page, stand in enumerate(STANDS, 2):
            outlines = sorted((b for b in self.blobs(page, self.drawings.OUTLINE) if b[2] > 50), key=lambda b: -b[1])
            holes = self.blobs(page, self.drawings.HOLE)
            for outline, (_, width, expected, _, _) in zip(outlines, self.drawings.wall_drawings(stand), strict=True):
                self.assertAlmostEqual(outline[2], width, delta=0.45)
                self.assertAlmostEqual(outline[3], plywood.WALL_HEIGHT, delta=0.45)
                inside = [(x + w / 2 - outline[0], y + h / 2 - outline[1]) for x, y, w, h in holes
                          if outline[1] < y < outline[1] + outline[3]]
                self.assertEqual(len(inside), len(expected))
                for point in expected:
                    self.assertLess(min(dist(point, found) for found in inside), 0.4)

    def test_hole_diameter(self):
        for page, stand in enumerate(STANDS):
            image = self.pages[page]
            ox, oy = self.drawings.TOP_ORIGIN[stand.key]
            for x, y in stand.holes:
                # 십자선을 피해 45도 방향으로 가운데부터 원까지 잰다.
                radius = np.arange(1, 5, 0.02)
                u = ((ox + x + radius * 0.7071) / self.PX).astype(int)
                v = (image.shape[0] - (oy + y + radius * 0.7071) / self.PX).astype(int)
                ring = radius[image[v, u, 2] < 150]
                self.assertAlmostEqual(2 * ring.mean(), plywood.ARM_HOLE_D, delta=0.35)


if __name__ == "__main__":
    unittest.main()

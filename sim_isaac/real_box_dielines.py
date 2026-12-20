"""Isaac Sim 없이 A3 실물 시험 상자 전개도를 만든다. 좌표와 치수는 mm."""
from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

if TYPE_CHECKING:
    from reportlab.pdfgen.canvas import Canvas

if __package__:
    from . import box_model as model
else:
    import box_model as model

CONFIG = Path(__file__).with_name("workcell_line.yaml")
PAGE = (297, 420)
MARGIN, HEADER, GAP = 8, 23, 4
FACES = (*model.FACES, "end", "none")
VARIANTS = ("clean", "scratch", "wet", "crushed")
BODY_ORDER = ("top", "side", "bottom", "side2")

Point = tuple[float, float]
Line = tuple[Point, Point]
Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class Spec:
    product: int
    face: str
    variant: str = "clean"

    @property
    def barcode_face(self) -> str:
        return "front" if self.face == "end" else self.face


@dataclass(frozen=True)
class Panel:
    rect: Rect
    rotation: int = 0


@dataclass
class Net:
    spec: Spec
    box_type: str
    size: tuple[float, float, float]
    panels: dict[str, Panel]
    cuts: list[Line]
    folds: list[Line]
    flaps: list[list[Point]]
    label: Rect

    @property
    def bounds(self) -> Rect:
        xs, ys = zip(*(point for line in self.cuts for point in line))
        return min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)


def make_net(spec: Spec, config: dict, stock: float) -> Net:
    if not math.isfinite(stock) or stock < 0:
        raise ValueError("종이 두께는 0 이상의 유한한 값이어야 합니다.")
    box_type = config["products"][spec.product]["type"]
    size = tuple(config["box_types"][box_type])
    length, width, height = size
    # 중립면 간격은 마주 보는 두 벽 두께의 절반씩을 더한다.
    # 길이에는 두 끝의 뚜껑 안쪽으로 접히는 먼지 날개 두께도 더한다.
    tube = length + 3 * stock
    w, h = width + stock, height + stock
    tongue = min(12, 0.28 * height)
    relief = max(0.8, 2 * stock)
    if 6 * relief >= min(width, height):
        raise ValueError("종이 두께가 박스 폭·높이에 비해 너무 큽니다.")
    panels, cuts, folds, flaps = {}, [], [], []
    y = 0.0
    for face, span in zip(BODY_ORDER, (w, h, w, h)):
        end = y + span
        panels[face] = Panel((0, y, tube, span), 180 if face == "side" else 0)
        folds.append(((0, end), (tube, end)))
        for x, direction, lid_face, lid_hinge in ((0, -1, "back", "bottom"), (tube, 1, "front", "top")):
            if face == lid_hinge:
                # 반대쪽 몸통면 안으로 혀가 들어가도록 그 면의 중립면에서 한 장 두께를 뺀다.
                tip = x + direction * height
                stop = tip + direction * tongue
                panels[lid_face] = Panel((min(x, tip), y, height, span), 90)
                flap = [(tip, y + relief), (stop, y + 2 * relief),
                        (stop, end - 2 * relief), (tip, end - relief)]
                flaps.append(flap)
                cuts.extend(pairwise([(x, y), (tip, y), *flap, (tip, end), (x, end)]))
                folds.extend([((x, y), (x, end)), (flap[0], flap[-1])])
            elif face in ("side", "side2"):
                tip = x + direction * 0.42 * width
                flap = [(x, y + relief), (tip, y + 3 * relief),
                        (tip, end - 3 * relief), (x, end - relief)]
                flaps.append(flap)
                cuts.extend(pairwise([(x, y), *flap, (x, end)]))
                folds.append((flap[0], flap[-1]))
            else:
                cuts.append(((x, y), (x, end)))
        y = end
    glue = [(0, y), (3, y + 9), (tube - 3, y + 9), (tube, y)]
    flaps.append(glue)
    cuts.extend(pairwise(glue))
    cuts.append(((0, 0), (tube, 0)))
    x, y, _, w = panels["back"].rect
    label = (x - tongue, y, tongue, w)
    return Net(spec, box_type, size, panels, cuts, folds, flaps, label)


def default_specs(config: dict) -> list[Spec]:
    # 기본 더미 조합을 유지하고 7종의 크기, 두 배율, 4가지 불량/미표기 상황을 섞는다.
    extras = {
        0: ("side", "none"), 1: ("top", "end"), 2: ("top",),
        3: ("back", "none"), 4: ("top", "side", "end"),
        5: ("bottom", "front", "none"), 6: ("top", "bottom", "end"),
        7: ("top", "side", "end"), 8: ("top", "bottom", "side2"),
        9: ("top", "side", "none"),
    }
    return ([Spec(box["product"], box["barcode"]) for box in config["pile"]]
            + [Spec(product, face) for product, faces in extras.items() for face in faces]
            + [Spec(4, "top", "scratch"), Spec(7, "end", "wet"), Spec(5, "front", "crushed")])


def barcode_dimensions(scale: float) -> tuple[float, float, float]:
    module = model.MODULE_MM * scale
    return ((model.BARCODE_MODULES + model.QUIET_LEFT + model.QUIET_RIGHT) * module,
            (model.BAR_HEIGHT_MM + 4 * model.MODULE_MM) * scale, module)


class VectorFace:
    """공유 그림 명령의 좌상단 픽셀 좌표를 PDF 벡터 경로로 바꾼다."""

    def __init__(self, canvas: Canvas):
        self.canvas = canvas

    def line(self, pts, fill, width):
        self.canvas.setStrokeColorRGB(*(v / 255 for v in fill[:3]),
                                      alpha=fill[3] / 255 if len(fill) == 4 else 1)
        self.canvas.setLineWidth(width)
        self.canvas.line(pts[0][0], -pts[0][1], pts[1][0], -pts[1][1])

    def ellipse(self, box, fill):
        x0, y0, x1, y1 = box
        self.canvas.setFillColorRGB(*(v / 255 for v in fill[:3]),
                                    alpha=fill[3] / 255 if len(fill) == 4 else 1)
        self.canvas.ellipse(x0, -y1 - 1, x1 + 1, -y0, stroke=0, fill=1)

    def pieslice(self, box, start, end, fill):
        # 눌림 표현은 360도 전체 타원을 그린다.
        assert (start, end) == (0, 360)
        self.ellipse(box, fill)

    def polygon(self, pts, fill):
        self.canvas.setFillColorRGB(*(v / 255 for v in fill))
        polygon(self.canvas, [(x, -y) for x, y in pts])

    def rectangle(self, box, outline, width):
        x0, y0, x1, y1 = box
        self.canvas.setStrokeColorRGB(*(v / 255 for v in outline))
        self.canvas.setLineWidth(width)
        self.canvas.rect(x0 + width / 2, -y1 - 1 + width / 2, x1 - x0 + 1 - width,
                         y1 - y0 + 1 - width, fill=0)


def polygon(pdf: Canvas, pts: list[Point]) -> None:
    path = pdf.beginPath()
    path.moveTo(*pts[0])
    for pt in pts[1:]:
        path.lineTo(*pt)
    path.close()
    pdf.drawPath(path, stroke=0, fill=1)


def draw_barcode(pdf: Canvas, product: int, scale: float, x: float, y: float, scratch: bool) -> None:
    bw, bh, module = barcode_dimensions(scale)
    pdf.setFillGray(250 / 255)
    pdf.rect(x, y, bw, bh, stroke=0, fill=1)
    pdf.setFillGray(10 / 255)
    _, bits = model.ean13(product)
    for i, bit in enumerate(bits):
        if bit == "1":
            pdf.rect(x + (model.QUIET_LEFT + i) * module, y + 2 * module,
                     module, model.BAR_HEIGHT_MM * scale, stroke=0, fill=1)
    if scratch:
        # 가로로 어느 높이를 읽어도 한 묶음의 막대가 사라지도록 긁힌 자국을 겹친다.
        pdf.setFillGray(250 / 255)
        sx = x + (model.QUIET_LEFT + 29) * module
        polygon(pdf, [(sx, y + module), (sx + 12 * module, y + module),
                      (sx + 17 * module, y + bh - module), (sx + 5 * module, y + bh - module)])


def panel_dimensions(panel: Panel) -> tuple[float, float]:
    _, _, w, h = panel.rect
    return (h, w) if panel.rotation == 90 else (w, h)


def draw_panel(pdf: Canvas, net: Net, face: str) -> None:
    panel = net.panels[face]
    x, y, w, h = panel.rect
    u, v = panel_dimensions(panel)
    pdf.saveState()
    pdf.translate(x + (w if panel.rotation else 0), y + (h if panel.rotation == 180 else 0))
    pdf.rotate(panel.rotation)
    path = pdf.beginPath()
    path.rect(0, 0, u, v)
    pdf.clipPath(path, stroke=0, fill=0)

    product = net.spec.product
    base, _ = model.PALETTE[product % len(model.PALETTE)]
    pdf.setFillColorRGB(*(c / 255 for c in base))
    pdf.rect(0, 0, u, v, stroke=0, fill=1)
    nominal_u, nominal_v = model.face_size_mm(face, net.size)
    pw, ph = round(nominal_u * model.PX_PER_MM), round(nominal_v * model.PX_PER_MM)
    rng = np.random.default_rng(product * 7 + len(face))
    pdf.saveState()
    pdf.translate(0, v)
    pdf.scale(u / pw, v / ph)
    vector = VectorFace(pdf)
    model.paint_pattern(vector, product, pw, ph)
    crushed_face = "front" if net.spec.barcode_face == "back" else "back"
    if net.spec.variant == "crushed" and face == crushed_face:
        model.paint_crushed(vector, rng, min(pw, ph), 0, 0)
    pdf.restoreState()

    if face == net.spec.barcode_face and (scale := model.barcode_scale(nominal_u, nominal_v)) is not None:
        bw, bh, _ = barcode_dimensions(scale)
        draw_barcode(pdf, product, scale, (u - bw) / 2, (v - bh) / 2, net.spec.variant == "scratch")
        if net.spec.variant == "wet":
            # 긴 면에서도 기존 얼룩 무늬가 라벨 위에 닿도록 시작점을 안쪽으로 옮긴다.
            pdf.translate(0, v)
            pdf.scale(u / pw, v / ph)
            m = min(pw, ph)
            model.paint_wet(vector, rng, m, pw / 2 - 0.42 * m, ph / 2 - 0.42 * m, left=True, top=True)
    pdf.restoreState()


def draw_net(pdf: Canvas, net: Net) -> None:
    pdf.setFillGray(242 / 255)
    for flap in net.flaps:
        polygon(pdf, flap)
    for face in net.panels:
        draw_panel(pdf, net, face)

    # 접는 선 아래에 밝은 선을 깔아 무늬와 어두운 테두리에서도 점선을 읽을 수 있게 한다.
    pdf.setStrokeGray(1)
    pdf.setLineWidth(0.65)
    for a, b in net.folds:
        pdf.line(*a, *b)
    pdf.setStrokeGray(0)
    pdf.setLineWidth(0.23)
    pdf.setDash(1.5, 1.2)
    for a, b in net.folds:
        pdf.line(*a, *b)
    pdf.setDash()
    for a, b in net.cuts:
        pdf.line(*a, *b)

    x, y, w, h = net.label
    spec = net.spec
    face = spec.face
    if spec.barcode_face in model.FACES and model.barcode_scale(*model.face_size_mm(spec.barcode_face, net.size)) is None:
        face += "/no-fit"
    pdf.saveState()
    pdf.translate(x + w / 2, y + h / 2)
    pdf.rotate(90)
    ink = f"P{spec.product}  {net.box_type}  {face}  {spec.variant}"
    size = min(2.1, (h - 5) / pdf.stringWidth(ink, "Helvetica", 1))
    pdf.setFont("Helvetica", size)
    pdf.setFillGray(0)
    pdf.drawCentredString(0, -size / 3, ink)
    pdf.restoreState()


@dataclass(frozen=True)
class Placement:
    net: Net
    x: float
    y: float
    rotated: bool


def pack(nets: list[Net]) -> list[list[Placement]]:
    # 큰 전개도부터 놓고 남은 사각형을 둘로 나눈다. 필요한 경우 90도 회전한다.
    initial = (MARGIN, MARGIN, PAGE[0] - 2 * MARGIN, PAGE[1] - MARGIN - HEADER)
    pages, free = [], []
    for net in sorted(nets, key=lambda n: -max(n.bounds[2:])):
        _, _, w, h = net.bounds
        options = [(False, w + GAP, h + GAP), (True, h + GAP, w + GAP)]
        if not any(ow <= initial[2] and oh <= initial[3] for _, ow, oh in options):
            warnings.warn(f"P{net.spec.product} {net.box_type}: A3 인쇄 영역 초과 ({w:.1f} × {h:.1f} mm)",
                          stacklevel=2)
            continue
        for page_index, spaces in enumerate([*free, [initial]]):
            fits = [(sw * sh, i, rotated, ow, oh)
                    for i, (_, _, sw, sh) in enumerate(spaces) for rotated, ow, oh in options
                    if ow <= sw and oh <= sh]
            if fits:
                break
        if page_index == len(pages):
            free.append([initial])
            pages.append([])
        _, i, rotated, ow, oh = min(fits)
        x, y, sw, sh = free[page_index].pop(i)
        free[page_index].extend([(x + ow, y, sw - ow, oh), (x, y + oh, sw, sh - oh)])
        # 배치용 y는 위에서 아래로 늘고 PDF의 y는 아래에서 위로 늘어난다.
        bottom = PAGE[1] - HEADER - (y - MARGIN) - oh
        pages[page_index].append(Placement(net, x + GAP / 2, bottom + GAP / 2, rotated))
    return pages


def place(pdf: Canvas, placement: Placement) -> None:
    x0, y0, _, h = placement.net.bounds
    pdf.translate(placement.x + (h if placement.rotated else 0), placement.y)
    if placement.rotated:
        pdf.rotate(90)
    pdf.translate(-x0, -y0)


def draw_header(pdf: Canvas, page: int, count: int) -> None:
    y = PAGE[1] - MARGIN
    pdf.setFillGray(0)
    pdf.setStrokeGray(0)
    pdf.setFont("Helvetica-Bold", 3.6)
    pdf.drawString(MARGIN, y - 2, "OmniScan / A3 box dielines")
    pdf.setFont("Helvetica", 2.6)
    pdf.drawRightString(PAGE[0] - MARGIN, y - 2, f"ACTUAL SIZE  /  {page:02d} of {count:02d}")
    y -= 10
    pdf.setLineWidth(0.23)
    pdf.line(8, y, 21, y)
    pdf.drawString(24, y - 0.8, "Cut")
    pdf.setDash(1.5, 1.2)
    pdf.line(38, y, 51, y)
    pdf.setDash()
    pdf.drawString(54, y - 0.8, "Score and fold")
    pdf.drawString(83, y - 0.8, "Glue the long seam flap")
    x = PAGE[0] - MARGIN - 50
    pdf.line(x, y, x + 50, y)
    for tick in range(0, 51, 5):
        pdf.line(x + tick, y, x + tick, y + (2.3 if tick % 10 == 0 else 1.2))
    pdf.drawRightString(x - 3, y - 0.8, "50 mm")


def write_pdf(path: Path, pages: list[list[Placement]]) -> None:
    from reportlab.lib.units import mm
    from reportlab.pdfgen.canvas import Canvas

    pdf = Canvas(str(path), pagesize=tuple(value * mm for value in PAGE),
                 pageCompression=1, invariant=1, pdfVersion=(1, 4))
    pdf.setTitle("OmniScan / A3 box dielines")
    for page, placements in enumerate(pages, 1):
        pdf.scale(mm, mm)
        draw_header(pdf, page, len(pages))
        for placement in placements:
            pdf.saveState()
            place(pdf, placement)
            draw_net(pdf, placement.net)
            pdf.restoreState()
        pdf.showPage()
    pdf.save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="A3 PDF 경로")
    parser.add_argument("--stock-mm", type=float, default=0.4, help="종이 두께 (기본 0.4mm)")
    parser.add_argument("--box", action="append", metavar="상품:면[:변형]",
                        help=f"반복 지정 가능. 면 {', '.join(FACES)} / 변형 {', '.join(VARIANTS)}")
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    try:
        specs = []
        for selection in args.box or []:
            product, face, *variant = selection.split(":")
            spec = Spec(int(product), face, *variant)
            if spec.product not in config["products"] or spec.face not in FACES or spec.variant not in VARIANTS:
                raise ValueError(f"잘못된 상품·면·변형: {selection}")
            specs.append(spec)
        nets = [make_net(spec, config, args.stock_mm) for spec in (specs or default_specs(config))]
        for net in nets:
            face = net.spec.barcode_face
            fits = face != "none" and model.barcode_scale(*model.face_size_mm(face, net.size)) is not None
            if net.spec.variant in ("scratch", "wet") and not fits:
                raise ValueError(f"P{net.spec.product} {net.spec.variant}: 바코드가 들어가는 면을 골라야 합니다.")
            if face != "none" and not fits:
                warnings.warn(f"P{net.spec.product} {face}: 80% 바코드도 들어가지 않아 면에 인쇄하지 않습니다.")
        pages = pack(nets)
        if not pages:
            raise ValueError("A3 용지에 배치할 전개도가 없습니다.")
    except (TypeError, ValueError) as error:
        parser.error(str(error))
    write_pdf(args.output, pages)
    print(f"A3 {len(pages)}장 / 상자 {sum(map(len, pages))}개 / {args.output}")


if __name__ == "__main__":
    main()

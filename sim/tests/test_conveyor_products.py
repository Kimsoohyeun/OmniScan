"""움직이는 컨베이어 라인의 상품 DB: 신상품을 찍어 등록하기, 바코드를 못 읽은 박스를 외관으로 알아보기."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from omniscan_sim.config import load_config
from omniscan_sim.conveyor_task import PLACED, UNREAD, LineParams, run_line, summarize
from omniscan_sim.interfaces import BarcodeFace
from omniscan_sim.line_interfaces import EXCEPTION, NEW_PRODUCT, LineCell, ProductDesk
from omniscan_sim.product_db import (
    BARCODE_DAMAGE, HOLD, ITEM_DAMAGE, NEW, NORMAL, ProductDatabase, appearance, auto_label, barcode_of, iou, valid_barcode,
)
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import BoxSpec, conveyor_spawn_x, product_catalog
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_conveyor import FeedItem, generate_stream, make_line, resting_pose
from omniscan_sim.sim_products import make_database
from test_conveyor import PARAMS
from test_conveyor_scan import STATION, FakeScanLine

# ------------------------------------------------------------ 상품 DB (시뮬레이터 없이)


def picture(base, accent, part=0.25, size=40) -> np.ndarray:
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = base
    image[: int(size * part)] = accent
    return image


FULL = np.ones((40, 40), dtype=bool)


def test_barcode_has_a_valid_check_digit():
    assert barcode_of(3) == "2000000000039"  # Isaac Sim 쪽 상품 3과 같은 번호다
    assert all(valid_barcode(barcode_of(p)) for p in range(200))
    assert not valid_barcode("2000000000038") and not valid_barcode("00448000")


def test_appearance_ignores_brightness_but_not_colour():
    bright = appearance(picture((180, 140, 90), (40, 80, 170)), FULL)
    dark = appearance((picture((180, 140, 90), (40, 80, 170)) * 0.5).astype(np.uint8), FULL)
    other = appearance(picture((80, 110, 85), (210, 200, 150)), FULL)
    assert float(bright @ dark) > 0.95 and float(bright @ other) < 0.6
    assert appearance(picture((180, 140, 90), (40, 80, 170)), np.zeros((40, 40), dtype=bool)) is None


def test_auto_label_finds_the_box_and_leaves_out_its_shadow():
    empty = np.full((60, 60, 3), (120, 125, 130), dtype=np.uint8)
    image = empty.copy()
    image[10:30, 10:30] = (170, 90, 60)
    image[30:45, 10:30] = (empty[0, 0] * 0.6).astype(np.uint8)  # 그림자: 세 채널이 같은 비율로 어둡다
    truth = np.zeros((60, 60), dtype=bool)
    truth[10:30, 10:30] = True
    assert iou(auto_label(image, empty), truth) > 0.98


def test_database_identifies_by_look_only_among_boxes_of_the_same_size():
    a, b = picture((180, 140, 90), (40, 80, 170)), picture((80, 110, 85), (210, 200, 150))
    db = ProductDatabase(threshold=0.8)
    db.register(barcode_of(1), 1, (0.05, 0.04, 0.04), [appearance(a, FULL)])
    db.register(barcode_of(2), 2, (0.08, 0.04, 0.04), [appearance(b, FULL)])
    assert db.identify([appearance(a, FULL)], (0.04, 0.05, 0.04))[0] == 1  # 변의 순서는 상관없다
    assert db.identify([appearance(a, FULL)], (0.08, 0.04, 0.04))[0] is None  # 크기가 맞는 상품은 겉모습이 다르다
    assert db.identify([appearance(a, FULL)], (0.03, 0.03, 0.03)) == (None, 0.0)
    with pytest.raises(ValueError):
        db.register("123", 3, (0.05, 0.04, 0.04), [])


def test_judgement_rules():
    db = ProductDatabase()
    db.register(barcode_of(1), 1, (0.05, 0.04, 0.04), [])
    assert db.judge(barcode_of(1), None) == NORMAL and db.judge(barcode_of(1), None, damaged=True) == ITEM_DAMAGE
    assert db.judge(barcode_of(9), None) == NEW
    assert db.judge(None, 1) == BARCODE_DAMAGE and db.judge(None, None) == HOLD


# ------------------------------------------------------------ 작업 논리 (시뮬레이터 없이)


class FakeProductLine(FakeScanLine, ProductDesk):
    """상품 DB가 있는 라인. `product_of`는 박스의 상품, `known`은 처음부터 DB에 있는 상품, `shots`는 등록에 필요한 자세의 수다."""

    def __init__(self, boxes, destinations, faces, product_of, known, shots=2, poses=2, **kwargs):
        super().__init__(boxes, destinations, faces, **kwargs)
        self.product_of, self.known, self.shots, self.poses = product_of, set(known), shots, poses
        self.photos: dict[int, int] = {}
        self.looked: list[tuple[int, bool]] = []

    def destination(self, box_id):
        name = super().destination(box_id)
        return NEW_PRODUCT if name is not None and self.product_of[box_id] not in self.known else name

    def photograph(self, box_id):
        self.photos[box_id] = self.photos.get(box_id, 0) + 1
        if self.photos[box_id] >= self.shots:
            self.known.add(self.product_of[box_id])
        return self.product_of[box_id] in self.known

    def look(self, box_id, in_hand):
        self.looked.append((box_id, in_hand))

    def identify(self, box_id):
        return (self.product_of[box_id], 0.9) if any(i == box_id for i, _ in self.looked) else (None, 0.0)

    def pick_show_place(self, box, stamp, velocity, station, read, fallback, regrasp=False, show_all=False, glance=None):
        def poses():  # 놓을 자리를 알 때까지 자세를 바꿔 가며 보인다
            for _ in range(self.poses):
                target = read()
                if target is not None:
                    return target
            return None

        return super().pick_show_place(box, stamp, velocity, station, poses, fallback, regrasp, show_all)

    def cell(self) -> LineCell:
        return LineCell(
            clock=self.clock, perception=self, belt=self, sorter=self, pallets=self, picker=self, scanner=self, station=STATION, products=self
        )


def test_new_product_is_photographed_registered_and_then_treated_as_known():
    faces = {0: BarcodeFace.TOP, 1: BarcodeFace.TOP, 2: BarcodeFace.TOP}
    line = FakeProductLine({0: 0.1, 1: -0.4, 2: -0.9}, {0: "A", 1: "B", 2: "A"}, faces, {0: 1, 1: 3, 2: 3}, known={1}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    assert line.shown == [1] and line.photos == {1: 2}  # 첫 신상품만 들어 보이며 찍는다
    assert result.records[1].registered and result.records[1].new_product and result.records[1].read_by == "belt"
    assert not result.records[2].new_product  # 같은 상품이 다시 오면 아는 상품이다
    assert line.filled["A"] == [0, 2] and line.filled["B"] == [1]
    assert summarize(result, {i: 0.0 for i in range(3)}, {})["registered"] == 1


def test_new_product_with_a_hidden_barcode_is_read_and_registered_in_the_same_hold():
    line = FakeProductLine({0: 0.0}, {0: "B"}, {0: BarcodeFace.BOTTOM}, {0: 3}, known=(), hand_readable={0}, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    record = result.records[0]
    assert (record.outcome, record.destination, record.read_by, record.registered) == (PLACED, "B", "hand", True) and line.shown == [0]


def test_new_product_without_enough_photos_goes_to_the_exception_pad():
    line = FakeProductLine({0: 0.0}, {0: "B"}, {0: BarcodeFace.TOP}, {0: 3}, known=(), shots=9, reach=(-0.1, 0.22))
    result = run_line(line.cell(), PARAMS)
    record = result.records[0]
    assert (record.outcome, record.show_detail, record.registered) == (UNREAD, "new_product", False)
    assert line.filled[EXCEPTION] == [0] and record.identified is None  # 신상품인 것은 안다. 외관으로 알아보지 않는다


def test_new_product_is_set_aside_when_registration_is_off():
    line = FakeProductLine({0: 0.0}, {0: "B"}, {0: BarcodeFace.TOP}, {0: 3}, known=(), reach=(-0.1, 0.22))
    result = run_line(line.cell(), replace(PARAMS, register_new=False))
    assert line.shown == [] and line.photos == {} and line.filled[EXCEPTION] == [0]
    assert (result.records[0].outcome, result.records[0].show_detail) == (UNREAD, "new_product")


def test_box_with_an_unreadable_barcode_is_identified_by_its_look():
    faces = {0: BarcodeFace.BOTTOM, 1: BarcodeFace.TOP}
    line = FakeProductLine({0: 0.0, 1: -0.6}, {0: "A", 1: "B"}, faces, {0: 1, 1: 2}, known={1, 2}, reach=(-0.1, 0.22), belt_read_x=9.0)
    result = run_line(line.cell(), PARAMS)
    assert (0, True) in line.looked and (1, False) in line.looked  # 든 채로, 또는 집기 전에 벨트 위에서 봐 둔다
    assert [result.records[i].outcome for i in (0, 1)] == [UNREAD, UNREAD] and line.filled[EXCEPTION] == [0, 1]
    assert [result.records[i].identified for i in (0, 1)] == [1, 2] and result.records[0].similarity == 0.9


# ------------------------------------------------------------ 시뮬레이션

CLEAN = {"conveyor": {"defect": {"enabled": False}}}


@pytest.fixture(scope="module")
def cfg():
    return load_config("conveyor", CLEAN)


def test_products_do_not_change_the_rest_of_the_stream(cfg):
    off = load_config("conveyor", {"conveyor": {"defect": {"enabled": False}, "products": {"enabled": False}}})
    specs_on, feed_on = generate_stream(cfg, 4)
    specs_off, feed_off = generate_stream(off, 4)
    assert [replace(item, product=None) for item in feed_on] == feed_off and [replace(s, product=None) for s in specs_on] == specs_off
    types, catalog = cfg.conveyor.box_types, product_catalog(cfg)
    assert product_catalog(off) == {}
    for item, spec in zip(feed_on, specs_on):  # 상품은 박스 크기와 맞는다
        assert catalog[item.product].type == item.kind and tuple(types[item.kind].size) == spec.size


def test_share_of_new_products(cfg):
    catalog = product_catalog(cfg)
    items = [item for seed in range(40) for item in generate_stream(cfg, seed)[1]]
    fits = [i for i in items if i.kind in ("standard", "small", "tiny")]
    assert all(catalog[i.product].db for i in items if i.kind not in ("standard", "small", "tiny"))
    assert np.mean([not catalog[i.product].db for i in fits]) == pytest.approx(float(cfg.conveyor.products.new_share), abs=0.07)


def test_reference_photos_tell_the_registered_products_apart(cfg):
    db = make_database(cfg)
    assert sorted(db.looks) == sorted(p for p, item in product_catalog(cfg).items() if item.db) and db.added == []
    for product, looks in db.looks.items():
        assert len(looks) >= 12 and db.identify(looks[:3], db.sizes[product])[0] == product
        for other, others in db.looks.items():  # 크기를 보지 않아도 외관이 기준보다 덜 비슷하다
            if other != product:
                assert np.mean([max(float(a @ b) for b in others) for a in looks]) < db.threshold


def run_products(cfg, items):
    """(상품, 바코드 면, 불량) 목록을 넉넉한 간격으로 흘려보낸다."""
    specs, feed = [], []
    for i, (product, face, defect) in enumerate(items):
        size = tuple(float(v) for v in cfg.conveyor.box_types[product_catalog(cfg)[product].type].size)
        pos, quat = resting_pose(size, conveyor_spawn_x(cfg), 0.0, 0.3, False)
        specs.append(BoxSpec(id=i, size=size, mass=0.05, pos=pos, quat=quat, barcode_face=face, product=product))
        feed.append(FeedItem(i, 0.1 + 26.0 * i, "AB"[i % 2], defect=defect, product=product))
    with SimWorld(cfg, specs) as world:
        cell, conveyor, _ = make_line(world, feed)
        return run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0)), conveyor, cell.products


def test_new_product_is_registered_once_and_recognised_the_next_time(cfg):
    result, conveyor, desk = run_products(cfg, [(8, "top", ""), (8, "bottom", "")])
    first, second = result.records[0], result.records[1]
    assert (first.outcome, first.registered, first.destination) == (PLACED, True, "A")
    assert (second.outcome, second.registered, second.new_product, second.destination) == (PLACED, False, False, "B")
    assert conveyor.database.added == [8] and len(conveyor.database.looks[8]) >= int(cfg.conveyor.products.min_photos)
    assert min(desk.label_ious) > 0.85  # 사람이 칠하지 않은 라벨이 정답과 거의 같다


def test_photos_taken_before_the_barcode_is_read_count_for_registration(cfg):
    size = tuple(float(v) for v in cfg.conveyor.box_types.small.size)
    station = cfg.conveyor.scan.station
    spec = BoxSpec(id=0, size=size, mass=0.05, pos=(station.center[0], station.center[1], float(cfg.motion.approach_height)), quat=(1.0, 0.0, 0.0, 0.0), product=8)
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, _ = make_line(world, [FeedItem(0, 0.0, "A", product=8)])
        world.put_box(0, spec.pos, spec.quat)
        cell.products.look(0, True)  # 첫 자세에서는 읽히지 않았다
        assert conveyor.database.added == []
        assert cell.products.photograph(0)  # 다음 자세에서 읽혔다. 두 자세의 사진을 합쳐 등록한다
        assert conveyor.database.added == [8] and len(conveyor.database.looks[8]) == 2 * len(station.cameras)


def test_damaged_barcode_is_identified_by_look_if_the_product_is_known(cfg):
    faulty = load_config("conveyor")
    result, conveyor, _ = run_products(faulty, [(2, "top", "barcode"), (8, "top", "barcode"), (2, "bottom", "barcode")])
    assert [result.records[i].outcome for i in range(3)] == [UNREAD] * 3
    assert [result.records[i].identified for i in range(3)] == [2, None, 2]  # 8번은 DB에 없는 상품이다. 모른다고 해야 맞다


def test_new_product_is_registered_on_the_flip_plate():
    flip = load_config("conveyor", {"conveyor": {"defect": {"enabled": False}, "scan": {"hidden": "flip"}}})
    result, conveyor, desk = run_products(flip, [(8, "top", ""), (3, "bottom", ""), (8, "side", "")])
    assert [result.records[i].outcome for i in range(3)] == [PLACED] * 3
    assert [result.records[i].registered for i in range(3)] == [True, True, False]  # 받침 카메라로 찍어 등록하고, 다시 온 것은 안다
    assert conveyor.database.added == [8, 3]
    # 어두운 벨트를 배경으로 어두운 상품을 찍은 한 장은 색 차이가 작아 일부만 잡힌다
    assert np.mean(desk.label_ious) > 0.9 and min(desk.label_ious) > 0.6


def test_line_without_registration_expects_new_products_on_the_exception_pad():
    off = load_config("conveyor", {"conveyor": {"defect": {"enabled": False}, "products": {"register": False}}})
    result, conveyor, _ = run_products(off, [(9, "top", "")])
    assert conveyor.expected(0) == EXCEPTION and result.records[0].outcome == UNREAD and conveyor.database.added == []

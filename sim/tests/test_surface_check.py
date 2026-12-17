"""영상으로 하는 겉면 파손 검사: 면을 펴서 같은 상품의 등록 사진과 견준다."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from omniscan_sim.config import load_config
from omniscan_sim.conveyor_task import PLACED, LineParams, run_line
from omniscan_sim.line_interfaces import DEFECT
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scene import BoxSpec, conveyor_spawn_x, conveyor_tunnel_x, product_catalog
from omniscan_sim.sim_backend import SimWorld
from omniscan_sim.sim_conveyor import FeedItem, make_line, resting_pose
from omniscan_sim.sim_surface import ImageDamageSpotter
from omniscan_sim.surface_check import damage_score

LIMIT, THRESHOLD = 18.0, 0.01


# ------------------------------------------------------------ 견주기 (시뮬레이터 없이)


def carton(rng, rows=40, cols=60, noise=3.0) -> np.ndarray:
    """주황 바탕에 회색 띠가 있는 편 면."""
    face = np.empty((rows, cols, 3))
    face[:] = (220, 120, 40)
    face[12:28] = (150, 150, 155)
    return np.clip(face + rng.normal(0.0, noise, face.shape), 0, 255)


def test_a_clean_face_matches_its_reference_even_with_uneven_light_and_a_small_shift():
    rng = np.random.default_rng(0)
    ref, good = carton(rng), np.ones((40, 60), bool)
    assert damage_score(carton(rng), good, [(ref, good)], LIMIT) == pytest.approx(0.0, abs=1e-3)
    darker = carton(rng) * np.linspace(0.7, 1.0, 60)[None, :, None]  # 한쪽이 30% 어둡다
    assert damage_score(darker, good, [(ref, good)], LIMIT) < THRESHOLD
    shifted = np.roll(carton(rng), 2, axis=0)  # 펼 때 2픽셀 어긋났다
    assert damage_score(shifted, good, [(ref, good)], LIMIT) < THRESHOLD


def test_a_dark_mark_on_the_face_is_damage():
    rng = np.random.default_rng(1)
    ref, good = carton(rng), np.ones((40, 60), bool)
    damaged = carton(rng)
    damaged[2:10, 40:52] = (90, 25, 25)  # 면의 4%쯤
    score = damage_score(damaged, good, [(ref, good)], LIMIT)
    assert score > THRESHOLD and score == pytest.approx(96 / 2400, abs=0.02)


def test_the_reference_may_be_turned_and_too_little_of_the_face_is_not_judged():
    rng = np.random.default_rng(2)
    ref, good = carton(rng), np.ones((40, 60), bool)
    turned = np.rot90(carton(rng), 2)  # 같은 면을 반대로 놓았다
    assert damage_score(turned, good, [(ref, good)], LIMIT) < THRESHOLD
    hidden = good.copy()
    hidden[:, 20:] = False  # 3분의 1만 보인다
    assert damage_score(carton(rng), hidden, [(ref, good)], LIMIT, min_seen=0.4) is None
    assert damage_score(carton(rng), good, [], LIMIT) is None  # 견줄 사진이 없다


# ------------------------------------------------------------ 시뮬레이션


@pytest.fixture(scope="module")
def cfg():
    return load_config("conveyor", {"conveyor": {"defect": {"check": "image"}}})


def product_box(cfg, product: int, barcode: str, damage: str | None, box_id: int = 0) -> BoxSpec:
    size = tuple(float(v) for v in cfg.conveyor.box_types[product_catalog(cfg)[product].type].size)
    pos, quat = resting_pose(size, conveyor_spawn_x(cfg), 0.0, 0.0, False)
    return BoxSpec(id=box_id, size=size, mass=0.05, pos=pos, quat=quat, barcode_face=barcode, damage_face=damage, product=product)


def test_image_check_finds_damage_on_the_face_it_sees_and_leaves_good_boxes_alone(cfg):
    """상단 카메라 아래(터널 그늘을 벗어난 자리)에 읽힌 박스 셋: 윗면 파손, 정상, 아랫면 파손."""
    specs = [product_box(cfg, 2, "end", face, i) for i, face in enumerate(("top", None, "bottom"))]
    with SimWorld(cfg, specs) as world:
        feed = [FeedItem(i, 100.0 + i, "A", defect="item" if specs[i].damage_face else "", product=2) for i in range(3)]
        cell, conveyor, _ = make_line(world, feed)
        spotter = cell.scanner.spotter
        assert isinstance(spotter, ImageDamageSpotter)
        start = conveyor_tunnel_x(cfg)[1] + 0.05
        for i in range(3):
            world.put_box(i, (start + 0.07 * i, 0.0, specs[i].size[2] / 2.0 + 0.001), (1.0, 0.0, 0.0, 0.0))
            conveyor.read_at[i] = (0.0, "belt")  # 바코드를 읽어 상품을 안다
        world.step(50)
        seen = [spotter.look(i, world.camera.name, world.camera.position, "belt") for i in range(3)]
        assert seen == [True, False, False]
        assert [check["box"] for check in spotter.checks if check["score"] and check["score"] > THRESHOLD] == [0]


def test_damage_seen_before_the_barcode_is_read_is_judged_once_the_product_is_known(cfg):
    """바코드가 아랫면이라 벨트 위에서는 상품을 모른다. 찍어 둔 윗면을 판독 자리에서 읽은 뒤에 견준다."""
    spec = product_box(cfg, 2, "bottom", "top")
    with SimWorld(cfg, [spec]) as world:
        cell, conveyor, _ = make_line(world, [FeedItem(0, 0.1, "A", defect="item", product=2)])
        result = run_line(cell, LineParams.from_config(cfg), policy=make_policy("rule", cfg, 0))
        record = result.records[0]
        assert 0 in conveyor.read_at and conveyor.defect_found[0][1].startswith("hand")
        assert (record.outcome, record.destination) == (PLACED, DEFECT)
        found = [check for check in cell.scanner.spotter.checks if check["score"] and check["score"] > THRESHOLD]
        assert found and all(check["taken"] == "belt" and check["damaged_face"] for check in found)

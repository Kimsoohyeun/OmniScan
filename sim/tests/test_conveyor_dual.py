"""두 팔 벨트 라인: 함께 돌리기(Lockstep), 출고(벨트 끝으로 내보내기), Arm 1의 떼어 놓기, 읽힘 표시."""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from helpers import fake_box, fake_observation
from omniscan_sim.config import load_config, set_by_path
from omniscan_sim.conveyor_task import SingulateParams, free_spot
from omniscan_sim.interfaces import PlaceTarget
from omniscan_sim.line_interfaces import EXCEPTION
from omniscan_sim.push_policy import make_policy
from omniscan_sim.scan_display import ScanDisplay
from omniscan_sim.scene import DECOR_GROUP, active_pallets, camera_rig_names, ships_out
from omniscan_sim.sim_backend import Lockstep, SimWorld
from omniscan_sim.sim_conveyor import generate_stream, is_dual, make_dual_line, run_dual


def dual_config(count: int = 6):
    overrides: dict = {}
    set_by_path(overrides, "conveyor.count", count)
    return load_config("conveyor_dual", overrides)


# ------------------------------------------------------------ 함께 돌리기


def test_lockstep_advances_both_jobs_on_one_clock():
    cfg = load_config("conveyor")
    with SimWorld(cfg, []) as world:
        dt = world.model.opt.timestep
        seen: dict[str, list[float]] = {"a": [], "b": []}

        def job(name: str, chunk: int, times: int):
            def run():
                for _ in range(times):
                    world.step(chunk)
                    seen[name].append(round(float(world.data.time) / dt))
                return name
            return run

        start = round(float(world.data.time) / dt)
        assert Lockstep(world).run([job("a", 10, 3), job("b", 25, 1)]) == ["a", "b"]
        assert [t - start for t in seen["a"]] == [10, 20, 30]  # 다른 팔이 기다리는 동안에도 자기 걸음만큼씩 간다
        assert [t - start for t in seen["b"]] == [25]
        assert round(float(world.data.time) / dt) - start == 30
        assert world.lockstep is None


def test_lockstep_stops_all_jobs_on_error():
    cfg = load_config("conveyor")
    with SimWorld(cfg, []) as world:
        def broken():
            world.step(5)
            raise ValueError("팔이 멈췄다")

        def long():
            for _ in range(1000):
                world.step(10)

        with pytest.raises(ValueError, match="팔이 멈췄다"):
            Lockstep(world).run([long, broken])


# ------------------------------------------------------------ 설정과 출고


def test_dual_config_has_two_arms_and_ships_good_boxes():
    cfg = dual_config()
    assert is_dual(cfg) and ships_out(cfg)
    assert set(active_pallets(cfg)) == {"OUT"}  # 한 팔 라인의 팔레트 A, B는 지웠다
    assert not is_dual(load_config("conveyor"))
    arm1, arm2 = (float(cfg.arms[a].base_pos[0]) for a in ("arm1", "arm2"))
    assert arm1 < float(cfg.conveyor.dual.handoff) < arm2  # Arm 1이 상류, Arm 2가 하류
    assert float(cfg.conveyor.dual.arm1_limit) < float(cfg.conveyor.dual.handoff)


def test_ship_slot_is_a_free_spot_on_the_belt():
    cfg = dual_config()
    specs, feed = generate_stream(cfg, 0)
    with SimWorld(cfg, specs) as world:
        _, _, conveyor, pallets = make_dual_line(world, feed, seed=0)
        assert pallets.ships("OUT") and not pallets.ships(EXCEPTION) and not pallets.ships(None)
        body = feed[0].box_id
        world.put_box(body, (0.13, 0.0, specs[body].size[2] / 2.0 + 0.001), (1.0, 0.0, 0.0, 0.0))
        slot = pallets.next_slot("OUT")
        assert slot.target.center != (0.13, 0.0)  # 박스가 있는 자리는 피한다
        pallets.commit(slot, body)
        assert not any(pallets.filled.values())  # 벨트가 실어 가므로 자리를 채우지 않는다
        assert "OUT" not in pallets.shipped
        assert mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, "pallet_OUT") < 0  # 출고에는 팔레트를 두지 않는다


def test_free_spot_avoids_boxes_that_will_arrive():
    cfg = dual_config()
    params = SingulateParams.from_config(cfg)
    first = params.spots[0]
    lifted = fake_box(1, first[0] - 0.3, 0.0, size=(0.06, 0.04, 0.03), z_bottom=0.04, graspable=True, reason="")
    # 놓을 때(`place_lead` 뒤) 첫 후보 자리에 올 박스
    coming = fake_box(2, first[0] - 0.03 * params.place_lead, first[1], size=(0.08, 0.04, 0.04))
    target = free_spot(fake_observation([lifted, coming]), lifted, (0.03, 0.0), params)
    assert isinstance(target, PlaceTarget) and target.center != first
    alone = free_spot(fake_observation([lifted]), lifted, (0.03, 0.0), params)
    assert alone.center == first


# ------------------------------------------------------------ 두 팔로 한 번 돌리기


@pytest.fixture(scope="module")
def dual_run():
    """박스 6개를 두 팔 라인으로 처리하고, 읽힘 표시를 함께 돌린다."""
    cfg = dual_config(6)
    specs, feed = generate_stream(cfg, 0)
    with SimWorld(cfg, specs) as world:
        cell1, cell2, conveyor, pallets = make_dual_line(world, feed, seed=0)
        display = ScanDisplay(world, conveyor)
        scene = mujoco.MjvScene(world.model, maxgeom=200)
        state = {"n": 0, "beams": 0, "lit": 0}

        def watch(_world):
            state["n"] += 1
            if state["n"] % 50:
                return
            display.step()
            scene.ngeom = 0
            display.draw_beams(scene)
            state["beams"] = max(state["beams"], scene.ngeom)
            state["lit"] = max(state["lit"], sum(world.model.geom_rgba[led, 1] > 0.8 for led in display.leds.values()))

        world.step_hooks.append(watch)
        result, arm1 = run_dual(world, cell1, cell2, policy=make_policy("rule", cfg, 0))
        yield {
            "cfg": cfg, "feed": feed, "result": result, "arm1": arm1, "conveyor": conveyor, "display": display, "state": state,
            "led_count": len(display.leds),
        }


def test_dual_line_finishes_and_ships_read_boxes(dual_run):
    conveyor, result = dual_run["conveyor"], dual_run["result"]
    assert result.stop_reason == "done"
    fed = set(conveyor.fed_at)
    assert len(fed) == 6
    for box in fed:  # 모든 박스가 어딘가로 갔다: 벨트 끝으로 나갔거나, 팔이 받침에 놓았다
        record = result.records.get(box)
        assert box in conveyor.exited or (record is not None and record.outcome in ("placed", "unread")), box
    shipped = [b for b in conveyor.exited if b in conveyor.read_at]
    assert len(shipped) >= 4
    # 위에서 읽힌 정상품은 Arm 2가 건드리지 않아도 나간다. 집은 박스는 들어 보이거나(읽기·검사) 받침에 놓은 것뿐이다
    assert all(r.shown or r.destination in ("defect", None) for r in result.records.values())


def test_arm1_separates_boxes_upstream(dual_run):
    arm1 = dual_run["arm1"]
    assert arm1.unstacked >= 1  # 시드 0의 앞 여섯 개에는 나란히 붙어 오는 박스가 있다
    assert all(event["arm"] == "arm1" for event in arm1.events)
    assert all(event["to"][0] <= float(dual_run["cfg"].conveyor.dual.arm1_limit) for event in arm1.events if "to" in event)


def test_scan_display_shows_reads(dual_run):
    display, conveyor = dual_run["display"], dual_run["conveyor"]
    assert display.counts["belt"] + display.counts["hand"] >= len(conveyor.read_at) - 1
    assert dual_run["state"]["beams"] >= 1  # 읽은 카메라에서 바코드까지 빛줄기를 그렸다
    assert dual_run["state"]["lit"] >= 1  # 읽은 카메라의 상태등이 켜졌다
    assert dual_run["led_count"] >= 4  # 상단 카메라와 판독 카메라 셋
    flash = display.inset
    assert flash is not None and flash.image is not None and flash.image.shape[2] == 3


def test_camera_rigs_are_hidden_from_perception_renders():
    cfg = dual_config()
    with SimWorld(cfg, []) as world:
        body, led = camera_rig_names("top")
        geom = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, body)
        assert geom >= 0 and world.model.geom_group[geom] == DECOR_GROUP
        assert world.model.geom_contype[geom] == 0
        default = mujoco.MjvOption()
        assert not default.geomgroup[DECOR_GROUP]  # 인지와 판독에 쓰는 렌더(기본 설정)에는 나오지 않는다
        ids = world.render_geom_ids("scan_bottom")
        rigs = [mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in camera_rig_names("scan_side_y")]
        assert not np.isin(ids, rigs).any()

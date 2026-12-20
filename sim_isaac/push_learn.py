"""Arm 1 밀기 점수 모델(push_scorer.py)의 학습 데이터 만들기, 학습, 오프라인 평가. Isaac 없이 numpy와 torch만 쓴다.

계획 전용 반복(물리 없음, 근사):
- 집기: 집을 수 있는 박스 중 가장 높은 것을 줄 자리에 반듯이 옮긴다. 자리가 없으면 가장 하류의 줄 선 박스를 내보낸다
  (--stage1-only의 '하류로 배출'과 같다).
- 밀기: 박스를 밀 방향으로 그대로 평행 이동한다. 실제로는 돌거나 이웃을 끌고 갈 수 있다.
- 막힘: 사람이 가장 상류의 줄 서지 않은 박스를 치운다 (KPI 사람 개입 규칙).

라벨: 밀기가 필요한 상태에서 후보마다 '그 밀기 뒤 기존 규칙으로 끝까지 갔을 때 줄 세운 박스 수 - 2 x 사람이 치운 박스 수'.
같은 상태 안의 평균을 빼서(어드밴티지) 상태의 난이도와 밀기의 좋고 나쁨을 나눈다.

    python sim_isaac/push_learn.py data --seeds 2000-2059 --workers 6 --out sim_isaac/out/push_learn/data.npz
    python sim_isaac/push_learn.py train --data sim_isaac/out/push_learn/data.npz --out sim_isaac/out/push_learn/push_model.pt
    python sim_isaac/push_learn.py eval --seeds 100-119 --model sim_isaac/out/push_learn/push_model.pt
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cell_logic import Box, moved
from config import load_config
from push_scorer import FEATURES, PushScorer, features, make_net
from replay_rgbd import Replay
from trials import make_pile, seeds_of

HUMAN_COST = 2.0  # 사람이 치운 박스 하나를 줄 세운 박스 몇 개만큼 나쁘게 볼지
MAX_STEPS = 40  # 한 더미에서 계획 반복 최대 수
CANDS_PER_STATE = 16  # 한 상태에서 롤아웃할 밀기 후보 수 (집기가 늘어나는 후보는 모두, 나머지는 무작위)
EXPLORE = 0.3  # 데이터를 만들 때 규칙 대신 무작위 후보로 진행할 확률 (규칙이 가지 않는 상태도 보려고)


class PlanSim(Replay):
    """기본 구성 재생기(Replay)의 Stage 1 판단을 정답 박스 배치로 쓴다."""

    perception = "gt"

    def __init__(self, cfg, *, lookahead=0, clear=None, scorer=None):
        super().__init__(dict(cfg, equipment_profile="basic"))
        self.push_lookahead, self.grasp_clear, self.push_scorer = lookahead, clear, scorer
        self._prep_pushes = 0
        self._perc_layer = {}


def boxes_of(cfg, pile) -> list[Box]:
    z0 = cfg["plane_height"]
    out = []
    for i, e in enumerate(pile):
        size = tuple(float(v) for v in cfg["box_types"][e["type"]])
        c, s = math.cos(math.radians(e["yaw"])), math.sin(math.radians(e["yaw"]))
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        out.append(Box(f"pile{i}", e["product"], np.array([*e["xy"], z0 + size[2] / 2 + e["layer"] * 40.0]), rot, size))
    return out


def lined_box(pl: PlanSim, b: Box, x: float) -> Box:
    h = b.dims[2]
    return Box(b.id, b.product, np.array([x, 0.0, pl.z0 + h / 2]), np.eye(3), (b.dims[0], b.dims[1], h))


def todo_of(pl: PlanSim, boxes: list[Box]) -> list[Box]:
    state = pl.lined_up(boxes)
    return [b for b in boxes if not state[b.id]]


def apply_push(boxes: list[Box], p) -> list[Box]:
    return [moved(o, p.direction * p.distance) if o.id == p.box_id else o for o in boxes]


def step(pl: PlanSim, boxes: list[Box], tally: dict, push=None) -> list[Box] | None:
    """규칙으로 한 번 움직인다. push를 주면 밀기가 필요한 상태에서 그 밀기를 한다. 끝났으면 None."""
    todo = todo_of(pl, boxes)
    if not todo:
        return None
    if push is None:
        pick = [b for b in todo if pl.arm1_grasps(b, boxes)]
        if pick:
            b = max(pick, key=lambda o: o.top)
            x = pl.free_slot(boxes, b.id)
            if x is None:
                ready = [o for o in boxes if o.id not in {t.id for t in todo}]
                if not ready:
                    tally["human"] += 1
                    return [o for o in boxes if o.id != b.id]
                out = max(ready, key=lambda o: o.center[0])
                tally["exported"] += 1
                return [o for o in boxes if o.id != out.id]
            tally["lined"] += 1
            return [lined_box(pl, o, x) if o.id == b.id else o for o in boxes]
        opts = pl.push_options(boxes, todo)
        push = opts[0] if opts else None
    if push is not None:
        tally["pushes"] += 1
        if push.gain < 1:
            pl._prep_pushes += 1
            tally["prep"] += 1
        return apply_push(boxes, push)
    tally["human"] += 1
    up = min(todo, key=lambda o: o.center[0])
    return [o for o in boxes if o.id != up.id]


def episode(pl: PlanSim, boxes: list[Box], max_steps: int = MAX_STEPS) -> dict:
    tally = dict(lined=0, human=0, pushes=0, prep=0, exported=0, steps=0)
    for _ in range(max_steps):
        nxt = step(pl, boxes, tally)
        if nxt is None:
            break
        boxes = nxt
        tally["steps"] += 1
    tally["left"] = len(todo_of(pl, boxes)) if boxes else 0
    return tally


def value(t: dict) -> float:
    return t["lined"] - HUMAN_COST * (t["human"] + t["left"])


def needs_push(pl: PlanSim, boxes: list[Box], todo: list[Box]) -> bool:
    return bool(todo) and not any(pl.arm1_grasps(b, boxes) for b in todo)


def _data_one(job) -> dict:
    density, seed = job
    cfg = load_config("workcell_line.yaml")
    rng = np.random.default_rng(seed * 7 + (0 if density == "mid" else 1))
    pl = PlanSim(cfg)
    boxes = boxes_of(cfg, make_pile(seed, cfg, density=density))
    xs, ys, groups, t0 = [], [], [], time.time()
    tally = dict(lined=0, human=0, pushes=0, prep=0, exported=0, steps=0)
    for k in range(MAX_STEPS):
        todo = todo_of(pl, boxes)
        if not todo:
            break
        chosen = None
        if needs_push(pl, boxes, todo):
            cands = pl.push_options(boxes, todo, keep_zero=True)
            if cands:
                good = [c for c in cands if c.gain >= 1]
                rest = [c for c in cands if c.gain < 1]
                pick = list(rng.choice(len(rest), size=min(len(rest), max(0, CANDS_PER_STATE - len(good))), replace=False)) if rest else []
                cands = good + [rest[i] for i in pick]
                vals = []
                for c in cands:
                    sim = PlanSim(cfg)
                    sim._prep_pushes = pl._prep_pushes
                    vals.append(value(episode(sim, apply_push(boxes, c))))
                group = f"{density}-{seed}-{k}"
                for c, v in zip(cands, vals):
                    xs.append(features(pl, boxes, todo, c))
                    ys.append(v)
                    groups.append(group)
                if rng.random() < EXPLORE:
                    chosen = cands[int(rng.integers(len(cands)))]
        nxt = step(pl, boxes, tally, push=chosen)
        if nxt is None:
            break
        boxes = nxt
    return dict(x=xs, y=ys, g=groups, seed=seed, density=density, sec=time.time() - t0)


def cmd_data(a) -> None:
    jobs = [(d, s) for s in seeds_of(a.seeds) for d in a.densities.split(",")]
    xs, ys, gs, t0 = [], [], [], time.time()
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_data_one, jobs):
            xs += r["x"]
            ys += r["y"]
            gs += r["g"]
            print(f"[데이터] {r['density']} seed {r['seed']}: 후보 {len(r['y'])}개, {r['sec']:.0f}s (누적 {len(ys)}개, {time.time() - t0:.0f}s)", flush=True)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=np.array(xs, np.float32).reshape(-1, len(FEATURES)), y=np.array(ys, np.float32), g=np.array(gs))
    print(f"[데이터] {out}: 후보 {len(ys)}개, 상태 {len(set(gs))}개")


def _advantage(y: np.ndarray, g: np.ndarray) -> np.ndarray:
    adv = np.empty_like(y)
    for k in np.unique(g):
        m = g == k
        adv[m] = y[m] - y[m].mean()
    return adv


def _rank_stats(pred: np.ndarray, y: np.ndarray, g: np.ndarray) -> dict:
    """상태마다 모델이 고른 후보가 가장 좋은 후보인지, 가장 좋은 후보보다 얼마나 나쁜지 (후보가 2개 이상이고 값이 다른 상태만)."""
    hit, regret, base_regret, n = 0, [], [], 0
    for k in np.unique(g):
        m = np.where(g == k)[0]
        if len(m) < 2 or np.ptp(y[m]) == 0:
            continue
        n += 1
        best = y[m].max()
        choice = m[int(np.argmax(pred[m]))]
        hit += y[choice] == best
        regret.append(best - y[choice])
        base_regret.append(best - y[m].mean())
    return dict(states=n, top1=hit / max(1, n), regret=float(np.mean(regret)) if regret else 0.0,
                random_regret=float(np.mean(base_regret)) if base_regret else 0.0)


def cmd_train(a) -> None:
    import torch

    d = np.load(a.data)
    x, y, g = d["x"], d["y"], d["g"]
    adv = _advantage(y, g)
    states = np.unique(g)
    rng = np.random.default_rng(0)
    val_states = set(rng.choice(states, size=max(1, len(states) // 5), replace=False))
    val = np.array([k in val_states for k in g])
    mean, std = x[~val].mean(0), x[~val].std(0) + 1e-6
    net = make_net(len(FEATURES), a.hidden)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.from_numpy((x - mean) / std)
    yt = torch.from_numpy(adv)
    tr = torch.from_numpy(np.where(~val)[0])
    best, best_state = math.inf, None
    for epoch in range(a.epochs):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = torch.nn.functional.mse_loss(net(xt[idx]).squeeze(-1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(xt).squeeze(-1).numpy()
        vl = float(np.mean((pred[val] - adv[val]) ** 2))
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in net.state_dict().items()}
        if epoch % 20 == 0 or epoch == a.epochs - 1:
            print(f"[학습] epoch {epoch}: 검증 MSE {vl:.3f} (최고 {best:.3f})", flush=True)
    net.load_state_dict(best_state)
    with torch.no_grad():
        pred = net(xt).squeeze(-1).numpy()
    gain_rule = x[:, FEATURES.index("gain")] * 100 + x[:, FEATURES.index("free_after")]  # 규칙: 바로 늘어나는 집기 수가 큰 것부터
    report = dict(samples=int(len(y)), states=int(len(states)), val_mse=best,
                  val_model=_rank_stats(pred[val], y[val], g[val]), val_rule=_rank_stats(gain_rule[val], y[val], g[val]))
    print("[학습] 검증 상태:", json.dumps(report, ensure_ascii=False))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=best_state, mean=mean, std=std, features=list(FEATURES), hidden=a.hidden, report=report), out)
    out.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[학습] {out}")


def _eval_one(job) -> dict:
    density, seed, variant, model = job
    cfg = load_config("workcell_line.yaml")
    kw = dict(look=dict(lookahead=1), model=dict(scorer=PushScorer(model) if model else None)).get(variant, {})
    pl = PlanSim(cfg, **kw)
    t0 = time.time()
    t = episode(pl, boxes_of(cfg, make_pile(seed, cfg, density=density)))
    return dict(density=density, seed=seed, variant=variant, sec=time.time() - t0, **t)


def cmd_eval(a) -> None:
    variants = a.variants.split(",")
    jobs = [(d, s, v, a.model) for d in a.densities.split(",") for v in variants for s in seeds_of(a.seeds)]
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(_eval_one, jobs):
            rows.append(r)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for d in a.densities.split(","):
        for v in variants:
            rs = [r for r in rows if r["density"] == d and r["variant"] == v]
            s = {k: sum(r[k] for r in rs) for k in ("lined", "human", "left", "pushes", "prep")}
            print(f"[평가] {d} {v}: 줄 세움 {s['lined']}, 사람이 치움 {s['human']}, 남음 {s['left']}, 밀기 {s['pushes']} (준비 {s['prep']}), "
                  f"더미당 {np.mean([r['sec'] for r in rs]):.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    p = sub.add_parser("data")
    p.add_argument("--seeds", default="2000-2059")
    p.add_argument("--densities", default="mid,high")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="sim_isaac/out/push_learn/data.npz")
    p = sub.add_parser("train")
    p.add_argument("--data", default="sim_isaac/out/push_learn/data.npz")
    p.add_argument("--out", default="sim_isaac/out/push_learn/push_model.pt")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--hidden", type=int, default=64)
    p = sub.add_parser("eval")
    p.add_argument("--seeds", default="100-119")
    p.add_argument("--densities", default="mid,high")
    p.add_argument("--variants", default="base,look,model")
    p.add_argument("--model", default="")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", default="sim_isaac/out/push_learn/eval.json")
    a = ap.parse_args()
    {"data": cmd_data, "train": cmd_train, "eval": cmd_eval}[a.what](a)


if __name__ == "__main__":
    main()

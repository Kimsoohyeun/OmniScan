"""배치 설정 읽기. Isaac Sim 없이도 쓸 수 있게 따로 둔다."""

from __future__ import annotations

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
KNOWN = (0, 1, 2)  # DB에 등록된 상품 (설정에 products 표가 없을 때)


def load_config(name: str = "workcell.yaml") -> dict:
    """배치 설정을 읽는다. base가 있으면 그 파일을 먼저 읽고, 이 파일의 항목으로 같은 항목을 통째로 바꾼다 (null이면 없앤다)."""
    own = yaml.safe_load((HERE / name).read_text(encoding="utf-8"))
    base = own.pop("base", None)
    if base is None:
        return own
    cfg = load_config(base)
    for key, value in own.items():
        if value is None:
            cfg.pop(key, None)
        else:
            cfg[key] = value
    return cfg


def box_size(cfg: dict, entry: dict) -> list[float]:
    """더미 항목의 박스 크기. type이 있으면 box_types에서, 없으면 box.size."""
    return list(cfg["box_types"][entry["type"]]) if entry.get("type") else list(cfg["box"]["size"])


def product_size(cfg: dict, product: int) -> list[float]:
    """상품의 박스 크기 (상품마다 하나). products 표가 있으면 거기서, 없으면 더미에 나온 크기, 그것도 없으면 box.size."""
    table = cfg.get("products") or {}
    if product in table:
        return list(cfg["box_types"][table[product]["type"]])
    return next((box_size(cfg, b) for b in cfg.get("pile", []) if b["product"] == product), list(cfg["box"]["size"]))


def known_products(cfg: dict) -> tuple[int, ...]:
    """처음부터 DB에 있는 상품. 설정의 products 표에서 db가 참인 것, 표가 없으면 KNOWN."""
    table = cfg.get("products")
    return tuple(p for p, v in table.items() if v.get("db")) if table else KNOWN

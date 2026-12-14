"""배치 설정 읽기. Isaac Sim 없이도 쓸 수 있게 따로 둔다."""

from __future__ import annotations

from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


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

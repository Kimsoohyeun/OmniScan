"""설정 파일 읽기. 숫자는 코드에 박지 않고 `configs/` 아래의 파일에 둔다.

설정 파일 맨 위에 `base: default.yaml`처럼 적으면 그 파일을 먼저 읽고 그 위에 덮어쓴다.
값을 `null`로 덮어쓰면 그 항목을 쓰지 않는다는 뜻이다(예: `arms: {arm2: null}`).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIG_DIR, DEFAULT_CONFIG


class Config(dict):
    """`cfg.surface.friction`처럼 점으로 읽을 수 있는 dict."""

    def __getattr__(self, key: str) -> Any:
        try:
            value = self[key]
        except KeyError as error:
            raise AttributeError(key) from error
        return Config(value) if isinstance(value, dict) and not isinstance(value, Config) else value

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Config({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


def _merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def config_path(name: str | Path | None) -> Path:
    """`tray` 같은 이름이나 경로를 설정 파일 경로로 바꾼다. 없으면 기본 설정이다."""
    if name is None:
        return DEFAULT_CONFIG
    path = Path(name)
    if path.suffix:
        return path
    return CONFIG_DIR / f"{name}.yaml"


def _read(path: Path, depth: int = 0) -> dict:
    if depth > 5:
        raise ValueError(f"설정 파일의 base가 서로를 가리킨다: {path}")
    with open(path, encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    base = raw.pop("base", None)
    if base:
        raw = _merge(_read(Path(path).parent / str(base), depth + 1), raw)
    return raw


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """설정을 읽는다. `overrides`는 같은 구조의 dict로 일부 값만 바꾼다."""
    raw = _read(config_path(path))
    if overrides:
        _merge(raw, copy.deepcopy(overrides))
    return _wrap(raw)


def set_by_path(overrides: dict, dotted: str, value: Any) -> dict:
    """`"surface.friction"` 같은 경로로 덮어쓸 값을 넣는다."""
    node = overrides
    keys = dotted.split(".")
    for key in keys[:-1]:
        node = node.setdefault(key, {})
    node[keys[-1]] = value
    return overrides

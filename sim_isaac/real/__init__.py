"""실물 장비 제어 패키지 (컨베이어 벨트·턴테이블 시리얼 드라이버 등).

``python -m real.motion`` 실행 시 runpy 경고를 피하기 위해 심볼은 지연 불러오기한다.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "BeltCalibration",
    "BeltMoveEstimate",
    "CalibrationError",
    "DeviceCommandError",
    "FirmwareInfo",
    "HomingError",
    "MotionConfig",
    "MotionController",
    "MotionError",
    "MotionStatus",
    "MotionStoppedError",
    "MotionTimeoutError",
    "NotHomedError",
    "ProtocolError",
    "TurntableConfig",
    "WrongDeviceError",
    "compute_checksum",
    "decode_frame",
    "encode_frame",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = import_module(".motion", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

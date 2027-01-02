"""LeRobot `register_third_party_plugins()`용 Orbbec Astra S 카메라 플러그인 진입점."""

from __future__ import annotations

from pathlib import Path
import sys

_SIM_ISAAC_DIR = str(Path(__file__).resolve().parents[3])
if _SIM_ISAAC_DIR not in sys.path:
    sys.path.insert(0, _SIM_ISAAC_DIR)

from real.astra_camera import AstraCamera, AstraCameraConfig  # noqa: E402

__all__ = ["AstraCameraConfig", "AstraCamera"]

"""Compatibility alias for the gust/wind calibration subsystem."""

from __future__ import annotations

from .canyon_gust_norm import *  # noqa: F401,F403
from .canyon_gust_norm import CanyonGustCalibrationService as GustWindCalibrationService  # noqa: F401
from .canyon_gust_norm import (  # noqa: F401
    CanyonGustService,
    WindCalibrationService,
    WindGustAccumulator,
    GustCalibrationReport,
    normalize_wind_speed,
    classify_wind_tier,
    run_observation_benchmark,
    run_fuzz_equivalence,
)

__all__ = [name for name in dir() if not name.startswith("_")]

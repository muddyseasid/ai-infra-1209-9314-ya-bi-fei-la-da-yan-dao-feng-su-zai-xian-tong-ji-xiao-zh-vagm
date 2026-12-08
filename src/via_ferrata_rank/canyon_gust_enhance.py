"""Compatibility alias for the 峡谷阵风增强 (canyon gust enhancement) module."""

from __future__ import annotations

from .canyon_gust_norm import *  # noqa: F401,F403
from .canyon_gust_norm import (  # noqa: F401
    CanyonGustCalibrationService,
    CanyonGustService,
    CanyonGustNormService,
    WindCalibrationService,
    WindGustAccumulator,
    GustCalibrationReport,
    normalize_wind_speed,
    classify_wind_tier,
    compute_cold_start_decision,
    run_observation_benchmark,
    run_fuzz_equivalence,
)

__all__ = [name for name in dir() if not name.startswith("_")]

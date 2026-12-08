"""Compatibility alias for the canyon gust calibration package.

The canonical implementation lives in :mod:`via_ferrata_rank.canyon_gust_norm`;
this module re-exports its complete public API so callers can import the
enhancement under the domain-oriented name ``canyon_gust``.
"""

from __future__ import annotations

from .canyon_gust_norm import *  # noqa: F401,F403
from .canyon_gust_norm import (  # noqa: F401
    CanyonGustCalibrationService,
    CanyonGustNormService,
    CanyonGustService,
    WindCalibrationService,
    WindGustAccumulator,
    GustCalibrationReport,
    GustBenchReport,
    GustFuzzReport,
    GustEvidenceBundle,
    WindRouteCalibration,
    WindGateDecision,
    ColdStartDecision,
    WindTier,
    WindObservation,
    WindGustSummary,
    RockwallObservationReport,
    CanyonGustValidationError,
    normalize_wind_speed,
    convert_wind_speed,
    classify_wind_tier,
    wind_tier_code,
    build_tier_table,
    compile_wind_policy,
    compute_cold_start_decision,
    process_rockwall_observations,
    process_rockwall_observations_naive,
    run_observation_benchmark,
    run_fuzz_equivalence,
    reduce_wind_batches,
    unbiased_variance,
    affine_standardize,
    sha256_canonical,
)

__all__ = [name for name in dir() if not name.startswith("_")]

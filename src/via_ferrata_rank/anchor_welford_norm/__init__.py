"""Welford one-pass anchor and exposure feature standardization module."""

from .contracts import (
    ANCHOR_FEATURE_NAMES,
    AnchorNormReport,
    FeatureDistribution,
    NormalizedAnchorFeatures,
)
from .service import AnchorWelfordNormService, WelfordAccumulator, decimal_welford_stats

__all__ = [
    "ANCHOR_FEATURE_NAMES",
    "AnchorNormReport",
    "AnchorWelfordNormService",
    "FeatureDistribution",
    "NormalizedAnchorFeatures",
    "WelfordAccumulator",
    "decimal_welford_stats",
]

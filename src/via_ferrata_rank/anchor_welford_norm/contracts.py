"""Contracts for Welford one-pass anchor pullout and exposure standardization."""

from __future__ import annotations

from dataclasses import dataclass

ANCHOR_FEATURE_NAMES: tuple[str, ...] = (
    "anchor_pullout_kn",
    "vertical_exposure_m",
    "cable_tension_kn",
    "overhang_ratio",
    "step_spacing_cm",
)


@dataclass(frozen=True)
class FeatureDistribution:
    """Online Welford summary statistics for one physical cliff feature."""

    feature_name: str
    count: int
    mean: float
    m2: float
    variance: float
    std: float
    zero_variance: bool
    # Bessel-corrected unbiased sample variance / std (M2/(n-1)); kept
    # additive so the SPEC-pinned population variance (M2/n) is unchanged.
    variance_unbiased: float = 0.0
    std_unbiased: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "variance_unbiased": self.variance_unbiased,
            "std_unbiased": self.std_unbiased,
            "zero_variance": self.zero_variance,
        }


@dataclass(frozen=True)
class NormalizedAnchorFeatures:
    """Standardized physical features attached to a single via ferrata route."""

    route_id: str
    standardized: dict[str, float]
    raw_values: dict[str, float]
    zero_variance_flags: tuple[str, ...]


@dataclass(frozen=True)
class AnchorNormReport:
    """Batch-level Welford summary and per-route normalized outputs."""

    distributions: dict[str, FeatureDistribution]
    normalized_routes: dict[str, NormalizedAnchorFeatures]
    zero_variance_features: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, object]:
        return {
            "zero_variance_features": list(self.zero_variance_features),
            "distributions": {k: v.to_dict() for k, v in self.distributions.items()},
        }

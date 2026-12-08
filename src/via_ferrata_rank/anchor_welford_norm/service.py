"""Welford one-pass online standardization preventing cancellation and div-by-zero."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Iterable, Mapping, Sequence

from ..climber_ctx_prep.contracts import CliffRouteCandidate
from .contracts import (
    ANCHOR_FEATURE_NAMES,
    AnchorNormReport,
    FeatureDistribution,
    NormalizedAnchorFeatures,
)


def decimal_welford_stats(values: Sequence[float]) -> tuple[Decimal, Decimal]:
    """60-digit Decimal Welford reference for high-offset numerical verification."""
    getcontext().prec = 60
    count = 0
    mean = Decimal(0)
    m2 = Decimal(0)
    for raw in values:
        x = Decimal(str(raw))
        count += 1
        delta = x - mean
        mean += delta / Decimal(count)
        delta2 = x - mean
        m2 += delta * delta2
    if count == 0:
        return Decimal(0), Decimal(0)
    return mean, max(Decimal(0), m2 / Decimal(count))


class WelfordAccumulator:
    """Single-pass Welford mean and variance tracker for a scalar telemetry stream."""

    def __init__(self, feature_name: str, zero_var_tol: float = 1e-12, eps: float = 1e-9) -> None:
        self.feature_name = feature_name
        self._zero_var_tol = zero_var_tol
        self._eps = eps
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0

    def update(self, value: float) -> None:
        x = float(value)
        if not math.isfinite(x):
            raise ValueError(f"Non-finite feature value for {self.feature_name}: {value}")
        self._count += 1
        delta = x - self._mean
        self._mean += delta / float(self._count)
        delta2 = x - self._mean
        self._m2 += delta * delta2

    def update_many(self, values: Iterable[float]) -> None:
        for val in values:
            self.update(val)

    def snapshot(self) -> FeatureDistribution:
        if self._count == 0:
            return FeatureDistribution(
                feature_name=self.feature_name,
                count=0,
                mean=0.0,
                m2=0.0,
                variance=0.0,
                std=0.0,
                zero_variance=True,
            )
        # Clamp tiny negative floating-point noise near zero to 0.0
        variance = max(0.0, self._m2 / float(self._count))
        variance_unbiased = max(0.0, self._m2 / float(self._count - 1)) if self._count > 1 else 0.0
        zero_var = variance <= self._zero_var_tol
        std = 0.0 if zero_var else math.sqrt(variance + self._eps)
        std_unbiased = math.sqrt(variance_unbiased) if variance_unbiased > 0.0 else 0.0
        return FeatureDistribution(
            feature_name=self.feature_name,
            count=self._count,
            mean=self._mean,
            m2=self._m2,
            variance=variance,
            std=std,
            zero_variance=zero_var,
            variance_unbiased=variance_unbiased,
            std_unbiased=std_unbiased,
        )

    def standardize(self, value: float, dist: FeatureDistribution | None = None) -> float:
        stats = dist or self.snapshot()
        if stats.count == 0 or stats.zero_variance:
            return 0.0
        return (float(value) - stats.mean) / math.sqrt(stats.variance + self._eps)


class AnchorWelfordNormService:
    """Computes Welford standardization across cliff anchor and exposure metrics."""

    def __init__(self, zero_var_tol: float = 1e-12, eps: float = 1e-9) -> None:
        self._zero_var_tol = zero_var_tol
        self._eps = eps

    def standardize_candidates(
        self,
        candidates: Sequence[CliffRouteCandidate],
        locked_baseline: Mapping[str, Mapping[str, float]] | None = None,
    ) -> AnchorNormReport:
        """Compute Welford batch diagnostics and optionally normalize against locked stats."""
        accumulators = {
            name: WelfordAccumulator(name, zero_var_tol=self._zero_var_tol, eps=self._eps)
            for name in ANCHOR_FEATURE_NAMES
        }
        raw_by_route: dict[str, dict[str, float]] = {}

        for cand in candidates:
            row = {
                "anchor_pullout_kn": cand.anchor_pullout_kn,
                "vertical_exposure_m": cand.vertical_exposure_m,
                "cable_tension_kn": cand.cable_tension_kn,
                "overhang_ratio": cand.overhang_ratio,
                "step_spacing_cm": cand.step_spacing_cm,
            }
            raw_by_route[cand.route_id] = row
            for fname, fval in row.items():
                accumulators[fname].update(fval)

        distributions = {name: acc.snapshot() for name, acc in accumulators.items()}
        zero_var_features = tuple(
            sorted(name for name, dist in distributions.items() if dist.zero_variance)
        )

        normalized_routes: dict[str, NormalizedAnchorFeatures] = {}
        for cand in candidates:
            row = raw_by_route[cand.route_id]
            z_map: dict[str, float] = {}
            for fname, fval in row.items():
                if locked_baseline and fname in locked_baseline:
                    base_mean = float(locked_baseline[fname].get("mean", 0.0))
                    base_std = float(locked_baseline[fname].get("std", 1.0))
                    base_var = max(0.0, base_std * base_std)
                    if base_var <= self._zero_var_tol:
                        z_map[fname] = 0.0
                    else:
                        z_map[fname] = (fval - base_mean) / math.sqrt(base_var + self._eps)
                else:
                    z_map[fname] = accumulators[fname].standardize(fval, distributions[fname])
            normalized_routes[cand.route_id] = NormalizedAnchorFeatures(
                route_id=cand.route_id,
                standardized=z_map,
                raw_values=row,
                zero_variance_flags=zero_var_features,
            )

        return AnchorNormReport(
            distributions=distributions,
            normalized_routes=normalized_routes,
            zero_variance_features=zero_var_features,
        )

    def standardize_vector(self, values: Sequence[float], feature_name: str = "scalar") -> tuple[FeatureDistribution, list[float]]:
        """Standardize an arbitrary 1D telemetry vector safely."""
        acc = WelfordAccumulator(feature_name, zero_var_tol=self._zero_var_tol, eps=self._eps)
        acc.update_many(values)
        dist = acc.snapshot()
        standardized = [acc.standardize(v, dist) for v in values]
        return dist, standardized

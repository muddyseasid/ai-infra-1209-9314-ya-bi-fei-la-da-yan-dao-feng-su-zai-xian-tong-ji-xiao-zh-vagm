"""Unit tests for M2 anchor_welford_norm."""

from __future__ import annotations

import math
import unittest

from via_ferrata_rank.anchor_welford_norm import (
    AnchorWelfordNormService,
    WelfordAccumulator,
    decimal_welford_stats,
)
from via_ferrata_rank.climber_ctx_prep import CliffRouteCandidate


def _make_candidate(
    route_id: str,
    pullout: float = 25.0,
    exposure: float = 180.0,
    tension: float = 11.0,
    overhang: float = 0.2,
    spacing: float = 32.0,
) -> CliffRouteCandidate:
    return CliffRouteCandidate(
        route_id=route_id,
        sector_name="north_pillar",
        rock_type="limestone",
        grade="K3",
        grade_ordinal=3,
        grade_delta=0,
        anchor_pullout_kn=pullout,
        vertical_exposure_m=exposure,
        cable_tension_kn=tension,
        overhang_ratio=overhang,
        step_spacing_cm=spacing,
        base_logit=1.0,
        telemetry_age_min=10.0,
        nearest_storm_km=30.0,
        window_start_utc="2026-07-18T11:00:00Z",
        window_end_utc="2026-07-18T12:00:00Z",
    )


class TestAnchorWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = AnchorWelfordNormService()

    def test_large_constant_offset_prevents_catastrophic_cancellation(self) -> None:
        values = [1e5 + 0.001, 1e5 + 0.002, 1e5 + 0.003, 1e5 + 0.004, 1e5 + 0.005]
        dist, standardized = self.svc.standardize_vector(values, "anchor_pullout_kn")
        oracle_mean, oracle_var = decimal_welford_stats(values)
        self.assertGreaterEqual(dist.variance, 0.0)
        self.assertFalse(dist.zero_variance)
        self.assertAlmostEqual(dist.mean, float(oracle_mean), places=9)
        self.assertAlmostEqual(dist.variance, float(oracle_var), places=11)
        self.assertTrue(all(math.isfinite(z) for z in standardized))

    def test_zero_variance_constant_feature_returns_zero_without_div0(self) -> None:
        cands = [
            _make_candidate("R1", pullout=100024.0, exposure=180.0),
            _make_candidate("R2", pullout=100024.0, exposure=180.0),
            _make_candidate("R3", pullout=100024.0, exposure=180.0),
        ]
        report = self.svc.standardize_candidates(cands)
        self.assertIn("anchor_pullout_kn", report.zero_variance_features)
        self.assertIn("vertical_exposure_m", report.zero_variance_features)
        for rid in ("R1", "R2", "R3"):
            z_map = report.normalized_routes[rid].standardized
            self.assertEqual(z_map["anchor_pullout_kn"], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in z_map.values()))

    def test_single_sample_handled_as_zero_variance(self) -> None:
        report = self.svc.standardize_candidates([_make_candidate("ONLY-1", pullout=28.5)])
        self.assertTrue(report.distributions["anchor_pullout_kn"].zero_variance)
        self.assertEqual(report.normalized_routes["ONLY-1"].standardized["anchor_pullout_kn"], 0.0)

    def test_locked_baseline_preserves_batch_independent_normalization(self) -> None:
        baseline = {
            "anchor_pullout_kn": {"mean": 24.5, "std": 4.2},
            "vertical_exposure_m": {"mean": 185.0, "std": 72.0},
            "cable_tension_kn": {"mean": 11.2, "std": 2.1},
            "overhang_ratio": {"mean": 0.24, "std": 0.14},
            "step_spacing_cm": {"mean": 34.0, "std": 5.5},
        }
        c1 = _make_candidate("R1", pullout=29.0)
        c2 = _make_candidate("R2", pullout=18.0)
        rep_single = self.svc.standardize_candidates([c1], locked_baseline=baseline)
        rep_batch = self.svc.standardize_candidates([c1, c2], locked_baseline=baseline)
        self.assertEqual(
            rep_single.normalized_routes["R1"].standardized,
            rep_batch.normalized_routes["R1"].standardized,
        )

    def test_non_finite_input_rejected_explicitly(self) -> None:
        acc = WelfordAccumulator("anchor_pullout_kn")
        with self.assertRaises(ValueError):
            acc.update(float("nan"))

    def test_empty_vector_returns_safe_zero_distribution(self) -> None:
        dist, vec = self.svc.standardize_vector([], "empty_feat")
        self.assertEqual(dist.count, 0)
        self.assertTrue(dist.zero_variance)
        self.assertEqual(vec, [])


if __name__ == "__main__":
    unittest.main()

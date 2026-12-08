"""Unit tests for M3 cliff_safety_ranker."""

from __future__ import annotations

import math
import unittest

from via_ferrata_rank.anchor_welford_norm import AnchorWelfordNormService
from via_ferrata_rank.cliff_safety_ranker import (
    CliffSafetyRankerService,
    decimal_logsumexp_oracle,
    decimal_softmax_oracle,
    shifted_logsumexp,
    shifted_softmax,
)
from via_ferrata_rank.climber_ctx_prep import CliffRouteCandidate


def _cand(
    route_id: str,
    pullout: float = 26.0,
    grade_delta: int = 0,
    base_logit: float = 2.5,
) -> CliffRouteCandidate:
    return CliffRouteCandidate(
        route_id=route_id,
        sector_name="north_pillar",
        rock_type="granite",
        grade="K4",
        grade_ordinal=4,
        grade_delta=grade_delta,
        anchor_pullout_kn=pullout,
        vertical_exposure_m=210.0,
        cable_tension_kn=12.0,
        overhang_ratio=0.2,
        step_spacing_cm=31.0,
        base_logit=base_logit,
        telemetry_age_min=10.0,
        nearest_storm_km=28.0,
        window_start_utc="2026-07-18T11:00:00Z",
        window_end_utc="2026-07-18T12:00:00Z",
    )


BASELINE = {
    "anchor_pullout_kn": {"mean": 24.5, "std": 4.2},
    "vertical_exposure_m": {"mean": 185.0, "std": 72.0},
    "cable_tension_kn": {"mean": 11.2, "std": 2.1},
    "overhang_ratio": {"mean": 0.24, "std": 0.14},
    "step_spacing_cm": {"mean": 34.0, "std": 5.5},
}

POLICY = {
    "policy_version": 1,
    "temperature": 1.3,
    "min_anchor_pullout_kn": 15.0,
    "overgrade_penalty": 4.0,
}


class TestCliffSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = AnchorWelfordNormService()
        self.ranker = CliffSafetyRankerService()

    def test_extreme_logits_stability_matches_decimal_oracle(self) -> None:
        logits = [-500.0, -498.5, 0.0, 499.0, 500.0]
        lse = shifted_logsumexp(logits, temperature=1.25)
        probs = shifted_softmax(logits, temperature=1.25)
        oracle_lse = float(decimal_logsumexp_oracle(logits, temperature=1.25))
        oracle_probs = [float(x) for x in decimal_softmax_oracle(logits, temperature=1.25)]

        self.assertTrue(math.isfinite(lse))
        self.assertLess(abs(lse - oracle_lse), 1e-6)
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        for p, op in zip(probs, oracle_probs):
            self.assertTrue(math.isfinite(p))
            self.assertLess(abs(p - op), 1e-6)

    def test_batch_invariance_single_vs_mixed_padded_batch(self) -> None:
        target = _cand("TARGET", pullout=29.2, base_logit=3.1)
        peers = [_cand(f"PEER-{i}", pullout=19.0 + i, base_logit=-2.0 + 0.5 * i) for i in range(6)]
        pad = _cand("PAD-DUMMY", pullout=40.0, base_logit=500.0)

        norm_single = self.norm.standardize_candidates([target], locked_baseline=BASELINE)
        res_single = self.ranker.rank_candidates(
            [target], norm_single.normalized_routes, POLICY, "cfg-v1"
        )

        mixed_batch = [target] + peers + [pad]
        mask = [True] * (1 + len(peers)) + [False]
        norm_batch = self.norm.standardize_candidates(mixed_batch, locked_baseline=BASELINE)
        res_batch = self.ranker.rank_candidates(
            mixed_batch, norm_batch.normalized_routes, POLICY, "cfg-v1", active_mask=mask
        )

        single_score = res_single.ranked_routes[0].raw_safety_score
        batch_match = next(r for r in res_batch.ranked_routes if r.route_id == "TARGET")
        self.assertLess(abs(single_score - batch_match.raw_safety_score), 1e-9)
        self.assertFalse(any(r.route_id == "PAD-DUMMY" for r in res_batch.ranked_routes))

    def test_sub_threshold_anchor_pullout_is_blocked(self) -> None:
        weak = _cand("WEAK-BOLT", pullout=11.5, base_logit=5.0)
        strong = _cand("STRONG-BOLT", pullout=27.0, base_logit=2.0)
        norm = self.norm.standardize_candidates([weak, strong], locked_baseline=BASELINE)
        res = self.ranker.rank_candidates([weak, strong], norm.normalized_routes, POLICY, "cfg-v1")
        self.assertEqual([r.route_id for r in res.ranked_routes], ["STRONG-BOLT"])
        self.assertEqual([r.route_id for r in res.blocked_routes], ["WEAK-BOLT"])
        self.assertIn("ANCHOR_PULLOUT_DEFICIT", res.blocked_routes[0].safety_flags)

    def test_overgrade_penalty_demotes_route(self) -> None:
        matched = _cand("MATCHED", grade_delta=0, base_logit=2.5)
        over = _cand("OVER", grade_delta=2, base_logit=5.0)
        norm = self.norm.standardize_candidates([matched, over], locked_baseline=BASELINE)
        res = self.ranker.rank_candidates([matched, over], norm.normalized_routes, POLICY, "cfg-v1")
        self.assertEqual(res.ranked_routes[0].route_id, "MATCHED")

    def test_cache_hit_and_invalidation_clear_compiled_spec(self) -> None:
        c1 = _cand("R1")
        norm = self.norm.standardize_candidates([c1], locked_baseline=BASELINE)
        first = self.ranker.rank_candidates([c1], norm.normalized_routes, POLICY, "hash-a")
        second = self.ranker.rank_candidates([c1], norm.normalized_routes, POLICY, "hash-a")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)

        self.ranker.invalidate_cache("hash-b")
        self.assertEqual(self.ranker.cache_size, 0)
        third = self.ranker.rank_candidates([c1], norm.normalized_routes, POLICY, "hash-a")
        self.assertFalse(third.cache_hit)

    def test_invalid_temperature_rejected(self) -> None:
        with self.assertRaises(ValueError):
            shifted_softmax([1.0, 2.0], temperature=0.0)


if __name__ == "__main__":
    unittest.main()

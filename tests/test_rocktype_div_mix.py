"""Unit tests for M4 rocktype_div_mix."""

from __future__ import annotations

import unittest

from via_ferrata_rank.cliff_safety_ranker.contracts import RankedCliffRoute
from via_ferrata_rank.rocktype_div_mix import (
    RocktypeDivMixService,
    RocktypeQuotaRule,
    allocate_rocktype_quotas,
)


def _ranked(route_id: str, rock_type: str, grade: str, score: float) -> RankedCliffRoute:
    return RankedCliffRoute(
        route_id=route_id,
        sector_name="north_pillar",
        rock_type=rock_type,
        grade=grade,
        grade_ordinal=int(grade[1:]),
        grade_delta=0,
        anchor_pullout_kn=26.0,
        telemetry_age_min=10.0,
        nearest_storm_km=30.0,
        window_start_utc="2026-07-18T11:00:00Z",
        window_end_utc="2026-07-18T12:00:00Z",
        raw_safety_score=score,
        calibrated_prob=0.1,
        safety_blocked=False,
        safety_flags=(),
    )


class TestRocktypeDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = RocktypeDivMixService()
        self.policy = {
            "max_consecutive_rocktype": 1,
            "sliding_window_size": 3,
            "rocktype_quotas": {
                "limestone": {"weight": "0.40", "min_quota": 1, "max_quota": 8},
                "granite": {"weight": "0.35", "min_quota": 1, "max_quota": 8},
                "sandstone": {"weight": "0.25", "min_quota": 1, "max_quota": 8},
            },
        }

    def test_largest_remainder_quota_conservation_across_prime_totals(self) -> None:
        rules = {
            "limestone": RocktypeQuotaRule("limestone", "0.40", 1, 15),
            "granite": RocktypeQuotaRule("granite", "0.35", 1, 15),
            "sandstone": RocktypeQuotaRule("sandstone", "0.25", 1, 15),
        }
        for prime_total in (3, 5, 7, 11, 13, 17, 19, 23):
            alloc = allocate_rocktype_quotas(prime_total, rules)
            self.assertEqual(sum(alloc.values()), prime_total)
            for rock, rule in rules.items():
                self.assertGreaterEqual(alloc[rock], rule.min_quota)
                self.assertLessEqual(alloc[rock], rule.max_quota)

    def test_sliding_window_prevents_back_to_back_limestone_clustering(self) -> None:
        routes = [
            _ranked("L1", "limestone", "K4", 5.0),
            _ranked("L2", "limestone", "K4", 4.9),
            _ranked("L3", "limestone", "K4", 4.8),
            _ranked("G1", "granite", "K3", 4.5),
            _ranked("G2", "granite", "K4", 4.4),
            _ranked("S1", "sandstone", "K2", 4.1),
            _ranked("S2", "sandstone", "K3", 4.0),
        ]
        res = self.svc.scatter_routes(routes, self.policy, target_slots=7)
        self.assertEqual(res.target_slots, 7)
        self.assertEqual(res.max_consecutive_observed, 1)
        self.assertEqual(sum(res.realized_counts.values()), 7)

    def test_empty_input_returns_empty_mix_safely(self) -> None:
        res = self.svc.scatter_routes([], self.policy, target_slots=5)
        self.assertEqual(res.target_slots, 0)
        self.assertEqual(res.slotted_routes, ())

    def test_zero_total_slots_allocates_zeros(self) -> None:
        rules = {
            "limestone": RocktypeQuotaRule("limestone", "0.5", 1, 5),
            "granite": RocktypeQuotaRule("granite", "0.5", 1, 5),
        }
        alloc = allocate_rocktype_quotas(0, rules)
        self.assertEqual(alloc, {"granite": 0, "limestone": 0})

    def test_single_rock_type_fallback_fills_remaining_slots(self) -> None:
        routes = [_ranked(f"L{i}", "limestone", f"K{(i % 3) + 2}", 4.0 - 0.1 * i) for i in range(4)]
        res = self.svc.scatter_routes(routes, self.policy, target_slots=4)
        self.assertEqual(len(res.slotted_routes), 4)
        self.assertEqual(res.realized_counts, {"limestone": 4})

    def test_negative_total_slots_raises_value_error(self) -> None:
        rules = {"limestone": RocktypeQuotaRule("limestone", "1.0", 0, 5)}
        with self.assertRaises(ValueError):
            allocate_rocktype_quotas(-1, rules)


if __name__ == "__main__":
    unittest.main()

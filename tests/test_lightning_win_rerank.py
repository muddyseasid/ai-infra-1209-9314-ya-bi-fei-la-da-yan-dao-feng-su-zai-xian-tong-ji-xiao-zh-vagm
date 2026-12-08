"""Unit tests for M5 lightning_win_rerank."""

from __future__ import annotations

import unittest

from via_ferrata_rank.lightning_win_rerank import (
    LightningWinRerankService,
    intervals_overlap_half_open,
    parse_utc_epoch,
    point_in_half_open_window,
)
from via_ferrata_rank.rocktype_div_mix.contracts import DiversifiedRouteSlot


def _slot(
    route_id: str,
    sector: str,
    win_start: str,
    win_end: str,
    *,
    age_min: float = 10.0,
    storm_km: float = 25.0,
    score: float = 3.0,
    slot_index: int = 1,
) -> DiversifiedRouteSlot:
    return DiversifiedRouteSlot(
        slot_index=slot_index,
        route_id=route_id,
        sector_name=sector,
        rock_type="limestone",
        grade="K3",
        grade_ordinal=3,
        raw_safety_score=score,
        calibrated_prob=0.25,
        diversity_penalty_applied=0.0,
        telemetry_age_min=age_min,
        nearest_storm_km=storm_km,
        window_start_utc=win_start,
        window_end_utc=win_end,
    )


POLICY = {
    "freshness_half_life_min": 30.0,
    "storm_safe_radius_km": 12.0,
    "lightning_windows": [
        {
            "window_id": "STORM-WEST-PM",
            "sector": "west_ridge",
            "start_utc": "2026-07-18T12:30:00Z",
            "end_utc": "2026-07-18T14:30:00Z",
        },
        {
            "window_id": "STORM-WEST-LATE",
            "sector": "west_ridge",
            "start_utc": "2026-07-18T14:30:00Z",
            "end_utc": "2026-07-18T16:00:00Z",
        },
    ],
}


class TestLightningWinRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = LightningWinRerankService()

    def test_half_open_boundary_inclusive_start_exclusive_end(self) -> None:
        s = parse_utc_epoch("2026-07-18T12:30:00Z")
        e = parse_utc_epoch("2026-07-18T14:30:00Z")
        self.assertTrue(point_in_half_open_window(s, s, e))
        self.assertFalse(point_in_half_open_window(e, s, e))

        # Adjacent half-open windows [12:30, 14:30) and [14:30, 16:00) do not overlap
        e2 = parse_utc_epoch("2026-07-18T16:00:00Z")
        self.assertFalse(intervals_overlap_half_open(s, e, e, e2))

    def test_route_ending_at_storm_start_is_allowed_while_starting_at_start_is_excluded(self) -> None:
        policy_single_win = {
            "freshness_half_life_min": 30.0,
            "storm_safe_radius_km": 12.0,
            "lightning_windows": [
                {
                    "window_id": "STORM-PM",
                    "sector": "west_ridge",
                    "start_utc": "2026-07-18T12:30:00Z",
                    "end_utc": "2026-07-18T14:30:00Z",
                }
            ],
        }
        before_clear = _slot(
            "BEFORE-CLEAR",
            "west_ridge",
            "2026-07-18T11:00:00Z",
            "2026-07-18T12:30:00Z",
            slot_index=1,
        )
        after_clear = _slot(
            "AFTER-CLEAR",
            "west_ridge",
            "2026-07-18T14:30:00Z",
            "2026-07-18T16:00:00Z",
            slot_index=2,
        )
        overlap_hit = _slot(
            "OVERLAP-HIT",
            "west_ridge",
            "2026-07-18T12:00:00Z",
            "2026-07-18T13:00:00Z",
            slot_index=3,
        )
        res = self.svc.rerank(
            [before_clear, after_clear, overlap_hit],
            query_utc="2026-07-18T11:15:00Z",
            policy=policy_single_win,
            config_hash="cfg-1",
        )
        self.assertEqual({r.route_id for r in res.dispatched_routes}, {"BEFORE-CLEAR", "AFTER-CLEAR"})
        self.assertEqual([r.route_id for r in res.excluded_routes], ["OVERLAP-HIT"])

    def test_query_at_exact_start_excludes_sector_route_even_if_route_window_later(self) -> None:
        policy_one = {
            "freshness_half_life_min": 30.0,
            "storm_safe_radius_km": 12.0,
            "lightning_windows": [
                {
                    "window_id": "STORM-PM",
                    "sector": "west_ridge",
                    "start_utc": "2026-07-18T12:30:00Z",
                    "end_utc": "2026-07-18T14:30:00Z",
                }
            ],
        }
        r_west = _slot("WEST-LATE", "west_ridge", "2026-07-18T15:00:00Z", "2026-07-18T16:00:00Z")
        r_north = _slot("NORTH-OK", "north_pillar", "2026-07-18T12:30:00Z", "2026-07-18T13:30:00Z")
        res = self.svc.rerank(
            [r_west, r_north],
            query_utc="2026-07-18T12:30:00Z",
            policy=policy_one,
            config_hash="cfg-2",
        )
        self.assertEqual([r.route_id for r in res.dispatched_routes], ["NORTH-OK"])
        self.assertEqual(res.excluded_routes[0].reason_code, "LIGHTNING_WINDOW_CLOSED")

    def test_proximity_storm_alert_excludes_route(self) -> None:
        near = _slot("NEAR-STRIKE", "north_pillar", "2026-07-18T11:00:00Z", "2026-07-18T12:00:00Z", storm_km=8.5)
        res = self.svc.rerank([near], query_utc="2026-07-18T11:15:00Z", policy=POLICY, config_hash="cfg-3")
        self.assertEqual(res.dispatched_routes, ())
        self.assertEqual(res.excluded_routes[0].reason_code, "STORM_PROXIMITY_ALERT")

    def test_freshness_decay_promotes_recent_telemetry(self) -> None:
        stale = _slot("STALE", "north_pillar", "2026-07-18T11:00:00Z", "2026-07-18T12:00:00Z", age_min=120.0, score=3.0)
        fresh = _slot("FRESH", "north_pillar", "2026-07-18T11:00:00Z", "2026-07-18T12:00:00Z", age_min=2.0, score=3.0)
        res = self.svc.rerank([stale, fresh], query_utc="2026-07-18T11:15:00Z", policy=POLICY, config_hash="cfg-4")
        self.assertEqual([r.route_id for r in res.dispatched_routes], ["FRESH", "STALE"])

    def test_cache_invalidation_clears_compiled_windows(self) -> None:
        r = _slot("R1", "north_pillar", "2026-07-18T11:00:00Z", "2026-07-18T12:00:00Z")
        first = self.svc.rerank([r], query_utc="2026-07-18T11:15:00Z", policy=POLICY, config_hash="cfg-x")
        second = self.svc.rerank([r], query_utc="2026-07-18T11:15:00Z", policy=POLICY, config_hash="cfg-x")
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        self.svc.invalidate_cache("cfg-y")
        self.assertEqual(self.svc.cache_size, 0)


if __name__ == "__main__":
    unittest.main()

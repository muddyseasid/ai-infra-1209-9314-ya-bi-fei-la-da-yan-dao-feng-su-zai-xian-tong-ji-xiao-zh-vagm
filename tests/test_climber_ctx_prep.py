"""Unit tests for M1 climber_ctx_prep."""

from __future__ import annotations

import unittest

from via_ferrata_rank.climber_ctx_prep import ClimberCtxPrepService, ClimberValidationError


def _valid_climber(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "climber_id": "CLM-01",
        "max_grade": "K4",
        "weight_kg": 72.0,
        "lanyard_class": "standard_40_120",
        "query_utc": "2026-07-18T11:15:00Z",
        "top_k": 5,
    }
    base.update(overrides)
    return base


def _valid_candidate(route_id: str = "VF-01", **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "route_id": route_id,
        "sector_name": "north_pillar",
        "rock_type": "limestone",
        "grade": "K3",
        "anchor_pullout_kn": 25.0,
        "vertical_exposure_m": 160.0,
        "cable_tension_kn": 11.0,
        "overhang_ratio": 0.2,
        "step_spacing_cm": 32.0,
        "base_logit": 2.1,
        "telemetry_age_min": 10.0,
        "nearest_storm_km": 30.0,
        "route_window_utc": ["2026-07-18T11:00:00Z", "2026-07-18T12:00:00Z"],
    }
    base.update(overrides)
    return base


class TestClimberCtxPrep(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = ClimberCtxPrepService()

    def test_valid_climber_and_rock_alias_normalization(self) -> None:
        res = self.svc.prepare(
            _valid_climber(max_grade="k4"),
            [_valid_candidate("VF-DOL", rock_type="Dolomite", grade="k5")],
        )
        self.assertEqual(res.climber.max_grade, "K4")
        self.assertEqual(res.candidates[0].rock_type, "limestone")
        self.assertEqual(res.candidates[0].grade_delta, 1)

    def test_lanyard_overweight_rejected(self) -> None:
        with self.assertRaises(ClimberValidationError) as ctx:
            self.svc.parse_climber(_valid_climber(weight_kg=62.0, lanyard_class="light_30_45"))
        self.assertEqual(ctx.exception.code, "INVALID_CLIMBER_PROFILE")

    def test_lanyard_underweight_emits_warning_not_error(self) -> None:
        profile = self.svc.parse_climber(_valid_climber(weight_kg=36.0, lanyard_class="standard_40_120"))
        self.assertFalse(profile.lanyard_within_band)
        self.assertTrue(any("LANYARD_UNDERWEIGHT_NOTICE" in w for w in profile.warnings))

    def test_duplicate_route_keeps_fresher_telemetry_deterministically(self) -> None:
        c_stale = _valid_candidate("VF-DUP", telemetry_age_min=40.0, anchor_pullout_kn=22.0)
        c_fresh = _valid_candidate("VF-DUP", telemetry_age_min=5.0, anchor_pullout_kn=26.0)
        res = self.svc.prepare(_valid_climber(), [c_stale, c_fresh])
        self.assertEqual(res.deduplicated_count, 1)
        self.assertEqual(len(res.candidates), 1)
        self.assertEqual(res.candidates[0].telemetry_age_min, 5.0)

    def test_inverted_window_and_unknown_rock_rejected_per_candidate(self) -> None:
        bad_win = _valid_candidate(
            "VF-BAD-WIN",
            route_window_utc=["2026-07-18T14:00:00Z", "2026-07-18T13:00:00Z"],
        )
        bad_rock = _valid_candidate("VF-BAD-ROCK", rock_type="obsidian")
        good = _valid_candidate("VF-OK")
        res = self.svc.prepare(_valid_climber(), [bad_win, bad_rock, good])
        self.assertEqual([c.route_id for c in res.candidates], ["VF-OK"])
        self.assertEqual(len(res.rejected_candidates), 2)

    def test_all_invalid_candidates_raise_validation_error(self) -> None:
        with self.assertRaises(ClimberValidationError):
            self.svc.prepare(_valid_climber(), [_valid_candidate("VF-X", anchor_pullout_kn=-3.0)])


if __name__ == "__main__":
    unittest.main()

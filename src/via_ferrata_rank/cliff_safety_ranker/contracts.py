"""Contracts for batch-invariant cliff safety fine ranking and calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CompiledScorerSpec:
    """Compiled policy-bound scoring parameters keyed by config_hash."""

    config_hash: str
    policy_version: int
    temperature: float
    min_anchor_pullout_kn: float
    overgrade_penalty: float
    feature_weights: dict[str, float]


@dataclass(frozen=True)
class RankedCliffRoute:
    """Fine-ranked via ferrata route with batch-invariant score and calibrated prob."""

    route_id: str
    sector_name: str
    rock_type: str
    grade: str
    grade_ordinal: int
    grade_delta: int
    anchor_pullout_kn: float
    telemetry_age_min: float
    nearest_storm_km: float
    window_start_utc: str
    window_end_utc: str
    raw_safety_score: float
    calibrated_prob: float
    safety_blocked: bool
    safety_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "rock_type": self.rock_type,
            "grade": self.grade,
            "grade_ordinal": self.grade_ordinal,
            "grade_delta": self.grade_delta,
            "anchor_pullout_kn": self.anchor_pullout_kn,
            "telemetry_age_min": self.telemetry_age_min,
            "nearest_storm_km": self.nearest_storm_km,
            "route_window_utc": [self.window_start_utc, self.window_end_utc],
            "raw_safety_score": round(self.raw_safety_score, 8),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "safety_blocked": self.safety_blocked,
            "safety_flags": list(self.safety_flags),
        }


@dataclass(frozen=True)
class SafetyRankResult:
    """Output of M3 fine-ranking stage including cache metadata and LogSumExp."""

    config_hash: str
    cache_hit: bool
    logsumexp: float
    ranked_routes: tuple[RankedCliffRoute, ...]
    blocked_routes: tuple[RankedCliffRoute, ...]

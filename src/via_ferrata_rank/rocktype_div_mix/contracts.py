"""Contracts for rock-type quota conservation and sliding-window diversity scatter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RocktypeQuotaRule:
    """Quota weight and hard slot bounds for a cliff rock type."""

    rock_type: str
    weight: str
    min_quota: int
    max_quota: int


@dataclass(frozen=True)
class DiversifiedRouteSlot:
    """Route slotted after rock-type quota and sliding-window diversity scatter."""

    slot_index: int
    route_id: str
    sector_name: str
    rock_type: str
    grade: str
    grade_ordinal: int
    raw_safety_score: float
    calibrated_prob: float
    diversity_penalty_applied: float
    telemetry_age_min: float
    nearest_storm_km: float
    window_start_utc: str
    window_end_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "rock_type": self.rock_type,
            "grade": self.grade,
            "grade_ordinal": self.grade_ordinal,
            "raw_safety_score": round(self.raw_safety_score, 8),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "diversity_penalty_applied": round(self.diversity_penalty_applied, 6),
            "telemetry_age_min": self.telemetry_age_min,
            "nearest_storm_km": self.nearest_storm_km,
            "route_window_utc": [self.window_start_utc, self.window_end_utc],
        }


@dataclass(frozen=True)
class DiversityMixResult:
    """Result of rock-type quota allocation and sliding-window scattering."""

    target_slots: int
    allocated_quotas: dict[str, int]
    realized_counts: dict[str, int]
    max_consecutive_observed: int
    slotted_routes: tuple[DiversifiedRouteSlot, ...]

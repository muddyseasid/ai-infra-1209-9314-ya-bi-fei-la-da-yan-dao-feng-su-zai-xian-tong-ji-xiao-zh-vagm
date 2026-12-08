"""Contracts and domain constants for climber context preparation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

GRADE_ORDINAL: dict[str, int] = {
    "K1": 1,
    "K2": 2,
    "K3": 3,
    "K4": 4,
    "K5": 5,
    "K6": 6,
}

LANYARD_WEIGHT_BANDS: dict[str, tuple[float, float]] = {
    "light_30_45": (30.0, 45.0),
    "standard_40_120": (40.0, 120.0),
    "heavy_120_140": (120.0, 140.0),
}

ROCK_TYPE_ALIASES: dict[str, str] = {
    "limestone": "limestone",
    "dolomite": "limestone",
    "karst": "limestone",
    "granite": "granite",
    "gneiss": "granite",
    "sandstone": "sandstone",
    "conglomerate": "sandstone",
}


class ClimberValidationError(ValueError):
    """Raised when climber profile or candidate batch violates hard contracts."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ClimberProfile:
    """Validated climber capability and energy-absorbing lanyard profile."""

    climber_id: str
    max_grade: str
    grade_ordinal: int
    weight_kg: float
    lanyard_class: str
    query_utc: str
    top_k: int
    lanyard_within_band: bool
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class CliffRouteCandidate:
    """Normalized cliff via ferrata candidate ready for feature standardization."""

    route_id: str
    sector_name: str
    rock_type: str
    grade: str
    grade_ordinal: int
    grade_delta: int
    anchor_pullout_kn: float
    vertical_exposure_m: float
    cable_tension_kn: float
    overhang_ratio: float
    step_spacing_cm: float
    base_logit: float
    telemetry_age_min: float
    nearest_storm_km: float
    window_start_utc: str
    window_end_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "rock_type": self.rock_type,
            "grade": self.grade,
            "grade_ordinal": self.grade_ordinal,
            "grade_delta": self.grade_delta,
            "anchor_pullout_kn": self.anchor_pullout_kn,
            "vertical_exposure_m": self.vertical_exposure_m,
            "cable_tension_kn": self.cable_tension_kn,
            "overhang_ratio": self.overhang_ratio,
            "step_spacing_cm": self.step_spacing_cm,
            "base_logit": self.base_logit,
            "telemetry_age_min": self.telemetry_age_min,
            "nearest_storm_km": self.nearest_storm_km,
            "route_window_utc": [self.window_start_utc, self.window_end_utc],
        }


@dataclass(frozen=True)
class ClimberContextResult:
    """Structured output of M1 intake containing valid routes and rejected records."""

    climber: ClimberProfile
    candidates: tuple[CliffRouteCandidate, ...]
    rejected_candidates: tuple[dict[str, str], ...] = field(default_factory=tuple)
    deduplicated_count: int = 0

"""Contracts for half-open UTC lightning closure windows and freshness reranking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LightningWindow:
    """Afternoon convective thunderstorm half-open closure window [start, end)."""

    window_id: str
    sector: str
    start_utc: str
    end_utc: str
    start_epoch: float
    end_epoch: float
    alert_level: str


@dataclass(frozen=True)
class CompiledLightningSpec:
    """Cached compiled storm windows and freshness decay parameters keyed by config_hash."""

    config_hash: str
    freshness_half_life_min: float
    storm_safe_radius_km: float
    windows_by_sector: dict[str, tuple[LightningWindow, ...]]
    global_windows: tuple[LightningWindow, ...]


@dataclass(frozen=True)
class LightningExclusionRecord:
    """Audit record for a route excluded due to thunderstorm window or proximity."""

    route_id: str
    sector_name: str
    reason_code: str
    window_id: str | None
    nearest_storm_km: float
    route_window_utc: tuple[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "reason_code": self.reason_code,
            "window_id": self.window_id,
            "nearest_storm_km": self.nearest_storm_km,
            "route_window_utc": list(self.route_window_utc),
        }


@dataclass(frozen=True)
class FinalRouteDispatch:
    """Final reranked route cleared of active thunderstorm lightning windows."""

    final_rank: int
    route_id: str
    sector_name: str
    rock_type: str
    grade: str
    raw_safety_score: float
    freshness_factor: float
    final_rerank_score: float
    calibrated_prob: float
    route_window_utc: tuple[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "rock_type": self.rock_type,
            "grade": self.grade,
            "raw_safety_score": round(self.raw_safety_score, 8),
            "freshness_factor": round(self.freshness_factor, 6),
            "final_rerank_score": round(self.final_rerank_score, 8),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "route_window_utc": list(self.route_window_utc),
        }


@dataclass(frozen=True)
class LightningRerankResult:
    """Output of M5 lightning exclusion and freshness reranking."""

    config_hash: str
    cache_hit: bool
    query_utc: str
    dispatched_routes: tuple[FinalRouteDispatch, ...]
    excluded_routes: tuple[LightningExclusionRecord, ...]

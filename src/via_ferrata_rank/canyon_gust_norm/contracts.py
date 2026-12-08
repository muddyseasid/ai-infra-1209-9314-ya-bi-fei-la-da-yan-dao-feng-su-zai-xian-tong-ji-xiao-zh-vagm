"""Contracts and domain constants for canyon gust (峡谷阵风) safety calibration.

The module is intentionally stdlib-only and keeps every reduction streaming so
that processing tens of thousands of rock-wall observations needs only O(1)
auxiliary state per stream.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

CANONICAL_WIND_UNIT = "m/s"

# Conversion factors *into* metres per second.  km/h -> m/s uses the exact
# rational factor 5/18 (36 km/h == 10 m/s, 54 km/h == 15 m/s, ...).
WIND_UNIT_FACTORS: dict[str, float] = {
    # metres per second
    "m/s": 1.0,
    "ms": 1.0,
    "mps": 1.0,
    "m_s": 1.0,
    "m-per-s": 1.0,
    "meter_per_second": 1.0,
    "meters_per_second": 1.0,
    "metre_per_second": 1.0,
    "metres_per_second": 1.0,
    "m·s⁻¹": 1.0,
    # kilometres per hour
    "km/h": 5.0 / 18.0,
    "kmh": 5.0 / 18.0,
    "kph": 5.0 / 18.0,
    "km_h": 5.0 / 18.0,
    "km-per-h": 5.0 / 18.0,
    "kilometer_per_hour": 5.0 / 18.0,
    "kilometers_per_hour": 5.0 / 18.0,
    "kilometre_per_hour": 5.0 / 18.0,
    "kilometres_per_hour": 5.0 / 18.0,
    "km·h⁻¹": 5.0 / 18.0,
    # knots (nautical miles per hour)
    "kt": 0.5144444444444445,
    "kts": 0.5144444444444445,
    "knot": 0.5144444444444445,
    "knots": 0.5144444444444445,
    "kn": 0.5144444444444445,
}

# Default gust tiers in canonical m/s.  Every edge has a clean km/h partner
# (5->18, 10->36, 15->54, 20->72, 25->90) so unit-swapped reports land in
# exactly the same 风速档.  Tiers are half-open [lower, upper).
DEFAULT_TIER_THRESHOLDS_MS: tuple[float, ...] = (5.0, 10.0, 15.0, 20.0, 25.0)

DEFAULT_WIND_POLICY: dict[str, Any] = {
    "enabled": True,
    "canonical_unit": CANONICAL_WIND_UNIT,
    "tier_thresholds_ms": list(DEFAULT_TIER_THRESHOLDS_MS),
    # Additive safety-score term: -score_weight * peak_ms / severity_reference_ms
    "score_weight": 0.35,
    "severity_reference_ms": 15.0,
    # Strict gust gate: peak >= block_threshold_ms is an early wind closure.
    "block_threshold_ms": 15.0,
    # No cold-start tolerance may ever relax a gust past this hard ceiling.
    "hard_ceiling_ms": 25.0,
    "cold_start": {
        "enabled": True,
        # Routes with climb_count >= climb_ref are considered warm (no tolerance).
        "climb_ref": 12,
        # Maximum relaxation in m/s for a completely unclimbed route.
        "max_tolerance_ms": 4.0,
        # Fraction of tolerance weighted by overhang_ratio (sparse overhang lines
        # are the ones the strict gate tends to mis-seal).
        "overhang_boost": 0.6,
    },
}

EVIDENCE_SCHEMA = "canyon_gust_evidence_v1"
BENCH_SCHEMA = "canyon_gust_bench_v1"
FUZZ_SCHEMA = "canyon_gust_fuzz_v1"

WIND_BLOCK_REASON = "WIND_GUST_CLOSED"
WIND_TOLERATED_REASON = "WIND_COLD_START_TOLERATED"
WIND_WITHIN_LIMIT_REASON = "WIND_WITHIN_LIMIT"
WIND_NO_DATA_REASON = "WIND_NO_DATA"
WIND_INVALID_REASON = "WIND_REPORT_INVALID"

# Field aliases accepted for historical climb frequency (攀登稀少信号).
CLIMB_COUNT_FIELD_ALIASES: tuple[str, ...] = (
    "climb_count",
    "climbs",
    "climb_total",
    "route_climbs",
    "historical_climbs",
    "ascent_count",
    "ascents",
    "total_ascents",
    "climb_frequency",
    "observation_count",
)

# Field aliases accepted for a route's embedded gust reading.
WIND_SPEED_FIELD_ALIASES: tuple[str, ...] = (
    "wind_speed_ms",
    "wind_speed",
    "wind_gust_ms",
    "gust_speed_ms",
    "gust_speed",
    "wind_gust",
    "peak_gust_ms",
    "peak_wind_ms",
)
WIND_UNIT_FIELD_ALIASES: tuple[str, ...] = ("wind_unit", "speed_unit", "unit")


class CanyonGustValidationError(ValueError):
    """Raised when a wind report or gust policy violates the calibration contract."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class WindTier:
    """One canonical 风速档 (wind-speed tier)."""

    code: str
    ordinal: int
    label_zh: str
    label_en: str
    lower_ms: float
    upper_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "ordinal": self.ordinal,
            "label_zh": self.label_zh,
            "label_en": self.label_en,
            "lower_ms": self.lower_ms,
            "upper_ms": None if self.upper_ms == float("inf") else self.upper_ms,
        }


@dataclass(frozen=True)
class WindObservation:
    """A single normalized gust report tied to a route and/or sector."""

    speed_ms: float
    raw_speed: float
    raw_unit: str
    route_id: str | None = None
    sector_name: str | None = None
    observation_id: str | None = None
    observed_utc: str | None = None
    batch_id: str | None = None
    source: str = "wind_report"

    def to_dict(self) -> dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "raw_speed": self.raw_speed,
            "raw_unit": self.raw_unit,
            "speed_ms": self.speed_ms,
            "observed_utc": self.observed_utc,
            "batch_id": self.batch_id,
            "source": self.source,
        }


@dataclass(frozen=True)
class WindGustSummary:
    """Streaming Welford + peak summary for one route/sector gust stream."""

    count: int
    peak_ms: float
    min_ms: float
    mean_ms: float
    m2: float
    variance: float
    variance_unbiased: float
    std_unbiased: float
    tier_code: str
    tier_ordinal: int
    tier_label_zh: str
    batch_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "batch_count": self.batch_count,
            "peak_ms": round(self.peak_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "mean_ms": round(self.mean_ms, 9),
            "variance": round(self.variance, 9),
            "variance_unbiased": round(self.variance_unbiased, 9),
            "std_unbiased": round(self.std_unbiased, 9),
            "tier_code": self.tier_code,
            "tier_ordinal": self.tier_ordinal,
            "tier_label_zh": self.tier_label_zh,
        }


@dataclass(frozen=True)
class ColdStartDecision:
    """System-computed cold-start tolerance for a sparsely climbed overhang line."""

    route_id: str
    climb_count: int
    overhang_ratio: float
    coldness: float
    tolerance_ms: float
    block_threshold_ms: float
    hard_ceiling_ms: float
    effective_threshold_ms: float
    enabled: bool
    formula: str
    inputs_hash: str
    decision_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "climb_count": self.climb_count,
            "overhang_ratio": round(self.overhang_ratio, 6),
            "coldness": round(self.coldness, 6),
            "tolerance_ms": round(self.tolerance_ms, 6),
            "block_threshold_ms": self.block_threshold_ms,
            "hard_ceiling_ms": self.hard_ceiling_ms,
            "effective_threshold_ms": round(self.effective_threshold_ms, 6),
            "enabled": self.enabled,
            "formula": self.formula,
            "inputs_hash": self.inputs_hash,
            "decision_hash": self.decision_hash,
        }


@dataclass(frozen=True)
class WindGateDecision:
    """Strict gust gate decision, optionally relaxed by a cold-start tolerance."""

    route_id: str
    available: bool
    decision: str  # BLOCK | ALLOW | NO_DATA
    reason_code: str
    peak_ms: float | None = None
    tier_code: str | None = None
    tier_ordinal: int | None = None
    tolerance_ms: float = 0.0
    effective_threshold_ms: float | None = None
    cold_start: ColdStartDecision | None = None
    evidence_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "available": self.available,
            "decision": self.decision,
            "reason_code": self.reason_code,
            "peak_ms": None if self.peak_ms is None else round(self.peak_ms, 6),
            "tier_code": self.tier_code,
            "tier_ordinal": self.tier_ordinal,
            "tolerance_ms": round(self.tolerance_ms, 6),
            "effective_threshold_ms": (
                None if self.effective_threshold_ms is None else round(self.effective_threshold_ms, 6)
            ),
            "cold_start": self.cold_start.to_dict() if self.cold_start is not None else None,
            "evidence_hash": self.evidence_hash,
        }


@dataclass(frozen=True)
class WindRouteCalibration:
    """Per-route wind calibration folded into the safety score and gate."""

    route_id: str
    sector_name: str
    available: bool
    observation_count: int
    batch_count: int
    peak_ms: float | None
    mean_ms: float | None
    variance_unbiased: float | None
    std_unbiased: float | None
    tier: WindTier | None
    wind_severity: float | None
    score_term: float
    gate: WindGateDecision
    evidence: dict[str, Any] = field(default_factory=dict)

    @property
    def tier_code(self) -> str | None:
        return self.tier.code if self.tier is not None else None

    @property
    def tier_ordinal(self) -> int | None:
        return self.tier.ordinal if self.tier is not None else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "route_id": self.route_id,
            "sector_name": self.sector_name,
            "available": self.available,
            "observation_count": self.observation_count,
            "batch_count": self.batch_count,
            "peak_ms": None if self.peak_ms is None else round(self.peak_ms, 6),
            "mean_ms": None if self.mean_ms is None else round(self.mean_ms, 9),
            "variance_unbiased": (
                None if self.variance_unbiased is None else round(self.variance_unbiased, 9)
            ),
            "std_unbiased": None if self.std_unbiased is None else round(self.std_unbiased, 9),
            "tier": self.tier.to_dict() if self.tier is not None else None,
            "wind_severity": None if self.wind_severity is None else round(self.wind_severity, 9),
            "score_term": round(self.score_term, 9),
            "gate": self.gate.to_dict(),
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class GustEvidenceBundle:
    """Verifiable credential bundling every per-route gust decision."""

    schema: str
    evidence_id: str
    config_hash: str
    policy_digest: str
    generated_utc: str
    canonical_unit: str
    tier_thresholds_ms: tuple[float, ...]
    decisions: tuple[dict[str, Any], ...]
    bundle_hash: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "evidence_id": self.evidence_id,
            "config_hash": self.config_hash,
            "policy_digest": self.policy_digest,
            "generated_utc": self.generated_utc,
            "canonical_unit": self.canonical_unit,
            "tier_thresholds_ms": list(self.tier_thresholds_ms),
            "decision_count": len(self.decisions),
            "decisions": list(self.decisions),
            "bundle_hash": self.bundle_hash,
        }


@dataclass(frozen=True)
class GustCalibrationReport:
    """Top-level output of the canyon gust calibration stage."""

    config_hash: str
    generated_utc: str
    policy_digest: str
    routes: tuple[WindRouteCalibration, ...]
    evidence: GustEvidenceBundle

    @property
    def wind_blocked_ids(self) -> tuple[str, ...]:
        return tuple(r.route_id for r in self.routes if r.gate.decision == "BLOCK")

    @property
    def cold_start_tolerated_ids(self) -> tuple[str, ...]:
        return tuple(
            r.route_id
            for r in self.routes
            if r.gate.reason_code == WIND_TOLERATED_REASON
        )

    @property
    def available_route_ids(self) -> tuple[str, ...]:
        return tuple(r.route_id for r in self.routes if r.available)

    def score_terms(self) -> dict[str, float]:
        return {r.route_id: r.score_term for r in self.routes}

    def block_reasons(self) -> dict[str, str]:
        return {
            r.route_id: r.gate.reason_code
            for r in self.routes
            if r.gate.decision == "BLOCK"
        }

    def notice_flags(self) -> dict[str, tuple[str, ...]]:
        notices: dict[str, tuple[str, ...]] = {}
        for r in self.routes:
            if r.gate.reason_code == WIND_TOLERATED_REASON:
                notices[r.route_id] = (WIND_TOLERATED_REASON,)
        return notices

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "canyon_gust_calibration_v1",
            "config_hash": self.config_hash,
            "policy_digest": self.policy_digest,
            "generated_utc": self.generated_utc,
            "canonical_unit": CANONICAL_WIND_UNIT,
            "route_count": len(self.routes),
            "available_route_count": len(self.available_route_ids),
            "wind_blocked_ids": list(self.wind_blocked_ids),
            "cold_start_tolerated_ids": list(self.cold_start_tolerated_ids),
            "routes": [r.to_dict() for r in self.routes],
            "evidence": self.evidence.to_dict(),
        }


@dataclass(frozen=True)
class RockwallObservationReport:
    """Single-pass reduction of a stream of rock-wall observations."""

    count: int
    peak_ms: float
    min_ms: float
    mean_ms: float
    variance_unbiased: float
    std_unbiased: float
    tier_counts: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "peak_ms": round(self.peak_ms, 6),
            "min_ms": round(self.min_ms, 6),
            "mean_ms": round(self.mean_ms, 9),
            "variance_unbiased": round(self.variance_unbiased, 9),
            "std_unbiased": round(self.std_unbiased, 9),
            "tier_counts": list(self.tier_counts),
        }


@dataclass(frozen=True)
class GustBenchReport:
    """Timing/memory comparison of the streaming kernel vs the materialized baseline."""

    n: int
    rounds: int
    seed: int
    baseline_best_sec: float
    baseline_median_sec: float
    stream_best_sec: float
    stream_median_sec: float
    speedup_ratio_best: float
    speedup_ratio_median: float
    target_speedup: float
    required_improvement_pct: float
    meets_30pct_target: bool
    baseline_peak_tracemalloc_kib: float
    stream_peak_tracemalloc_kib: float
    accumulator_state_bytes: int
    memory_scaling: tuple[dict[str, int], ...]
    result_matches_baseline: bool
    report_hash: str
    generated_utc: str

    @property
    def speedup_ratio(self) -> float:
        """Headline speedup (median-of-rounds ratio)."""
        return self.speedup_ratio_median

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": BENCH_SCHEMA,
            "n": self.n,
            "rounds": self.rounds,
            "seed": self.seed,
            "required_improvement_pct": self.required_improvement_pct,
            "target_speedup": self.target_speedup,
            "baseline": {
                "kernel": "materialized_normalized_list_then_multi_pass",
                "best_sec": round(self.baseline_best_sec, 6),
                "median_sec": round(self.baseline_median_sec, 6),
                "peak_tracemalloc_kib": round(self.baseline_peak_tracemalloc_kib, 2),
                "auxiliary_memory_complexity": "O(n)",
            },
            "streaming": {
                "kernel": "welford_single_pass_constant_state",
                "best_sec": round(self.stream_best_sec, 6),
                "median_sec": round(self.stream_median_sec, 6),
                "peak_tracemalloc_kib": round(self.stream_peak_tracemalloc_kib, 2),
                "accumulator_state_bytes": self.accumulator_state_bytes,
                "auxiliary_memory_complexity": "O(1)",
            },
            "speedup_ratio": round(self.speedup_ratio_median, 4),
            "speedup": round(self.speedup_ratio_median, 4),
            "speedup_ratio_best": round(self.speedup_ratio_best, 4),
            "speedup_ratio_median": round(self.speedup_ratio_median, 4),
            "improvement_pct": round((self.speedup_ratio_median - 1.0) * 100.0, 2),
            "meets_30pct_target": self.meets_30pct_target,
            "target_met": self.meets_30pct_target,
            "memory_scaling": list(self.memory_scaling),
            "result_matches_baseline": self.result_matches_baseline,
            "report_hash": self.report_hash,
            "generated_utc": self.generated_utc,
        }


@dataclass(frozen=True)
class GustFuzzReport:
    """Adversarial equivalence/fault-replay report with a verifiable hash."""

    cases: int
    seed: int
    all_passed: bool
    checks: tuple[dict[str, Any], ...]
    failures: tuple[str, ...]
    report_hash: str
    generated_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": FUZZ_SCHEMA,
            "cases": self.cases,
            "seed": self.seed,
            "all_passed": self.all_passed,
            "ok": self.all_passed,
            "checks": list(self.checks),
            "failure_count": len(self.failures),
            "failures": list(self.failures),
            "report_hash": self.report_hash,
            "generated_utc": self.generated_utc,
        }

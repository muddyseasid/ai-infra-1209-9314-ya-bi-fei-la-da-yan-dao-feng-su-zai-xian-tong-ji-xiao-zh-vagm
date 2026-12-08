"""Canyon gust calibration service: unit-safe tiers, batch-mergeable Welford
statistics, system-decided cold-start tolerance, and hashable evidence.

Invariants enforced here and covered by ``tests/test_canyon_gust_norm.py``:

* the same physical gust reported in ``m/s`` or ``km/h`` canonicalizes to the
  same value, 风速档, safety term and recommendation order;
* reports arriving in arbitrary batches reduce to the same summary via
  associative/commutative accumulator merge;
* the unbiased variance estimator is translation invariant and scales by the
  square of a global scale factor, and variance-based route ranks do not drift
  under global affine transforms;
* the rock-wall observation kernel is a single O(1)-state pass and the
  benchmark compares it against the materialized multi-pass baseline.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from .contracts import (
    BENCH_SCHEMA,
    CANONICAL_WIND_UNIT,
    CLIMB_COUNT_FIELD_ALIASES,
    DEFAULT_TIER_THRESHOLDS_MS,
    DEFAULT_WIND_POLICY,
    EVIDENCE_SCHEMA,
    FUZZ_SCHEMA,
    WIND_BLOCK_REASON,
    WIND_NO_DATA_REASON,
    WIND_SPEED_FIELD_ALIASES,
    WIND_TOLERATED_REASON,
    WIND_UNIT_FIELD_ALIASES,
    WIND_UNIT_FACTORS,
    WIND_WITHIN_LIMIT_REASON,
    CanyonGustValidationError,
    ColdStartDecision,
    GustBenchReport,
    GustCalibrationReport,
    GustEvidenceBundle,
    GustFuzzReport,
    RockwallObservationReport,
    WindGateDecision,
    WindGustSummary,
    WindObservation,
    WindRouteCalibration,
    WindTier,
)

TIER_LABELS_ZH: tuple[str, ...] = ("无风", "轻风", "强风", "疾风", "大风", "狂风")
TIER_LABELS_EN: tuple[str, ...] = (
    "calm_light",
    "moderate_breeze",
    "strong_breeze",
    "near_gale",
    "gale",
    "storm_gale",
)

_KMH_DIVISOR = 3.6
_MS_SUFFIX_FIELDS = {
    "wind_speed_ms",
    "wind_gust_ms",
    "gust_speed_ms",
    "peak_gust_ms",
    "peak_wind_ms",
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json_bytes(payload: Any) -> bytes:
    """Deterministic canonical JSON encoding used for all evidence hashes."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sha256_canonical(payload: Any) -> str:
    """SHA-256 hex digest of the canonical JSON representation."""
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ---------------------------------------------------------------------------
# Unit normalization and wind tiers
# ---------------------------------------------------------------------------


def canonicalize_unit(unit: str | None) -> str:
    """Return the recognized unit key (lower-cased) or raise on unknown units."""
    if unit is None or str(unit).strip() == "":
        return CANONICAL_WIND_UNIT
    key = str(unit).strip().lower().replace(" ", "")
    if key in WIND_UNIT_FACTORS:
        return key
    raise CanyonGustValidationError(
        "INVALID_WIND_UNIT",
        f"Unknown wind unit '{unit}', expected m/s or km/h (aliases supported)",
    )


def convert_wind_speed(value: float, unit: str | None = None, to_unit: str = CANONICAL_WIND_UNIT) -> float:
    """Convert a wind speed between supported units (default target is m/s)."""
    speed = float(value)
    if not math.isfinite(speed):
        raise CanyonGustValidationError("INVALID_WIND_SPEED", f"Wind speed must be finite, got {value}")
    if speed < 0.0:
        raise CanyonGustValidationError("INVALID_WIND_SPEED", f"Wind speed must be >= 0, got {value}")
    src_key = canonicalize_unit(unit)
    dst_key = canonicalize_unit(to_unit)
    ms = speed * WIND_UNIT_FACTORS[src_key]
    result = ms / WIND_UNIT_FACTORS[dst_key]
    return round(result, 6)


def normalize_wind_speed(value: float, unit: str | None = None) -> float:
    """Normalize one gust report to canonical m/s with representation-noise rounding."""
    if value is None:
        raise CanyonGustValidationError("INVALID_WIND_SPEED", "Wind speed value is required")
    return convert_wind_speed(value, unit=unit, to_unit=CANONICAL_WIND_UNIT)


def build_tier_table(thresholds_ms: Sequence[float] | None = None) -> tuple[WindTier, ...]:
    """Build the half-open tier table from ascending m/s edges."""
    edges = tuple(float(t) for t in (thresholds_ms or DEFAULT_TIER_THRESHOLDS_MS))
    if not edges or any(not math.isfinite(t) or t < 0.0 for t in edges):
        raise CanyonGustValidationError("INVALID_WIND_POLICY", "Tier thresholds must be non-negative finite numbers")
    if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
        raise CanyonGustValidationError("INVALID_WIND_POLICY", "Tier thresholds must be strictly ascending")
    tiers: list[WindTier] = []
    for idx in range(len(edges) + 1):
        lower = 0.0 if idx == 0 else edges[idx - 1]
        upper = float("inf") if idx == len(edges) else edges[idx]
        if idx < len(TIER_LABELS_ZH):
            zh, en = TIER_LABELS_ZH[idx], TIER_LABELS_EN[idx]
        else:
            zh, en = f"风速档{idx}", f"wind_tier_{idx}"
        tiers.append(
            WindTier(
                code=f"W{idx}",
                ordinal=idx,
                label_zh=zh,
                label_en=en,
                lower_ms=lower,
                upper_ms=upper,
            )
        )
    return tuple(tiers)


def tier_index_for_speed(speed_ms: float, thresholds_ms: Sequence[float]) -> int:
    """Return the ordinal of the half-open tier containing ``speed_ms``."""
    idx = 0
    for edge in thresholds_ms:
        if speed_ms >= float(edge):
            idx += 1
        else:
            break
    return idx


def classify_wind_tier(speed_ms: float, thresholds_ms: Sequence[float] | None = None) -> WindTier:
    """Classify a canonical m/s gust into its 风速档."""
    edges = tuple(float(t) for t in (thresholds_ms or DEFAULT_TIER_THRESHOLDS_MS))
    tiers = build_tier_table(edges)
    return tiers[tier_index_for_speed(float(speed_ms), edges)]


def wind_tier_code(speed_ms: float, thresholds_ms: Sequence[float] | None = None) -> str:
    return classify_wind_tier(speed_ms, thresholds_ms).code


# ---------------------------------------------------------------------------
# Unbiased variance and affine invariance helpers
# ---------------------------------------------------------------------------


def unbiased_variance(values: Sequence[float] | Iterable[float]) -> float:
    """Bessel-corrected sample variance (unbiased estimator of population variance)."""
    seq = list(values)
    n = len(seq)
    if n < 2:
        return 0.0
    mean = sum(seq) / n
    m2 = sum((x - mean) ** 2 for x in seq)
    return max(0.0, m2 / (n - 1))


def population_variance(values: Sequence[float] | Iterable[float]) -> float:
    seq = list(values)
    n = len(seq)
    if n == 0:
        return 0.0
    mean = sum(seq) / n
    return max(0.0, sum((x - mean) ** 2 for x in seq) / n)


def affine_standardize(values: Sequence[float]) -> list[float]:
    """Z-score stream with the unbiased std; invariant (up to sign) to affine maps."""
    acc = WindGustAccumulator()
    for value in values:
        acc.update_value(float(value))
    summary = acc.snapshot()
    if summary.count < 2 or summary.variance_unbiased <= 0.0:
        return [0.0] * len(values)
    std = math.sqrt(summary.variance_unbiased)
    return [(float(x) - summary.mean_ms) / std for x in values]


# ---------------------------------------------------------------------------
# Streaming mergeable Welford accumulator (O(1) auxiliary state)
# ---------------------------------------------------------------------------


class WindGustAccumulator:
    """Single-pass Welford mean/M2 plus peak/min tracking for a gust stream.

    The state is a fixed set of scalars (``__slots__``); it never retains the
    observed records, so auxiliary memory stays O(1) as the stream grows.
    Two accumulators can be merged with Chan's parallel Welford formula, which
    makes batch-arrival reductions associative.
    """

    __slots__ = ("_count", "_mean", "_m2", "_peak", "_min", "_batch_count")

    def __init__(self) -> None:
        self._count = 0
        self._mean = 0.0
        self._m2 = 0.0
        self._peak = 0.0
        self._min = 0.0
        self._batch_count = 0

    @property
    def count(self) -> int:
        return self._count

    @property
    def batch_count(self) -> int:
        return self._batch_count

    @property
    def state_bytes(self) -> int:
        return sys.getsizeof(self)

    def update_value(self, speed_ms: float) -> None:
        x = float(speed_ms)
        if not math.isfinite(x):
            raise CanyonGustValidationError("INVALID_WIND_SPEED", f"Non-finite wind speed: {speed_ms}")
        if self._count == 0:
            self._peak = x
            self._min = x
        self._count += 1
        delta = x - self._mean
        self._mean += delta / float(self._count)
        delta2 = x - self._mean
        self._m2 += delta * delta2
        if x > self._peak:
            self._peak = x
        if x < self._min:
            self._min = x

    def update(self, value: float, unit: str | None = None) -> None:
        self.update_value(normalize_wind_speed(value, unit))

    def ingest(self, records: Iterable[Any]) -> "WindGustAccumulator":
        """Ingest one arrival batch (mappings or WindObservation records)."""
        fed = 0
        for record in records:
            obs = record if isinstance(record, WindObservation) else coerce_wind_observation(record)
            self.update_value(obs.speed_ms)
            fed += 1
        if fed > 0:
            self._batch_count += 1
        return self

    def merge(self, other: "WindGustAccumulator") -> "WindGustAccumulator":
        """Merge another accumulator into this one (parallel Welford combine)."""
        n1, n2 = self._count, other._count
        if n2 == 0:
            return self
        if n1 == 0:
            self._count = other._count
            self._mean = other._mean
            self._m2 = other._m2
            self._peak = other._peak
            self._min = other._min
            self._batch_count += other._batch_count
            return self
        n = n1 + n2
        delta = other._mean - self._mean
        mean = self._mean + delta * (n2 / float(n))
        m2 = self._m2 + other._m2 + delta * delta * (n1 * n2 / float(n))
        self._mean = mean
        self._m2 = m2
        self._count = n
        self._peak = max(self._peak, other._peak)
        self._min = min(self._min, other._min)
        self._batch_count += other._batch_count
        return self

    @classmethod
    def merge_all(cls, accumulators: Iterable["WindGustAccumulator"]) -> "WindGustAccumulator":
        merged = cls()
        for acc in accumulators:
            merged.merge(acc)
        return merged

    def snapshot(self, thresholds_ms: Sequence[float] | None = None) -> WindGustSummary:
        edges = tuple(float(t) for t in (thresholds_ms or DEFAULT_TIER_THRESHOLDS_MS))
        if self._count == 0:
            tier = build_tier_table(edges)[0]
            return WindGustSummary(
                count=0,
                peak_ms=0.0,
                min_ms=0.0,
                mean_ms=0.0,
                m2=0.0,
                variance=0.0,
                variance_unbiased=0.0,
                std_unbiased=0.0,
                tier_code=tier.code,
                tier_ordinal=tier.ordinal,
                tier_label_zh=tier.label_zh,
                batch_count=self._batch_count,
            )
        variance = max(0.0, self._m2 / float(self._count))
        variance_unbiased = max(0.0, self._m2 / float(self._count - 1)) if self._count > 1 else 0.0
        tier_idx = tier_index_for_speed(self._peak, edges)
        tier = build_tier_table(edges)[tier_idx]
        return WindGustSummary(
            count=self._count,
            peak_ms=self._peak,
            min_ms=self._min,
            mean_ms=self._mean,
            m2=self._m2,
            variance=variance,
            variance_unbiased=variance_unbiased,
            std_unbiased=math.sqrt(variance_unbiased),
            tier_code=tier.code,
            tier_ordinal=tier.ordinal,
            tier_label_zh=tier.label_zh,
            batch_count=self._batch_count,
        )


def reduce_wind_batches(
    batches: Sequence[Sequence[Mapping[str, Any] | WindObservation]],
    thresholds_ms: Sequence[float] | None = None,
) -> WindGustSummary:
    """Reduce separately arriving batches by merging per-batch accumulators."""
    accs: list[WindGustAccumulator] = []
    for batch in batches:
        batch_acc = WindGustAccumulator()
        batch_acc.ingest(batch)
        accs.append(batch_acc)
    return WindGustAccumulator.merge_all(accs).snapshot(thresholds_ms)


# ---------------------------------------------------------------------------
# Observation extraction from loose JSON-shaped records
# ---------------------------------------------------------------------------


def _first_present(mapping: Mapping[str, Any], aliases: Sequence[str]) -> tuple[str, Any] | None:
    for key in aliases:
        if key in mapping and mapping[key] is not None:
            return key, mapping[key]
    return None


def coerce_wind_observation(
    raw: Mapping[str, Any],
    *,
    source: str = "wind_report",
    default_route_id: str | None = None,
    default_sector: str | None = None,
) -> WindObservation:
    """Coerce a JSON-shaped wind report (any supported unit spelling) to canonical form."""
    if not isinstance(raw, Mapping):
        raise CanyonGustValidationError("INVALID_WIND_REPORT", f"Wind report must be an object, got {type(raw)!r}")

    found = _first_present(raw, WIND_SPEED_FIELD_ALIASES)
    if found is None:
        raise CanyonGustValidationError("INVALID_WIND_REPORT", "Wind report missing wind speed field")
    speed_key, raw_speed = found

    unit_found = _first_present(raw, WIND_UNIT_FIELD_ALIASES)
    explicit_unit = str(unit_found[1]) if unit_found is not None else None
    if speed_key in _MS_SUFFIX_FIELDS and explicit_unit is None:
        unit = CANONICAL_WIND_UNIT
    else:
        unit = explicit_unit or CANONICAL_WIND_UNIT

    speed_ms = normalize_wind_speed(raw_speed, unit)

    route_id = raw.get("route_id") or raw.get("route") or default_route_id
    sector = raw.get("sector_name") or raw.get("sector") or default_sector
    obs_id = raw.get("observation_id") or raw.get("obs_id") or raw.get("report_id")
    observed = raw.get("observed_utc") or raw.get("timestamp") or raw.get("observed_at")
    batch_id = raw.get("batch_id") or raw.get("batch")

    return WindObservation(
        speed_ms=speed_ms,
        raw_speed=float(raw_speed),
        raw_unit=str(unit),
        route_id=str(route_id) if route_id is not None else None,
        sector_name=str(sector) if sector is not None else None,
        observation_id=str(obs_id) if obs_id is not None else None,
        observed_utc=str(observed) if observed is not None else None,
        batch_id=str(batch_id) if batch_id is not None else None,
        source=source,
    )


def extract_climb_count(route: Mapping[str, Any]) -> int:
    found = _first_present(route, CLIMB_COUNT_FIELD_ALIASES)
    if found is None:
        return 0
    key, value = found
    try:
        count = int(float(value))
    except (TypeError, ValueError) as exc:
        raise CanyonGustValidationError(
            "INVALID_CLIMB_COUNT", f"Route '{route.get('route_id', '?')}' has non-numeric {key}={value!r}"
        ) from exc
    return max(0, count)


# ---------------------------------------------------------------------------
# Policy compilation and cold-start tolerance (system-decided)
# ---------------------------------------------------------------------------


def compile_wind_policy(policy: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge policy ``wind_calibration`` over the safe defaults and validate it."""
    compiled: dict[str, Any] = json.loads(json.dumps(DEFAULT_WIND_POLICY))
    if policy is not None:
        raw_wind = policy.get("wind_calibration")
        if isinstance(raw_wind, Mapping):
            for key, value in raw_wind.items():
                if key == "cold_start" and isinstance(value, Mapping):
                    cs = dict(compiled["cold_start"])
                    cs.update(dict(value))
                    compiled["cold_start"] = cs
                else:
                    compiled[key] = value
    thresholds = tuple(float(t) for t in compiled.get("tier_thresholds_ms") or DEFAULT_TIER_THRESHOLDS_MS)
    build_tier_table(thresholds)  # validates ordering
    compiled["tier_thresholds_ms"] = list(thresholds)

    compiled["score_weight"] = max(0.0, float(compiled.get("score_weight", 0.35)))
    ref = float(compiled.get("severity_reference_ms", 15.0))
    if ref <= 0.0:
        raise CanyonGustValidationError("INVALID_WIND_POLICY", "severity_reference_ms must be > 0")
    compiled["severity_reference_ms"] = ref

    block = float(compiled.get("block_threshold_ms", 15.0))
    ceiling = float(compiled.get("hard_ceiling_ms", 25.0))
    if block < 0.0 or ceiling < 0.0:
        raise CanyonGustValidationError("INVALID_WIND_POLICY", "Wind thresholds must be non-negative")
    if ceiling < block:
        raise CanyonGustValidationError(
            "INVALID_WIND_POLICY", "hard_ceiling_ms must be >= block_threshold_ms"
        )
    compiled["block_threshold_ms"] = block
    compiled["hard_ceiling_ms"] = ceiling

    cs = compiled["cold_start"]
    cs["enabled"] = bool(cs.get("enabled", True))
    cs["climb_ref"] = max(1, int(cs.get("climb_ref", 12)))
    cs["max_tolerance_ms"] = max(0.0, float(cs.get("max_tolerance_ms", 4.0)))
    cs["overhang_boost"] = clamp(float(cs.get("overhang_boost", 0.6)), 0.0, 1.0)
    return compiled


COLD_START_FORMULA = (
    "tolerance_ms = max_tolerance_ms * clamp(1 - climb_count/climb_ref, 0, 1) "
    "* (1 - overhang_boost + overhang_boost*overhang_ratio); "
    "effective_threshold_ms = min(hard_ceiling_ms, block_threshold_ms + tolerance_ms)"
)


def compute_cold_start_decision(
    *,
    route_id: str,
    climb_count: int,
    overhang_ratio: float,
    wind_policy: Mapping[str, Any],
) -> ColdStartDecision:
    """Deterministically decide the cold-start tolerance for one route."""
    cs = wind_policy["cold_start"]
    block = float(wind_policy["block_threshold_ms"])
    ceiling = float(wind_policy["hard_ceiling_ms"])
    climb_ref = int(cs["climb_ref"])
    max_tol = float(cs["max_tolerance_ms"])
    boost = float(cs["overhang_boost"])

    climb_count = max(0, int(climb_count))
    overhang = clamp(float(overhang_ratio), 0.0, 1.0)
    if cs["enabled"]:
        coldness = clamp(1.0 - climb_count / float(climb_ref), 0.0, 1.0)
        overhang_weight = 1.0 - boost + boost * overhang
        tolerance = max_tol * coldness * overhang_weight
    else:
        coldness = 0.0
        tolerance = 0.0

    effective = min(ceiling, block + tolerance)
    inputs = {
        "route_id": route_id,
        "climb_count": climb_count,
        "overhang_ratio": round(overhang, 6),
        "coldness": round(coldness, 9),
        "block_threshold_ms": block,
        "hard_ceiling_ms": ceiling,
        "climb_ref": climb_ref,
        "max_tolerance_ms": max_tol,
        "overhang_boost": boost,
        "cold_start_enabled": bool(cs["enabled"]),
    }
    inputs_hash = sha256_canonical(inputs)
    decision_body = {
        "route_id": route_id,
        "tolerance_ms": round(tolerance, 9),
        "effective_threshold_ms": round(effective, 9),
        "inputs_hash": inputs_hash,
        "formula": COLD_START_FORMULA,
    }
    decision_hash = sha256_canonical(decision_body)
    return ColdStartDecision(
        route_id=route_id,
        climb_count=climb_count,
        overhang_ratio=overhang,
        coldness=coldness,
        tolerance_ms=tolerance,
        block_threshold_ms=block,
        hard_ceiling_ms=ceiling,
        effective_threshold_ms=effective,
        enabled=bool(cs["enabled"]),
        formula=COLD_START_FORMULA,
        inputs_hash=inputs_hash,
        decision_hash=decision_hash,
    )


# ---------------------------------------------------------------------------
# High-level calibration service
# ---------------------------------------------------------------------------


class CanyonGustCalibrationService:
    """Calibrates canyon gusts into 风速档, safety score terms and gated decisions."""

    def __init__(self) -> None:
        # Stateless: every call is deterministic given policy + reports.
        pass

    # -- ingestion grouping -------------------------------------------------

    def _route_views(self, routes: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        views: list[dict[str, Any]] = []
        seen: set[str] = set()
        for idx, route in enumerate(routes):
            if not isinstance(route, Mapping):
                continue
            rid = str(route.get("route_id") or f"ROUTE-INDEX-{idx}")
            if rid in seen:
                # Keep the first view, matching intake de-duplication discipline.
                continue
            seen.add(rid)
            view = dict(route)
            view["route_id"] = rid
            view.setdefault("sector_name", "default_sector")
            views.append(view)
        return views

    def _collect_grouped_observations(
        self,
        views: Sequence[Mapping[str, Any]],
        wind_reports: Sequence[Mapping[str, Any] | WindObservation] | None,
        wind_batches: Sequence[Sequence[Mapping[str, Any] | WindObservation]] | None,
    ) -> dict[str, list[tuple[str, WindObservation]]]:
        """Group observations by route, preserving batch keys for merge reduction."""
        sector_to_routes: dict[str, list[str]] = {}
        for view in views:
            sector = str(view.get("sector_name") or "default_sector")
            sector_to_routes.setdefault(sector, []).append(str(view["route_id"]))

        grouped: dict[str, list[tuple[str, WindObservation]]] = {str(v["route_id"]): [] for v in views}

        def attach(raw: Mapping[str, Any] | WindObservation, batch_key: str) -> None:
            obs = raw if isinstance(raw, WindObservation) else coerce_wind_observation(raw)
            targets: list[str] = []
            if obs.route_id is not None and obs.route_id in grouped:
                targets.append(obs.route_id)
            elif obs.route_id is not None and obs.route_id not in grouped:
                # Report for a route outside the accepted slate: ignore but never crash.
                return
            if obs.sector_name is not None:
                for rid in sector_to_routes.get(obs.sector_name, []):
                    if rid not in targets:
                        targets.append(rid)
            if not targets and obs.sector_name is None and obs.route_id is None:
                # Global canyon report applies to every route in the slate.
                targets = list(grouped.keys())
            for rid in targets:
                grouped[rid].append((batch_key, obs))

        # 1) Embedded per-route readings are each their own arrival batch.
        for view in views:
            if _first_present(view, WIND_SPEED_FIELD_ALIASES) is not None:
                try:
                    obs = coerce_wind_observation(
                        view,
                        source="candidate",
                        default_route_id=str(view["route_id"]),
                        default_sector=str(view.get("sector_name") or "default_sector"),
                    )
                except CanyonGustValidationError:
                    raise
                grouped[str(view["route_id"])].append((f"candidate:{view['route_id']}", obs))

        # 2) Explicit batches (the batch-arrival contract).
        for bi, batch in enumerate(wind_batches or ()):
            for raw in batch:
                attach(raw, f"batch:{bi}")

        # 3) Flat report stream is one consolidated batch (batch_id kept if present).
        for ri, raw in enumerate(wind_reports or ()):
            if isinstance(raw, WindObservation):
                key = raw.batch_id or f"report:{ri}"
                attach(raw, key)
            else:
                try:
                    probe = coerce_wind_observation(raw)
                except CanyonGustValidationError:
                    raise
                key = probe.batch_id or f"flat:{ri}"
                attach(raw, key)

        return grouped

    def calibrate(
        self,
        routes: Sequence[Mapping[str, Any]],
        policy: Mapping[str, Any] | None = None,
        config_hash: str = "canyon-gust-local",
        *,
        wind_reports: Sequence[Mapping[str, Any] | WindObservation] | None = None,
        wind_batches: Sequence[Sequence[Mapping[str, Any] | WindObservation]] | None = None,
        generated_utc: str | None = None,
    ) -> GustCalibrationReport:
        """Produce per-route wind tiers, score terms, gate decisions and evidence."""
        wind_policy = compile_wind_policy(policy)
        thresholds = tuple(wind_policy["tier_thresholds_ms"])
        tiers = build_tier_table(thresholds)
        policy_digest = sha256_canonical(wind_policy)
        now = generated_utc or utc_now_iso()
        enabled = bool(wind_policy.get("enabled", True))

        views = self._route_views(routes)
        grouped = self._collect_grouped_observations(views, wind_reports, wind_batches)

        calibrations: list[WindRouteCalibration] = []
        evidence_records: list[dict[str, Any]] = []

        for view in views:
            rid = str(view["route_id"])
            sector = str(view.get("sector_name") or "default_sector")
            overhang = float(view.get("overhang_ratio", 0.15) or 0.0)
            climb_count = extract_climb_count(view)

            cold = compute_cold_start_decision(
                route_id=rid,
                climb_count=climb_count,
                overhang_ratio=overhang,
                wind_policy=wind_policy,
            )

            entries = grouped.get(rid, [])
            if not enabled or not entries:
                gate = WindGateDecision(
                    route_id=rid,
                    available=False,
                    decision="ALLOW",
                    reason_code=WIND_NO_DATA_REASON if not entries else WIND_WITHIN_LIMIT_REASON,
                    tolerance_ms=cold.tolerance_ms,
                    effective_threshold_ms=cold.effective_threshold_ms,
                    cold_start=cold,
                    evidence_hash="",
                )
                evidence = self._build_evidence_record(
                    route_id=rid, sector=sector, summary=None, tier=None,
                    cold=cold, gate=gate, thresholds=thresholds, wind_policy=wind_policy,
                )
                gate = self._attach_gate_hash(gate, evidence["record_hash"])
                evidence["gate"] = gate.to_dict()
                calibrations.append(
                    WindRouteCalibration(
                        route_id=rid, sector_name=sector, available=False,
                        observation_count=0, batch_count=0, peak_ms=None, mean_ms=None,
                        variance_unbiased=None, std_unbiased=None, tier=None,
                        wind_severity=None, score_term=0.0, gate=gate, evidence=evidence,
                    )
                )
                evidence_records.append(evidence)
                continue

            # Reduce per-batch accumulators via merge (batch-order independent).
            batch_keys: dict[str, list[WindObservation]] = {}
            for batch_key, obs in entries:
                batch_keys.setdefault(batch_key, []).append(obs)
            batch_accs: list[WindGustAccumulator] = []
            for obs_list in batch_keys.values():
                acc = WindGustAccumulator()
                acc.ingest(obs_list)
                batch_accs.append(acc)
            summary = WindGustAccumulator.merge_all(batch_accs).snapshot(thresholds)
            tier = tiers[summary.tier_ordinal]

            ref = float(wind_policy["severity_reference_ms"])
            severity = summary.peak_ms / ref
            score_term = -float(wind_policy["score_weight"]) * severity

            if summary.peak_ms >= cold.effective_threshold_ms:
                decision, reason = "BLOCK", WIND_BLOCK_REASON
            elif cold.tolerance_ms > 0.0 and summary.peak_ms >= float(wind_policy["block_threshold_ms"]):
                decision, reason = "ALLOW", WIND_TOLERATED_REASON
            else:
                decision, reason = "ALLOW", WIND_WITHIN_LIMIT_REASON

            gate = WindGateDecision(
                route_id=rid,
                available=True,
                decision=decision,
                reason_code=reason,
                peak_ms=summary.peak_ms,
                tier_code=tier.code,
                tier_ordinal=tier.ordinal,
                tolerance_ms=cold.tolerance_ms,
                effective_threshold_ms=cold.effective_threshold_ms,
                cold_start=cold,
            )
            evidence = self._build_evidence_record(
                route_id=rid, sector=sector, summary=summary, tier=tier,
                cold=cold, gate=gate, thresholds=thresholds, wind_policy=wind_policy,
                severity=severity, score_term=score_term,
            )
            gate = self._attach_gate_hash(gate, evidence["record_hash"])
            evidence["gate"] = gate.to_dict()

            calibrations.append(
                WindRouteCalibration(
                    route_id=rid,
                    sector_name=sector,
                    available=True,
                    observation_count=summary.count,
                    batch_count=summary.batch_count,
                    peak_ms=summary.peak_ms,
                    mean_ms=summary.mean_ms,
                    variance_unbiased=summary.variance_unbiased,
                    std_unbiased=summary.std_unbiased,
                    tier=tier,
                    wind_severity=severity,
                    score_term=score_term,
                    gate=gate,
                    evidence=evidence,
                )
            )
            evidence_records.append(evidence)

        # Deterministic ordering of credentials by route id.
        evidence_records.sort(key=lambda rec: rec["route_id"])
        calibrations.sort(key=lambda cal: cal.route_id)

        bundle_body = {
            "schema": EVIDENCE_SCHEMA,
            "config_hash": config_hash,
            "policy_digest": policy_digest,
            "generated_utc": now,
            "canonical_unit": CANONICAL_WIND_UNIT,
            "tier_thresholds_ms": list(thresholds),
            "decisions": evidence_records,
        }
        bundle_hash = sha256_canonical(bundle_body)
        bundle = GustEvidenceBundle(
            schema=EVIDENCE_SCHEMA,
            evidence_id=f"GUST-EVID-{bundle_hash[:12]}",
            config_hash=config_hash,
            policy_digest=policy_digest,
            generated_utc=now,
            canonical_unit=CANONICAL_WIND_UNIT,
            tier_thresholds_ms=thresholds,
            decisions=tuple(evidence_records),
            bundle_hash=bundle_hash,
        )
        return GustCalibrationReport(
            config_hash=config_hash,
            generated_utc=now,
            policy_digest=policy_digest,
            routes=tuple(calibrations),
            evidence=bundle,
        )

    def calibrate_payload(
        self,
        payload: Mapping[str, Any],
        policy: Mapping[str, Any] | None = None,
        config_hash: str = "canyon-gust-cli",
    ) -> GustCalibrationReport:
        """Calibrate a CLI/HTTP gust scenario document."""
        routes = payload.get("candidates") or payload.get("routes") or []
        wind_reports = (
            payload.get("wind_reports")
            or payload.get("gust_reports")
            or payload.get("wind_observations")
            or payload.get("observations")
        )
        wind_batches = payload.get("wind_batches") or payload.get("gust_batches")
        return self.calibrate(
            routes=routes if isinstance(routes, Sequence) else [],
            policy=policy,
            config_hash=config_hash,
            wind_reports=wind_reports if isinstance(wind_reports, Sequence) else None,
            wind_batches=wind_batches if isinstance(wind_batches, Sequence) else None,
        )

    # -- evidence -----------------------------------------------------------

    @staticmethod
    def _record_hash(record: Mapping[str, Any]) -> str:
        """Hash a decision record with self-referential hash pointers normalized out."""
        normalized = json.loads(canonical_json_bytes(dict(record)))
        normalized.pop("record_hash", None)
        gate = normalized.get("gate")
        if isinstance(gate, dict):
            # gate.evidence_hash is a pointer back to this record hash, so the
            # content hash is computed over the decision before that pointer is set.
            gate["evidence_hash"] = ""
        return sha256_canonical(normalized)

    @classmethod
    def _attach_gate_hash(cls, gate: WindGateDecision, evidence_hash: str) -> WindGateDecision:
        if gate.evidence_hash == evidence_hash:
            return gate
        return WindGateDecision(
            route_id=gate.route_id,
            available=gate.available,
            decision=gate.decision,
            reason_code=gate.reason_code,
            peak_ms=gate.peak_ms,
            tier_code=gate.tier_code,
            tier_ordinal=gate.tier_ordinal,
            tolerance_ms=gate.tolerance_ms,
            effective_threshold_ms=gate.effective_threshold_ms,
            cold_start=gate.cold_start,
            evidence_hash=evidence_hash,
        )

    @staticmethod
    def _build_evidence_record(
        *,
        route_id: str,
        sector: str,
        summary: WindGustSummary | None,
        tier: WindTier | None,
        cold: ColdStartDecision,
        gate: WindGateDecision,
        thresholds: Sequence[float],
        wind_policy: Mapping[str, Any],
        severity: float | None = None,
        score_term: float = 0.0,
    ) -> dict[str, Any]:
        record: dict[str, Any] = {
            "schema": "canyon_gust_decision_v1",
            "route_id": route_id,
            "sector_name": sector,
            "canonical_unit": CANONICAL_WIND_UNIT,
            "tier_thresholds_ms": list(thresholds),
            "block_threshold_ms": float(wind_policy["block_threshold_ms"]),
            "hard_ceiling_ms": float(wind_policy["hard_ceiling_ms"]),
            "observed": summary.to_dict() if summary is not None else None,
            "tier": tier.to_dict() if tier is not None else None,
            "wind_severity": None if severity is None else round(severity, 9),
            "score_term": round(score_term, 9),
            "cold_start": cold.to_dict(),
            "gate": gate.to_dict(),
        }
        record["record_hash"] = CanyonGustCalibrationService._record_hash(record)
        return record

    @classmethod
    def verify_evidence_document(cls, document: Mapping[str, Any]) -> dict[str, Any]:
        """Recompute record and bundle hashes of an exported evidence document."""
        if not isinstance(document, Mapping):
            raise CanyonGustValidationError("INVALID_EVIDENCE", "Evidence document must be a JSON object")
        stored_bundle_hash = document.get("bundle_hash")
        # The bundle hash seals exactly the body produced at calibration time;
        # evidence_id/decision_count/bundle_hash are envelope fields.
        sealed_fields = (
            "schema",
            "config_hash",
            "policy_digest",
            "generated_utc",
            "canonical_unit",
            "tier_thresholds_ms",
            "decisions",
        )
        body = {k: document[k] for k in sealed_fields if k in document}
        recomputed_bundle = sha256_canonical(body)
        record_results: list[dict[str, Any]] = []
        records = document.get("decisions") or []
        for rec in records:
            if not isinstance(rec, Mapping):
                continue
            stored = rec.get("record_hash")
            recomputed = cls._record_hash(rec)
            pointer_ok = isinstance(rec.get("gate"), Mapping) and rec["gate"].get("evidence_hash") == stored
            record_results.append(
                {
                    "route_id": rec.get("route_id"),
                    "record_hash_match": stored == recomputed,
                    "evidence_pointer_match": bool(pointer_ok),
                    "stored_record_hash": stored,
                    "recomputed_record_hash": recomputed,
                }
            )
        records_ok = all(
            item["record_hash_match"] and item["evidence_pointer_match"] for item in record_results
        )
        bundle_ok = stored_bundle_hash == recomputed_bundle
        return {
            "valid": bool(bundle_ok and records_ok),
            "bundle_hash_match": bundle_ok,
            "stored_bundle_hash": stored_bundle_hash,
            "recomputed_bundle_hash": recomputed_bundle,
            "record_count": len(record_results),
            "all_record_hashes_match": records_ok,
            "records": record_results,
        }

    @staticmethod
    def export_evidence_atomic(bundle: GustEvidenceBundle | Mapping[str, Any], output_path: str | os.PathLike[str]) -> dict[str, Any]:
        """Atomically write the evidence bundle JSON via temp + fsync + os.replace."""
        document = bundle.to_dict() if isinstance(bundle, GustEvidenceBundle) else dict(bundle)
        target = os.fspath(output_path)
        target_path = os.path.abspath(target)
        parent = os.path.dirname(target_path) or "."
        os.makedirs(parent, exist_ok=True)
        serialized = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        data_bytes = serialized.encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".canyon_gust_evidence_", suffix=".tmp", dir=parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target_path)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return {
            "export_path": target_path,
            "evidence_id": document.get("evidence_id"),
            "bundle_hash": document.get("bundle_hash"),
            "decision_count": document.get("decision_count", len(document.get("decisions") or [])),
            "bytes_written": len(data_bytes),
        }

    # -- recommendation ordering -------------------------------------------

    @staticmethod
    def recommendation_order(
        report: GustCalibrationReport,
        base_scores: Mapping[str, float] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Return (allowed_order, blocked_ids) using the ranker's sort contract.

        Sort key is ``(-(base_logit + wind_score_term), route_id)``; wind-blocked
        routes are separated exactly as the safety ranker does.
        """
        base_scores = base_scores or {}
        allowed: list[WindRouteCalibration] = []
        blocked: list[str] = []
        for cal in report.routes:
            if cal.gate.decision == "BLOCK":
                blocked.append(cal.route_id)
            else:
                allowed.append(cal)
        allowed.sort(
            key=lambda c: (
                -(float(base_scores.get(c.route_id, 0.0)) + c.score_term),
                c.route_id,
            )
        )
        return [c.route_id for c in allowed], sorted(blocked)

    # -- benchmark and fuzz -------------------------------------------------

    def run_observation_benchmark(
        self,
        n: int = 10_000,
        rounds: int = 5,
        seed: int = 20261208,
        target_speedup: float = 1.3,
    ) -> GustBenchReport:
        """Time the optimized single-pass kernel against the materialized baseline."""
        if n <= 0:
            raise CanyonGustValidationError("INVALID_PARAMETERS", "benchmark n must be positive")
        rounds = max(1, int(rounds))
        rows = generate_observation_rows(n, seed=seed)

        baseline_result = process_rockwall_observations_naive(rows)
        stream_result = process_rockwall_observations(rows)
        matches = _reports_equivalent(baseline_result, stream_result)

        def _time(fn: Any, data: Any) -> list[float]:
            fn(data)  # warmup / cache warming
            samples: list[float] = []
            for _ in range(rounds):
                t0 = time.perf_counter()
                fn(data)
                samples.append(time.perf_counter() - t0)
            return samples

        baseline_samples = _time(process_rockwall_observations_naive, rows)
        stream_samples = _time(process_rockwall_observations, rows)
        baseline_best = min(baseline_samples)
        stream_best = min(stream_samples)
        baseline_median = sorted(baseline_samples)[len(baseline_samples) // 2]
        stream_median = sorted(stream_samples)[len(stream_samples) // 2]

        baseline_mem_kib = _tracemalloc_peak_kib(process_rockwall_observations_naive, rows)
        stream_mem_kib = _tracemalloc_peak_kib(process_rockwall_observations, _row_generator(n, seed))

        scaling: list[dict[str, int]] = []
        for size in (100, 10_000, 100_000):
            acc = WindGustAccumulator()
            gen = _row_generator(size, seed=seed + 1)
            for row in gen:
                acc.update_value(normalize_wind_speed(row["wind_speed"], row.get("wind_unit")))
            scaling.append({"n": size, "state_bytes": acc.state_bytes, "retained_records": 0})

        speedup_best = baseline_best / stream_best if stream_best > 0 else float("inf")
        speedup_median = baseline_median / stream_median if stream_median > 0 else float("inf")
        required = target_speedup - 1.0

        body = {
            "n": n,
            "rounds": rounds,
            "seed": seed,
            "baseline_best_sec": baseline_best,
            "baseline_median_sec": baseline_median,
            "stream_best_sec": stream_best,
            "stream_median_sec": stream_median,
            "speedup_ratio_best": speedup_best,
            "speedup_ratio_median": speedup_median,
            "target_speedup": target_speedup,
            "required_improvement_pct": required * 100.0,
            "meets_30pct_target": speedup_median >= target_speedup,
            "baseline_peak_tracemalloc_kib": baseline_mem_kib,
            "stream_peak_tracemalloc_kib": stream_mem_kib,
            "accumulator_state_bytes": WindGustAccumulator().state_bytes,
            "memory_scaling": tuple(scaling),
            "result_matches_baseline": matches,
            "generated_utc": utc_now_iso(),
        }
        report_hash = sha256_canonical(_bench_hash_body(body))
        return GustBenchReport(report_hash=report_hash, **body)  # type: ignore[arg-type]

    def run_fuzz(self, cases: int = 2000, seed: int = 20261208) -> GustFuzzReport:
        """Adversarial replay of unit, batch, affine and cold-start invariants."""
        rnd = random.Random(seed)
        failures: list[str] = []
        checks: list[dict[str, Any]] = []
        svc = self

        def record_check(name: str, case_count: int, ok: bool, detail: str = "") -> None:
            checks.append({"name": name, "cases": case_count, "passed": bool(ok), "detail": detail})
            if not ok and len(failures) < 20:
                failures.append(f"{name}: {detail}")

        route_specs = [
            ("R-OH-01", "canyon_west", 0.62, 0),
            ("R-OH-02", "canyon_west", 0.55, 2),
            ("R-LOW-01", "canyon_east", 0.12, 0),
            ("R-WARM-01", "canyon_west", 0.40, 18),
            ("R-MID-01", "canyon_east", 0.25, 6),
            ("R-HIGH-01", "canyon_east", 0.08, 25),
        ]
        routes = [
            {"route_id": rid, "sector_name": sec, "overhang_ratio": oh, "climb_count": cc}
            for rid, sec, oh, cc in route_specs
        ]
        base_scores = {rid: 2.0 + i * 0.37 for i, (rid, *_rest) in enumerate(route_specs)}
        policy = dict(DEFAULT_WIND_POLICY)

        # Check 1+2: unit equivalence and arbitrary batch splits, end-to-end order.
        trial_count = max(1, cases // 4)
        unit_mismatches = 0
        order_mismatches = 0
        batch_mismatches = 0
        for trial in range(trial_count):
            speeds = [rnd.randint(0, 300) / 10.0 for _ in routes]
            reports_ms = [
                {"route_id": rid, "wind_speed": v, "wind_unit": "m/s", "batch_id": f"t{trial}"}
                for (rid, *_), v in zip(route_specs, speeds)
            ]
            reports_kmh = [
                {"route_id": rid, "wind_speed": v * _KMH_DIVISOR, "wind_unit": "km/h"}
                for (rid, *_), v in zip(route_specs, speeds)
            ]
            # Random partition of the m/s reports into batches.
            indices = list(range(len(reports_ms)))
            rnd.shuffle(indices)
            cut1 = rnd.randint(1, len(indices) - 1)
            cut2 = rnd.randint(cut1 + 1, len(indices)) if len(indices) > 2 else len(indices)
            batches: list[list[dict[str, Any]]] = [
                [reports_ms[i] for i in indices[:cut1]],
                [reports_ms[i] for i in indices[cut1:cut2]],
                [reports_ms[i] for i in indices[cut2:]],
            ]
            batches = [b for b in batches if b]
            # Mixed-unit consolidated reports (same physical gusts).
            mixed = []
            for i, ((rid, *_), v) in enumerate(zip(route_specs, speeds)):
                if i & 1:
                    mixed.append({"route_id": rid, "wind_speed": v * _KMH_DIVISOR, "wind_unit": "km/h"})
                else:
                    mixed.append({"route_id": rid, "wind_speed": v, "wind_unit": "m/s"})

            rep_ms = svc.calibrate(routes, policy=policy, config_hash="fuzz-ms", wind_reports=reports_ms)
            rep_kmh = svc.calibrate(routes, policy=policy, config_hash="fuzz-kmh", wind_reports=reports_kmh)
            rep_batch = svc.calibrate(routes, policy=policy, config_hash="fuzz-batch", wind_batches=batches)
            rep_mixed = svc.calibrate(routes, policy=policy, config_hash="fuzz-mix", wind_reports=mixed)

            by_id_ms = {c.route_id: c for c in rep_ms.routes}
            for rep_other, label in (
                (rep_kmh, "kmh"),
                (rep_batch, "batches"),
                (rep_mixed, "mixed-unit"),
            ):
                by_id = {c.route_id: c for c in rep_other.routes}
                for rid in by_id_ms:
                    a, b = by_id_ms[rid], by_id[rid]
                    if a.tier_code != b.tier_code or a.gate.reason_code != b.gate.reason_code:
                        unit_mismatches += 1
                        if len(failures) < 20:
                            failures.append(f"unit/batch tier mismatch {label} {rid}: {a.tier_code} vs {b.tier_code}")
                    if abs(a.score_term - b.score_term) > 1e-12 or abs(a.peak_ms - b.peak_ms) > 1e-9:
                        unit_mismatches += 1
                        if len(failures) < 20:
                            failures.append(
                                f"unit/batch score mismatch {label} {rid}: {a.score_term} vs {b.score_term}"
                            )
            order_ms, blocked_ms = svc.recommendation_order(rep_ms, base_scores)
            for rep_other, label in (
                (rep_kmh, "kmh"),
                (rep_batch, "batches"),
                (rep_mixed, "mixed-unit"),
            ):
                order_other, blocked_other = svc.recommendation_order(rep_other, base_scores)
                if order_other != order_ms or blocked_other != blocked_ms:
                    order_mismatches += 1
                    if len(failures) < 20:
                        failures.append(
                            f"recommendation order drift {label}: {order_ms} vs {order_other} (blocked {blocked_ms}/{blocked_other})"
                        )

        record_check(
            "unit_m_s_vs_kmh_tier_score_order",
            trial_count * len(routes),
            unit_mismatches == 0 and order_mismatches == 0,
            f"mismatches={unit_mismatches}, order_drifts={order_mismatches}",
        )
        record_check(
            "batch_arrival_merge_equivalence",
            trial_count,
            batch_mismatches == 0 and order_mismatches == 0,
            f"order_drifts={order_mismatches}",
        )

        # Check 3: accumulator merge associativity on raw series.
        merge_failures = 0
        for _ in range(min(200, cases)):
            series = [rnd.uniform(0.0, 30.0) for _ in range(rnd.randint(2, 120))]
            split = rnd.randint(1, len(series) - 1)
            whole = WindGustAccumulator()
            for x in series:
                whole.update_value(x)
            left = WindGustAccumulator()
            right = WindGustAccumulator()
            for x in series[:split]:
                left.update_value(x)
            for x in series[split:]:
                right.update_value(x)
            merged = WindGustAccumulator.merge_all([left, right])
            s_whole = whole.snapshot()
            s_merged = merged.snapshot()
            if (
                s_whole.count != s_merged.count
                or abs(s_whole.peak_ms - s_merged.peak_ms) > 1e-12
                or abs(s_whole.mean_ms - s_merged.mean_ms) > 1e-9
                or abs(s_whole.variance_unbiased - s_merged.variance_unbiased) > 1e-7
            ):
                merge_failures += 1
        record_check("welford_batch_merge_associative", min(200, cases), merge_failures == 0, f"failures={merge_failures}")

        # Check 4: global affine transform -> unbiased variance scales by a^2, ranks stable.
        affine_failures = 0
        rank_drifts = 0
        route_series: dict[str, list[float]] = {}
        for rid, *_ in route_specs:
            route_series[rid] = [rnd.uniform(2.0, 28.0) for _ in range(64)]
        base_rank = sorted(
            route_series,
            key=lambda rid: (-unbiased_variance(route_series[rid]), rid),
        )
        for _ in range(min(120, cases)):
            a = rnd.choice([0.5, 1.0, 2.0, 3.7])
            b = rnd.choice([0.0, 1.0e3, 1.0e5, -1.0e4])
            transformed = {rid: [a * x + b for x in series] for rid, series in route_series.items()}
            for rid in route_series:
                v0 = unbiased_variance(route_series[rid])
                v1 = unbiased_variance(transformed[rid])
                expected = a * a * v0
                if v0 > 0 and abs(v1 - expected) > 1e-6 * max(1.0, expected):
                    affine_failures += 1
                z0 = affine_standardize(route_series[rid])
                z1 = affine_standardize(transformed[rid])
                if a > 0 and max(abs(x - y) for x, y in zip(z0, z1)) > 1e-7:
                    affine_failures += 1
            new_rank = sorted(
                transformed,
                key=lambda rid: (-unbiased_variance(transformed[rid]), rid),
            )
            if new_rank != base_rank:
                rank_drifts += 1
        record_check(
            "affine_shift_scale_unbiased_variance_and_rank",
            min(120, cases),
            affine_failures == 0 and rank_drifts == 0,
            f"variance_z_failures={affine_failures}, rank_drifts={rank_drifts}",
        )

        # Check 5: cold-start tolerance boundaries and hard ceiling.
        boundary_failures = 0
        pol = compile_wind_policy(DEFAULT_WIND_POLICY)
        d_zero_oh0 = compute_cold_start_decision(route_id="X", climb_count=0, overhang_ratio=0.0, wind_policy=pol)
        if abs(d_zero_oh0.tolerance_ms - 1.6) > 1e-9:  # 4 * 1 * (1-0.6+0)
            boundary_failures += 1
        d_zero_oh1 = compute_cold_start_decision(route_id="X", climb_count=0, overhang_ratio=1.0, wind_policy=pol)
        if abs(d_zero_oh1.tolerance_ms - 4.0) > 1e-9:
            boundary_failures += 1
        d_warm = compute_cold_start_decision(route_id="X", climb_count=12, overhang_ratio=1.0, wind_policy=pol)
        if d_warm.tolerance_ms != 0.0:
            boundary_failures += 1
        tight = compile_wind_policy(
            {
                "wind_calibration": {
                    "block_threshold_ms": 15.0,
                    "hard_ceiling_ms": 20.0,
                    "cold_start": {"max_tolerance_ms": 10.0, "climb_ref": 1, "overhang_boost": 1.0},
                }
            }
        )
        d_cap = compute_cold_start_decision(route_id="X", climb_count=0, overhang_ratio=1.0, wind_policy=tight)
        if abs(d_cap.effective_threshold_ms - 20.0) > 1e-9:
            boundary_failures += 1
        # Exact-edge gating under half-open tiers: 54 km/h == 15 m/s is the
        # lower edge of W3 [15,20) and equals the strict block threshold.
        edge_rep = svc.calibrate(
            [{"route_id": "E1", "sector_name": "s", "overhang_ratio": 0.0, "climb_count": 100}],
            policy=pol,
            config_hash="edge",
            wind_reports=[{"route_id": "E1", "wind_speed": 54, "wind_unit": "km/h"}],
        )
        e1 = edge_rep.routes[0]
        if e1.tier_code != "W3" or e1.gate.decision != "BLOCK":
            boundary_failures += 1
        # 36 km/h == 10 m/s lands on the W2 lower edge and is below the 15 m/s gate.
        edge_rep2 = svc.calibrate(
            [{"route_id": "E2", "sector_name": "s", "overhang_ratio": 0.0, "climb_count": 100}],
            policy=pol,
            config_hash="edge2",
            wind_reports=[{"route_id": "E2", "wind_speed": 36, "wind_unit": "km/h"}],
        )
        e2 = edge_rep2.routes[0]
        if e2.tier_code != "W2" or e2.gate.decision != "ALLOW":
            boundary_failures += 1
        record_check("cold_start_tolerance_boundaries", 7, boundary_failures == 0, f"failures={boundary_failures}")

        all_passed = not failures and all(c["passed"] for c in checks)
        generated_utc = utc_now_iso()
        report_body = {
            "schema": FUZZ_SCHEMA,
            "cases": cases,
            "seed": seed,
            "all_passed": all_passed,
            "checks": tuple(checks),
            "failures": tuple(failures),
            "generated_utc": generated_utc,
        }
        report_hash = sha256_canonical(report_body)
        return GustFuzzReport(
            cases=cases,
            seed=seed,
            all_passed=all_passed,
            checks=tuple(checks),
            failures=tuple(failures[:20]),
            report_hash=report_hash,
            generated_utc=generated_utc,
        )

    def selftest(self) -> GustFuzzReport:
        """Fast deterministic demonstration used by ``gust --selftest``."""
        return self.run_fuzz(cases=320, seed=20261208)


# ---------------------------------------------------------------------------
# Observation stream kernels (the 10k single-pass performance contract)
# ---------------------------------------------------------------------------


def _row_speed_and_unit(row: Mapping[str, Any]) -> tuple[float, str | None]:
    found = _first_present(row, WIND_SPEED_FIELD_ALIASES)
    if found is None:
        raise CanyonGustValidationError("INVALID_WIND_REPORT", "observation missing wind speed")
    key, value = found
    unit_found = _first_present(row, WIND_UNIT_FIELD_ALIASES)
    unit = None if unit_found is None else str(unit_found[1])
    if key in _MS_SUFFIX_FIELDS and unit is None:
        unit = CANONICAL_WIND_UNIT
    return float(value), unit


def _row_generator(n: int, seed: int) -> Iterable[dict[str, Any]]:
    """Deterministic generator of rock-wall wind observations (no materialized list)."""
    rnd = random.Random(seed)
    units = ("m/s", "km/h", "m/s", "km/h", "m/s")
    for i in range(n):
        speed_ms = rnd.uniform(0.0, 32.0)
        unit = units[i % len(units)]
        raw = speed_ms * _KMH_DIVISOR if unit == "km/h" else speed_ms
        yield {
            "observation_id": f"OBS-{i:06d}",
            "route_id": f"ROUTE-{i % 40:03d}",
            "sector_name": ("canyon_west" if i % 2 else "canyon_east"),
            "wind_speed": raw,
            "wind_unit": unit,
            "telemetry_age_min": rnd.uniform(0.0, 60.0),
        }


def generate_observation_rows(n: int, seed: int = 20261208) -> list[dict[str, Any]]:
    return list(_row_generator(n, seed))


def process_rockwall_observations(
    rows: Iterable[Mapping[str, Any]],
    thresholds_ms: Sequence[float] | None = None,
) -> RockwallObservationReport:
    """Optimized single-pass Welford reduction with fixed-size state.

    One loop, no per-record containers retained, tier counts accumulated inline.
    """
    edges = tuple(float(t) for t in (thresholds_ms or DEFAULT_TIER_THRESHOLDS_MS))
    n = 0
    mean = 0.0
    m2 = 0.0
    peak = 0.0
    low = 0.0
    counts = [0] * (len(edges) + 1)

    for row in rows:
        raw_speed, unit = _row_speed_and_unit(row)
        key = canonicalize_unit(unit)
        x = round(raw_speed * WIND_UNIT_FACTORS[key], 6)
        if not math.isfinite(x) or x < 0.0:
            raise CanyonGustValidationError("INVALID_WIND_SPEED", f"Invalid observation wind speed: {raw_speed}")
        if n == 0:
            peak = x
            low = x
        n += 1
        delta = x - mean
        mean += delta / float(n)
        m2 += delta * (x - mean)
        if x > peak:
            peak = x
        if x < low:
            low = x
        # Inline half-open tier index.
        tier_idx = 0
        for edge in edges:
            if x >= edge:
                tier_idx += 1
            else:
                break
        counts[tier_idx] += 1

    var_unbiased = m2 / float(n - 1) if n > 1 else 0.0
    return RockwallObservationReport(
        count=n,
        peak_ms=peak,
        min_ms=low,
        mean_ms=mean,
        variance_unbiased=max(0.0, var_unbiased),
        std_unbiased=math.sqrt(max(0.0, var_unbiased)),
        tier_counts=tuple(counts),
    )


def process_rockwall_observations_naive(
    rows: Iterable[Mapping[str, Any]],
    thresholds_ms: Sequence[float] | None = None,
) -> RockwallObservationReport:
    """Baseline materialized multi-pass implementation (the pre-enhancement path)."""
    edges = tuple(float(t) for t in (thresholds_ms or DEFAULT_TIER_THRESHOLDS_MS))
    normalized: list[dict[str, Any]] = []
    for row in rows:
        raw_speed, unit = _row_speed_and_unit(row)
        speed_ms = normalize_wind_speed(raw_speed, unit)
        tier = classify_wind_tier(speed_ms, edges)
        normalized.append({"speed_ms": speed_ms, "tier_ordinal": tier.ordinal})

    n = len(normalized)
    if n == 0:
        return RockwallObservationReport(
            0, 0.0, 0.0, 0.0, 0.0, 0.0, tuple(0 for _ in range(len(edges) + 1))
        )
    speeds = [item["speed_ms"] for item in normalized]
    mean = sum(speeds) / float(n)
    m2 = sum((x - mean) ** 2 for x in speeds)
    var_unbiased = m2 / float(n - 1) if n > 1 else 0.0
    counts = [0] * (len(edges) + 1)
    for item in normalized:
        counts[int(item["tier_ordinal"])] += 1
    return RockwallObservationReport(
        count=n,
        peak_ms=max(speeds),
        min_ms=min(speeds),
        mean_ms=mean,
        variance_unbiased=max(0.0, var_unbiased),
        std_unbiased=math.sqrt(max(0.0, var_unbiased)),
        tier_counts=tuple(counts),
    )


def _reports_equivalent(a: RockwallObservationReport, b: RockwallObservationReport) -> bool:
    return (
        a.count == b.count
        and a.tier_counts == b.tier_counts
        and abs(a.peak_ms - b.peak_ms) <= 1e-9
        and abs(a.min_ms - b.min_ms) <= 1e-9
        and abs(a.mean_ms - b.mean_ms) <= 1e-9
        and abs(a.variance_unbiased - b.variance_unbiased) <= 1e-7
    )


def _tracemalloc_peak_kib(fn: Any, data: Any) -> float:
    tracemalloc.start()
    try:
        fn(data)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def _bench_hash_body(body: Mapping[str, Any]) -> dict[str, Any]:
    """Project the bench report body onto hashable scalar/container content."""
    return {
        "n": body["n"],
        "seed": body["seed"],
        "speedup_ratio_best": round(float(body["speedup_ratio_best"]), 9),
        "speedup_ratio_median": round(float(body["speedup_ratio_median"]), 9),
        "meets_30pct_target": body["meets_30pct_target"],
        "result_matches_baseline": body["result_matches_baseline"],
        "memory_scaling": list(body["memory_scaling"]),
        "generated_utc": body["generated_utc"],
    }


# ---------------------------------------------------------------------------
# Module-level convenience aliases (stable public entry points)
# ---------------------------------------------------------------------------

CanyonGustService = CanyonGustCalibrationService
WindCalibrationService = CanyonGustCalibrationService
CanyonGustNormService = CanyonGustCalibrationService

__all__ = [
    # constants / errors
    "CANONICAL_WIND_UNIT",
    "DEFAULT_TIER_THRESHOLDS_MS",
    "DEFAULT_WIND_POLICY",
    "EVIDENCE_SCHEMA",
    "BENCH_SCHEMA",
    "FUZZ_SCHEMA",
    "WIND_BLOCK_REASON",
    "WIND_TOLERATED_REASON",
    "WIND_WITHIN_LIMIT_REASON",
    "WIND_NO_DATA_REASON",
    "CanyonGustValidationError",
    # contracts
    "WindTier",
    "WindObservation",
    "WindGustSummary",
    "ColdStartDecision",
    "WindGateDecision",
    "WindRouteCalibration",
    "GustEvidenceBundle",
    "GustCalibrationReport",
    "RockwallObservationReport",
    "GustBenchReport",
    "GustFuzzReport",
    # functions
    "sha256_canonical",
    "canonicalize_unit",
    "convert_wind_speed",
    "normalize_wind_speed",
    "build_tier_table",
    "classify_wind_tier",
    "wind_tier_code",
    "tier_index_for_speed",
    "unbiased_variance",
    "population_variance",
    "affine_standardize",
    "WindGustAccumulator",
    "reduce_wind_batches",
    "coerce_wind_observation",
    "extract_climb_count",
    "compile_wind_policy",
    "compute_cold_start_decision",
    "COLD_START_FORMULA",
    "CanyonGustCalibrationService",
    "CanyonGustService",
    "WindCalibrationService",
    "CanyonGustNormService",
    "process_rockwall_observations",
    "process_rockwall_observations_naive",
    "generate_observation_rows",
    "run_observation_benchmark",
    "run_fuzz_equivalence",
    "utc_now_iso",
]


def run_observation_benchmark(n: int = 10_000, rounds: int = 5, seed: int = 20261208) -> GustBenchReport:
    """Module-level benchmark entry point."""
    return CanyonGustCalibrationService().run_observation_benchmark(n=n, rounds=rounds, seed=seed)


def run_fuzz_equivalence(cases: int = 2000, seed: int = 20261208) -> GustFuzzReport:
    """Module-level fault-replay entry point."""
    return CanyonGustCalibrationService().run_fuzz(cases=cases, seed=seed)

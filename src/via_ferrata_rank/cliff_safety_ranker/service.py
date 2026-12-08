"""Batch-invariant fine ranker with shifted LogSumExp/Softmax and config_hash cache."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Any, Mapping, Sequence

from ..anchor_welford_norm.contracts import NormalizedAnchorFeatures
from ..climber_ctx_prep.contracts import CliffRouteCandidate
from .contracts import CompiledScorerSpec, RankedCliffRoute, SafetyRankResult

DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    "anchor_pullout_kn": 1.15,
    "vertical_exposure_m": 0.45,
    "cable_tension_kn": 0.65,
    "overhang_ratio": -0.55,
    "step_spacing_cm": -0.30,
}


def shifted_logsumexp(logits: Sequence[float], temperature: float = 1.0) -> float:
    """Numerically stable LogSumExp subtracting max(scaled_logits)."""
    if not logits:
        raise ValueError("logits must not be empty")
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    scaled = [float(x) / float(temperature) for x in logits]
    max_val = max(scaled)
    if not math.isfinite(max_val):
        raise ValueError("logits contain non-finite value")
    sum_exp = sum(math.exp(v - max_val) for v in scaled)
    return max_val + math.log(sum_exp)


def shifted_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    """Numerically stable Softmax supporting extreme +/-500 logits without overflow."""
    if not logits:
        return []
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be positive and finite, got {temperature}")
    scaled = [float(x) / float(temperature) for x in logits]
    max_val = max(scaled)
    if not math.isfinite(max_val):
        raise ValueError("logits contain non-finite value")
    exps = [math.exp(v - max_val) for v in scaled]
    denom = sum(exps)
    return [val / denom for val in exps]


def decimal_logsumexp_oracle(logits: Sequence[float], temperature: float = 1.0) -> Decimal:
    """60-digit Decimal oracle for LogSumExp verification."""
    getcontext().prec = 60
    temp = Decimal(str(temperature))
    scaled = [Decimal(str(x)) / temp for x in logits]
    max_val = max(scaled)
    sum_exp = sum((v - max_val).exp() for v in scaled)
    return max_val + sum_exp.ln()


def decimal_softmax_oracle(logits: Sequence[float], temperature: float = 1.0) -> list[Decimal]:
    """60-digit Decimal oracle for Softmax verification."""
    getcontext().prec = 60
    temp = Decimal(str(temperature))
    scaled = [Decimal(str(x)) / temp for x in logits]
    max_val = max(scaled)
    exps = [(v - max_val).exp() for v in scaled]
    denom = sum(exps)
    return [e / denom for e in exps]


class CliffSafetyRankerService:
    """Computes batch-invariant safety scores and calibrated probabilities."""

    def __init__(self) -> None:
        self._compiled_cache: dict[str, CompiledScorerSpec] = {}
        self._last_invalidated_hash: str | None = None
        self._invalidation_count: int = 0

    @property
    def cache_size(self) -> int:
        return len(self._compiled_cache)

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def last_invalidated_hash(self) -> str | None:
        return self._last_invalidated_hash

    def invalidate_cache(self, new_config_hash: str | None = None) -> None:
        """Clear compiled scorer spec cache when upstream policy changes."""
        self._compiled_cache.clear()
        self._last_invalidated_hash = new_config_hash
        self._invalidation_count += 1

    def _compile_spec(
        self,
        config_hash: str,
        policy: Mapping[str, Any],
        feature_weights: Mapping[str, float] | None = None,
    ) -> tuple[CompiledScorerSpec, bool]:
        if config_hash in self._compiled_cache:
            return self._compiled_cache[config_hash], True

        weights = dict(DEFAULT_FEATURE_WEIGHTS)
        if feature_weights:
            for key, val in feature_weights.items():
                weights[key] = float(val)

        spec = CompiledScorerSpec(
            config_hash=config_hash,
            policy_version=int(policy.get("policy_version", 1)),
            temperature=max(0.05, float(policy.get("temperature", 1.0))),
            min_anchor_pullout_kn=float(policy.get("min_anchor_pullout_kn", 15.0)),
            overgrade_penalty=float(policy.get("overgrade_penalty", 4.0)),
            feature_weights=weights,
        )
        self._compiled_cache[config_hash] = spec
        return spec, False

    def score_single_route(
        self,
        candidate: CliffRouteCandidate,
        norm_features: NormalizedAnchorFeatures,
        spec: CompiledScorerSpec,
    ) -> tuple[float, bool, tuple[str, ...]]:
        """Score a single candidate using only its own features and locked policy spec."""
        feature_term = 0.0
        for fname, weight in spec.feature_weights.items():
            feature_term += weight * float(norm_features.standardized.get(fname, 0.0))

        flags: list[str] = []
        blocked = False
        grade_penalty = 0.0
        if candidate.grade_delta > 0:
            grade_penalty = spec.overgrade_penalty * float(candidate.grade_delta)
            flags.append(f"OVERGRADE_BY_{candidate.grade_delta}")

        if candidate.anchor_pullout_kn < spec.min_anchor_pullout_kn:
            blocked = True
            flags.append("ANCHOR_PULLOUT_DEFICIT")

        raw_score = float(candidate.base_logit) + feature_term - grade_penalty
        return raw_score, blocked, tuple(flags)

    def rank_candidates(
        self,
        candidates: Sequence[CliffRouteCandidate],
        normalized_map: Mapping[str, NormalizedAnchorFeatures],
        policy: Mapping[str, Any],
        config_hash: str,
        feature_weights: Mapping[str, float] | None = None,
        active_mask: Sequence[bool] | None = None,
        wind_score_terms: Mapping[str, float] | None = None,
        wind_block_reasons: Mapping[str, str] | None = None,
        wind_notice_flags: Mapping[str, Sequence[str]] | None = None,
    ) -> SafetyRankResult:
        """Rank active candidates batch-invariantly, ignoring padded/masked rows.

        Canyon-gust calibration overlays are per-route and batch-independent:
        ``wind_score_terms`` is added to the raw safety score,
        ``wind_block_reasons`` moves a route into the blocked bucket with the
        given flag, and ``wind_notice_flags`` (e.g. cold-start tolerance) are
        attached to ranked routes.
        """
        spec, cache_hit = self._compile_spec(config_hash, policy, feature_weights)
        if active_mask is not None and len(active_mask) != len(candidates):
            raise ValueError("active_mask length must match candidates length")

        scored_entries: list[tuple[CliffRouteCandidate, float, bool, tuple[str, ...]]] = []
        for idx, cand in enumerate(candidates):
            if active_mask is not None and not active_mask[idx]:
                continue
            norm = normalized_map[cand.route_id]
            raw_score, blocked, flags = self.score_single_route(cand, norm, spec)

            # Canyon gust safety calibration: canonical m/s severity term,
            # identical regardless of the reporting unit or arrival batch.
            wind_term = 0.0
            if wind_score_terms is not None:
                wind_term = float(wind_score_terms.get(cand.route_id, 0.0) or 0.0)
                raw_score = raw_score + wind_term

            route_flags: list[str] = list(flags)
            if wind_notice_flags is not None:
                for notice in wind_notice_flags.get(cand.route_id, ()):  # type: ignore[arg-type]
                    if notice not in route_flags:
                        route_flags.append(str(notice))

            wind_reason = (
                str(wind_block_reasons[cand.route_id])
                if wind_block_reasons is not None and cand.route_id in wind_block_reasons
                else None
            )
            if wind_reason is not None:
                blocked = True
                if wind_reason not in route_flags:
                    route_flags.append(wind_reason)

            scored_entries.append((cand, raw_score, blocked, tuple(route_flags)))

        eligible = [entry for entry in scored_entries if not entry[2]]
        blocked_entries = [entry for entry in scored_entries if entry[2]]

        if eligible:
            logits = [entry[1] for entry in eligible]
            lse = shifted_logsumexp(logits, temperature=spec.temperature)
            probs = shifted_softmax(logits, temperature=spec.temperature)
        else:
            lse = 0.0
            probs = []

        ranked_routes: list[RankedCliffRoute] = []
        for (cand, raw_score, blocked, flags), prob in zip(eligible, probs):
            ranked_routes.append(
                RankedCliffRoute(
                    route_id=cand.route_id,
                    sector_name=cand.sector_name,
                    rock_type=cand.rock_type,
                    grade=cand.grade,
                    grade_ordinal=cand.grade_ordinal,
                    grade_delta=cand.grade_delta,
                    anchor_pullout_kn=cand.anchor_pullout_kn,
                    telemetry_age_min=cand.telemetry_age_min,
                    nearest_storm_km=cand.nearest_storm_km,
                    window_start_utc=cand.window_start_utc,
                    window_end_utc=cand.window_end_utc,
                    raw_safety_score=raw_score,
                    calibrated_prob=prob,
                    safety_blocked=blocked,
                    safety_flags=flags,
                )
            )
        ranked_routes.sort(key=lambda r: (-r.raw_safety_score, r.route_id))

        blocked_routes = [
            RankedCliffRoute(
                route_id=cand.route_id,
                sector_name=cand.sector_name,
                rock_type=cand.rock_type,
                grade=cand.grade,
                grade_ordinal=cand.grade_ordinal,
                grade_delta=cand.grade_delta,
                anchor_pullout_kn=cand.anchor_pullout_kn,
                telemetry_age_min=cand.telemetry_age_min,
                nearest_storm_km=cand.nearest_storm_km,
                window_start_utc=cand.window_start_utc,
                window_end_utc=cand.window_end_utc,
                raw_safety_score=raw_score,
                calibrated_prob=0.0,
                safety_blocked=True,
                safety_flags=flags,
            )
            for cand, raw_score, _, flags in sorted(blocked_entries, key=lambda x: x[0].route_id)
        ]

        return SafetyRankResult(
            config_hash=config_hash,
            cache_hit=cache_hit,
            logsumexp=lse,
            ranked_routes=tuple(ranked_routes),
            blocked_routes=tuple(blocked_routes),
        )

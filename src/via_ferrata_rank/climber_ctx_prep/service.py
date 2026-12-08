"""Service logic for validating climber profiles and via ferrata route intake."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    GRADE_ORDINAL,
    LANYARD_WEIGHT_BANDS,
    ROCK_TYPE_ALIASES,
    ClimberContextResult,
    ClimberProfile,
    ClimberValidationError,
    CliffRouteCandidate,
)


def parse_utc_timestamp(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp and normalize to UTC timezone."""
    if not isinstance(raw, str) or not raw.strip():
        raise ClimberValidationError("INVALID_PARAMETERS", "UTC timestamp must be a non-empty string")
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ClimberValidationError("INVALID_PARAMETERS", f"Invalid ISO-8601 timestamp: {raw}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _as_finite_float(raw: Any, field_name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ClimberValidationError("INVALID_PARAMETERS", f"Field '{field_name}' must be numeric") from exc
    if not math.isfinite(value):
        raise ClimberValidationError("INVALID_PARAMETERS", f"Field '{field_name}' must be finite")
    return value


class ClimberCtxPrepService:
    """Validates climber capability, lanyard weight ratings, and cliff route candidates."""

    def parse_climber(self, raw_profile: dict[str, Any]) -> ClimberProfile:
        if not isinstance(raw_profile, dict):
            raise ClimberValidationError("INVALID_CLIMBER_PROFILE", "Climber profile must be an object")

        climber_id = str(raw_profile.get("climber_id") or "").strip()
        if not climber_id:
            raise ClimberValidationError("INVALID_CLIMBER_PROFILE", "climber_id is required")

        raw_grade = str(raw_profile.get("max_grade") or "").strip().upper()
        if raw_grade not in GRADE_ORDINAL:
            raise ClimberValidationError(
                "INVALID_CLIMBER_PROFILE",
                f"Unsupported max_grade '{raw_grade}', expected K1..K6",
            )

        weight_kg = _as_finite_float(raw_profile.get("weight_kg"), "weight_kg")
        if weight_kg <= 25.0 or weight_kg > 160.0:
            raise ClimberValidationError(
                "INVALID_CLIMBER_PROFILE",
                f"weight_kg={weight_kg} outside physical climbing range (25, 160]",
            )

        lanyard_class = str(raw_profile.get("lanyard_class") or "").strip()
        if lanyard_class not in LANYARD_WEIGHT_BANDS:
            raise ClimberValidationError(
                "INVALID_CLIMBER_PROFILE",
                f"Unknown lanyard_class '{lanyard_class}'",
            )

        low_kg, high_kg = LANYARD_WEIGHT_BANDS[lanyard_class]
        warnings: list[str] = []
        within_band = low_kg <= weight_kg <= high_kg
        if not within_band:
            if weight_kg > high_kg:
                raise ClimberValidationError(
                    "INVALID_CLIMBER_PROFILE",
                    f"LANYARD_WEIGHT_MISMATCH: climber weight {weight_kg}kg exceeds {lanyard_class} limit {high_kg}kg",
                )
            warnings.append(
                f"LANYARD_UNDERWEIGHT_NOTICE: {weight_kg}kg below nominal threshold {low_kg}kg for {lanyard_class}"
            )

        query_dt = parse_utc_timestamp(str(raw_profile.get("query_utc") or ""))
        try:
            top_k = int(raw_profile.get("top_k", 5))
        except (TypeError, ValueError) as exc:
            raise ClimberValidationError("INVALID_CLIMBER_PROFILE", "top_k must be an integer") from exc
        if top_k < 1 or top_k > 50:
            raise ClimberValidationError("INVALID_CLIMBER_PROFILE", "top_k must be within [1, 50]")

        return ClimberProfile(
            climber_id=climber_id,
            max_grade=raw_grade,
            grade_ordinal=GRADE_ORDINAL[raw_grade],
            weight_kg=weight_kg,
            lanyard_class=lanyard_class,
            query_utc=query_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            top_k=top_k,
            lanyard_within_band=within_band,
            warnings=tuple(warnings),
        )

    def normalize_candidates(
        self,
        climber: ClimberProfile,
        raw_candidates: list[dict[str, Any]],
    ) -> ClimberContextResult:
        if not isinstance(raw_candidates, list) or not raw_candidates:
            raise ClimberValidationError("INVALID_PARAMETERS", "candidates must be a non-empty list")

        accepted: dict[str, CliffRouteCandidate] = {}
        rejected: list[dict[str, str]] = []
        dedup_count = 0

        for idx, item in enumerate(raw_candidates):
            if not isinstance(item, dict):
                rejected.append({"route_id": f"INDEX-{idx}", "reason": "CANDIDATE_NOT_OBJECT"})
                continue

            route_id = str(item.get("route_id") or "").strip()
            if not route_id:
                rejected.append({"route_id": f"INDEX-{idx}", "reason": "MISSING_ROUTE_ID"})
                continue

            raw_rock = str(item.get("rock_type") or "").strip().lower()
            rock_type = ROCK_TYPE_ALIASES.get(raw_rock)
            if rock_type is None:
                rejected.append({"route_id": route_id, "reason": f"UNKNOWN_ROCK_TYPE:{raw_rock}"})
                continue

            grade = str(item.get("grade") or "").strip().upper()
            if grade not in GRADE_ORDINAL:
                rejected.append({"route_id": route_id, "reason": f"INVALID_GRADE:{grade}"})
                continue

            try:
                pullout = _as_finite_float(item.get("anchor_pullout_kn"), "anchor_pullout_kn")
                exposure = _as_finite_float(item.get("vertical_exposure_m"), "vertical_exposure_m")
                tension = _as_finite_float(item.get("cable_tension_kn", 10.5), "cable_tension_kn")
                overhang = _as_finite_float(item.get("overhang_ratio", 0.15), "overhang_ratio")
                spacing = _as_finite_float(item.get("step_spacing_cm", 32.0), "step_spacing_cm")
                base_logit = _as_finite_float(item.get("base_logit", 0.0), "base_logit")
                age_min = _as_finite_float(item.get("telemetry_age_min", 0.0), "telemetry_age_min")
                storm_km = _as_finite_float(item.get("nearest_storm_km", 25.0), "nearest_storm_km")
            except ClimberValidationError as exc:
                rejected.append({"route_id": route_id, "reason": exc.message})
                continue

            if pullout <= 0.0 or exposure < 0.0 or tension <= 0.0 or not (0.0 <= overhang <= 1.0) or spacing <= 0.0:
                rejected.append({"route_id": route_id, "reason": "PHYSICAL_BOUND_VIOLATION"})
                continue
            if age_min < 0.0 or storm_km < 0.0:
                rejected.append({"route_id": route_id, "reason": "NEGATIVE_TELEMETRY_OR_DISTANCE"})
                continue

            win = item.get("route_window_utc")
            if not isinstance(win, (list, tuple)) or len(win) != 2:
                rejected.append({"route_id": route_id, "reason": "INVALID_ROUTE_WINDOW"})
                continue
            try:
                w_start = parse_utc_timestamp(str(win[0]))
                w_end = parse_utc_timestamp(str(win[1]))
            except ClimberValidationError:
                rejected.append({"route_id": route_id, "reason": "MALFORMED_WINDOW_TIMESTAMP"})
                continue
            if w_end <= w_start:
                rejected.append({"route_id": route_id, "reason": "EMPTY_OR_INVERTED_WINDOW"})
                continue

            grade_ord = GRADE_ORDINAL[grade]
            candidate = CliffRouteCandidate(
                route_id=route_id,
                sector_name=str(item.get("sector_name") or "default_sector").strip(),
                rock_type=rock_type,
                grade=grade,
                grade_ordinal=grade_ord,
                grade_delta=grade_ord - climber.grade_ordinal,
                anchor_pullout_kn=pullout,
                vertical_exposure_m=exposure,
                cable_tension_kn=tension,
                overhang_ratio=overhang,
                step_spacing_cm=spacing,
                base_logit=base_logit,
                telemetry_age_min=age_min,
                nearest_storm_km=storm_km,
                window_start_utc=w_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                window_end_utc=w_end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            )

            if route_id in accepted:
                dedup_count += 1
                prev = accepted[route_id]
                # Deterministic tie-break: keep fresher telemetry (smaller telemetry_age_min), then higher pullout
                if (candidate.telemetry_age_min, -candidate.anchor_pullout_kn) < (
                    prev.telemetry_age_min,
                    -prev.anchor_pullout_kn,
                ):
                    accepted[route_id] = candidate
            else:
                accepted[route_id] = candidate

        ordered = tuple(accepted[rid] for rid in sorted(accepted))
        if not ordered:
            raise ClimberValidationError("INVALID_PARAMETERS", "No valid route candidates remain after validation")

        return ClimberContextResult(
            climber=climber,
            candidates=ordered,
            rejected_candidates=tuple(rejected),
            deduplicated_count=dedup_count,
        )

    def prepare(self, raw_profile: dict[str, Any], raw_candidates: list[dict[str, Any]]) -> ClimberContextResult:
        climber = self.parse_climber(raw_profile)
        return self.normalize_candidates(climber, raw_candidates)

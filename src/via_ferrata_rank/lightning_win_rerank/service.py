"""Half-open [start, end) thunderstorm exclusion and freshness decay reranking."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from ..rocktype_div_mix.contracts import DiversifiedRouteSlot
from .contracts import (
    CompiledLightningSpec,
    FinalRouteDispatch,
    LightningExclusionRecord,
    LightningRerankResult,
    LightningWindow,
)


def parse_utc_epoch(raw_utc: str) -> float:
    """Convert ISO-8601 UTC timestamp string into UTC epoch seconds."""
    text = raw_utc.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def point_in_half_open_window(point_epoch: float, start_epoch: float, end_epoch: float) -> bool:
    """Check whether point_epoch falls inside half-open [start_epoch, end_epoch)."""
    if end_epoch <= start_epoch:
        return False
    return start_epoch <= point_epoch < end_epoch


def intervals_overlap_half_open(
    a_start: float,
    a_end: float,
    b_start: float,
    b_end: float,
) -> bool:
    """Check whether two half-open intervals [a_start, a_end) and [b_start, b_end) overlap."""
    if a_end <= a_start or b_end <= b_start:
        return False
    return max(a_start, b_start) < min(a_end, b_end)


class LightningWinRerankService:
    """Filters half-open lightning closure windows and reranks by telemetry freshness."""

    def __init__(self) -> None:
        self._compiled_cache: dict[str, CompiledLightningSpec] = {}
        self._invalidation_count: int = 0
        self._last_invalidated_hash: str | None = None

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
        """Clear compiled lightning window cache on upstream policy publish/rollback."""
        self._compiled_cache.clear()
        self._last_invalidated_hash = new_config_hash
        self._invalidation_count += 1

    def _compile_spec(self, config_hash: str, policy: Mapping[str, Any]) -> tuple[CompiledLightningSpec, bool]:
        if config_hash in self._compiled_cache:
            return self._compiled_cache[config_hash], True

        half_life = max(1.0, float(policy.get("freshness_half_life_min", 45.0)))
        safe_radius = max(0.0, float(policy.get("storm_safe_radius_km", 12.0)))

        by_sector: dict[str, list[LightningWindow]] = {}
        global_list: list[LightningWindow] = []
        for raw in policy.get("lightning_windows") or []:
            start_str = str(raw["start_utc"])
            end_str = str(raw["end_utc"])
            start_ep = parse_utc_epoch(start_str)
            end_ep = parse_utc_epoch(end_str)
            if end_ep <= start_ep:
                continue
            win = LightningWindow(
                window_id=str(raw.get("window_id", "STORM-WIN")),
                sector=str(raw.get("sector", "*")).strip(),
                start_utc=start_str,
                end_utc=end_str,
                start_epoch=start_ep,
                end_epoch=end_ep,
                alert_level=str(raw.get("alert_level", "RED")),
            )
            if win.sector in {"*", "all", ""}:
                global_list.append(win)
            else:
                by_sector.setdefault(win.sector, []).append(win)

        compiled = CompiledLightningSpec(
            config_hash=config_hash,
            freshness_half_life_min=half_life,
            storm_safe_radius_km=safe_radius,
            windows_by_sector={k: tuple(v) for k, v in by_sector.items()},
            global_windows=tuple(global_list),
        )
        self._compiled_cache[config_hash] = compiled
        return compiled, False

    def check_route_closure(
        self,
        slot: DiversifiedRouteSlot,
        query_epoch: float,
        spec: CompiledLightningSpec,
    ) -> LightningExclusionRecord | None:
        """Evaluate proximity and half-open [start, end) thunderstorm closure."""
        if slot.nearest_storm_km < spec.storm_safe_radius_km:
            return LightningExclusionRecord(
                route_id=slot.route_id,
                sector_name=slot.sector_name,
                reason_code="STORM_PROXIMITY_ALERT",
                window_id=None,
                nearest_storm_km=slot.nearest_storm_km,
                route_window_utc=(slot.window_start_utc, slot.window_end_utc),
            )

        route_start = parse_utc_epoch(slot.window_start_utc)
        route_end = parse_utc_epoch(slot.window_end_utc)
        applicable = spec.windows_by_sector.get(slot.sector_name, ()) + spec.global_windows

        for win in applicable:
            if point_in_half_open_window(query_epoch, win.start_epoch, win.end_epoch) or intervals_overlap_half_open(
                route_start, route_end, win.start_epoch, win.end_epoch
            ):
                return LightningExclusionRecord(
                    route_id=slot.route_id,
                    sector_name=slot.sector_name,
                    reason_code="LIGHTNING_WINDOW_CLOSED",
                    window_id=win.window_id,
                    nearest_storm_km=slot.nearest_storm_km,
                    route_window_utc=(slot.window_start_utc, slot.window_end_utc),
                )
        return None

    def rerank(
        self,
        slotted_routes: Sequence[DiversifiedRouteSlot],
        query_utc: str,
        policy: Mapping[str, Any],
        config_hash: str,
    ) -> LightningRerankResult:
        spec, cache_hit = self._compile_spec(config_hash, policy)
        query_epoch = parse_utc_epoch(query_utc)

        survivors: list[tuple[DiversifiedRouteSlot, float, float]] = []
        excluded: list[LightningExclusionRecord] = []

        for slot in slotted_routes:
            closure = self.check_route_closure(slot, query_epoch, spec)
            if closure is not None:
                excluded.append(closure)
                continue
            freshness = 0.5 ** (max(0.0, slot.telemetry_age_min) / spec.freshness_half_life_min)
            # Combine calibrated score, freshness decay, and slight slot diversity tie-break
            rerank_score = slot.raw_safety_score + 0.85 * freshness - 0.15 * slot.diversity_penalty_applied
            survivors.append((slot, freshness, rerank_score))

        # Preserve relative diversity order with gentle freshness adjustment
        survivors.sort(key=lambda item: (-item[2], item[0].slot_index, item[0].route_id))

        dispatched = tuple(
            FinalRouteDispatch(
                final_rank=idx + 1,
                route_id=slot.route_id,
                sector_name=slot.sector_name,
                rock_type=slot.rock_type,
                grade=slot.grade,
                raw_safety_score=slot.raw_safety_score,
                freshness_factor=freshness,
                final_rerank_score=rerank_score,
                calibrated_prob=slot.calibrated_prob,
                route_window_utc=(slot.window_start_utc, slot.window_end_utc),
            )
            for idx, (slot, freshness, rerank_score) in enumerate(survivors)
        )

        return LightningRerankResult(
            config_hash=config_hash,
            cache_hit=cache_hit,
            query_utc=query_utc,
            dispatched_routes=dispatched,
            excluded_routes=tuple(excluded),
        )

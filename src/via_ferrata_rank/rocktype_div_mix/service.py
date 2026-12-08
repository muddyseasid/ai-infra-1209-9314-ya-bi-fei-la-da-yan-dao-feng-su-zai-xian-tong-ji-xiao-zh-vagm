"""Sliding-window rock-type & grade diversity scatter with Hamilton quota conservation."""

from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR, getcontext
from typing import Any, Mapping, Sequence

from ..cliff_safety_ranker.contracts import RankedCliffRoute
from .contracts import DiversifiedRouteSlot, DiversityMixResult, RocktypeQuotaRule


def allocate_rocktype_quotas(
    total_slots: int,
    quota_rules: Mapping[str, RocktypeQuotaRule],
) -> dict[str, int]:
    """Allocate integer route quotas using Decimal Hamilton largest-remainder method."""
    if total_slots < 0:
        raise ValueError(f"total_slots must be non-negative, got {total_slots}")
    if not quota_rules:
        raise ValueError("quota_rules must not be empty")
    if total_slots == 0:
        return {rock: 0 for rock in sorted(quota_rules)}

    getcontext().prec = 28
    sorted_rocks = sorted(quota_rules)
    weights = {r: Decimal(str(quota_rules[r].weight)) for r in sorted_rocks}
    weight_sum = sum(weights.values())
    if weight_sum <= Decimal(0):
        raise ValueError("Sum of rocktype quota weights must be positive")

    min_sum = sum(quota_rules[r].min_quota for r in sorted_rocks)
    max_sum = sum(quota_rules[r].max_quota for r in sorted_rocks)

    # Scale min_quota down proportionally when total_slots is smaller than min_sum
    effective_mins = {
        r: quota_rules[r].min_quota if total_slots >= min_sum else 0
        for r in sorted_rocks
    }
    effective_maxs = {
        r: max(effective_mins[r], quota_rules[r].max_quota)
        for r in sorted_rocks
    }
    if total_slots > max_sum:
        # Relax upper bounds proportionally when requested slate exceeds static caps
        effective_maxs = {r: total_slots for r in sorted_rocks}

    alloc: dict[str, int] = {}
    remainders: list[tuple[Decimal, str]] = []
    total_dec = Decimal(total_slots)

    for rock in sorted_rocks:
        exact = total_dec * (weights[rock] / weight_sum)
        floored = int(exact.to_integral_value(rounding=ROUND_FLOOR))
        bounded = max(effective_mins[rock], min(effective_maxs[rock], floored))
        alloc[rock] = bounded
        rem = exact - Decimal(bounded)
        remainders.append((rem, rock))

    deficit = total_slots - sum(alloc.values())
    if deficit > 0:
        # Distribute remaining integer slots by largest positive remainder
        ordered = sorted(remainders, key=lambda item: (-item[0], item[1]))
        while deficit > 0:
            progressed = False
            for _, rock in ordered:
                if alloc[rock] < effective_maxs[rock]:
                    alloc[rock] += 1
                    deficit -= 1
                    progressed = True
                    if deficit == 0:
                        break
            if not progressed:
                raise ValueError("Unable to conserve total_slots within max_quota bounds")
    elif deficit < 0:
        # Trim excess slots from smallest remainders respecting min_quota
        ordered = sorted(remainders, key=lambda item: (item[0], item[1]))
        while deficit < 0:
            progressed = False
            for _, rock in ordered:
                if alloc[rock] > effective_mins[rock]:
                    alloc[rock] -= 1
                    deficit += 1
                    progressed = True
                    if deficit == 0:
                        break
            if not progressed:
                raise ValueError("Unable to conserve total_slots within min_quota bounds")

    if sum(alloc.values()) != total_slots:
        raise AssertionError(f"Quota conservation violated: {sum(alloc.values())} != {total_slots}")
    return alloc


def _parse_rules(policy: Mapping[str, Any]) -> dict[str, RocktypeQuotaRule]:
    raw_quotas = policy.get("rocktype_quotas") or {}
    rules: dict[str, RocktypeQuotaRule] = {}
    for rock, spec in raw_quotas.items():
        rules[str(rock)] = RocktypeQuotaRule(
            rock_type=str(rock),
            weight=str(spec.get("weight", "0.33")),
            min_quota=int(spec.get("min_quota", 0)),
            max_quota=int(spec.get("max_quota", 20)),
        )
    if not rules:
        rules = {
            "limestone": RocktypeQuotaRule("limestone", "0.40", 1, 10),
            "granite": RocktypeQuotaRule("granite", "0.35", 1, 10),
            "sandstone": RocktypeQuotaRule("sandstone", "0.25", 1, 10),
        }
    return rules


def _max_consecutive_rock(slots: Sequence[DiversifiedRouteSlot]) -> int:
    if not slots:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(slots)):
        if slots[i].rock_type == slots[i - 1].rock_type:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


class RocktypeDivMixService:
    """Applies Hamilton quota conservation and sliding-window diversity scatter."""

    def scatter_routes(
        self,
        ranked_routes: Sequence[RankedCliffRoute],
        policy: Mapping[str, Any],
        target_slots: int | None = None,
    ) -> DiversityMixResult:
        if not ranked_routes:
            return DiversityMixResult(
                target_slots=0,
                allocated_quotas={},
                realized_counts={},
                max_consecutive_observed=0,
                slotted_routes=(),
            )

        rules = _parse_rules(policy)
        effective_slots = len(ranked_routes) if target_slots is None else min(target_slots, len(ranked_routes))
        allocated = allocate_rocktype_quotas(effective_slots, rules)
        window_size = max(2, int(policy.get("sliding_window_size", 3)))
        max_consec = max(1, int(policy.get("max_consecutive_rocktype", 1)))

        pool = list(ranked_routes)
        remaining_quota = dict(allocated)
        selected: list[DiversifiedRouteSlot] = []

        for slot_idx in range(effective_slots):
            recent = selected[-(window_size - 1):] if window_size > 1 else []
            recent_rocks = [s.rock_type for s in recent]
            recent_grades = [s.grade for s in recent]

            # Count consecutive trailing identical rock_type
            trailing_rock = selected[-1].rock_type if selected else None
            trailing_streak = 0
            for prev in reversed(selected):
                if prev.rock_type == trailing_rock:
                    trailing_streak += 1
                else:
                    break

            best_idx = -1
            best_effective_score = float("-inf")
            best_penalty = 0.0

            for idx, cand in enumerate(pool):
                # Prefer candidates whose rocktype still has remaining quota
                quota_left = remaining_quota.get(cand.rock_type, 0)
                quota_bonus = 1.5 if quota_left > 0 else -1.5

                # Hard streak discouragement when another rocktype is available
                streak_penalty = 0.0
                if trailing_rock == cand.rock_type and trailing_streak >= max_consec:
                    streak_penalty += 3.0

                rock_freq = sum(1 for r in recent_rocks if r == cand.rock_type)
                grade_freq = sum(1 for g in recent_grades if g == cand.grade)
                window_penalty = 0.65 * float(rock_freq) + 0.30 * float(grade_freq)

                total_penalty = streak_penalty + window_penalty
                effective = cand.raw_safety_score + quota_bonus - total_penalty
                if (effective, -idx) > (best_effective_score, -best_idx if best_idx >= 0 else 1):
                    best_effective_score = effective
                    best_idx = idx
                    best_penalty = total_penalty

            chosen = pool.pop(best_idx)
            if remaining_quota.get(chosen.rock_type, 0) > 0:
                remaining_quota[chosen.rock_type] -= 1

            selected.append(
                DiversifiedRouteSlot(
                    slot_index=slot_idx + 1,
                    route_id=chosen.route_id,
                    sector_name=chosen.sector_name,
                    rock_type=chosen.rock_type,
                    grade=chosen.grade,
                    grade_ordinal=chosen.grade_ordinal,
                    raw_safety_score=chosen.raw_safety_score,
                    calibrated_prob=chosen.calibrated_prob,
                    diversity_penalty_applied=best_penalty,
                    telemetry_age_min=chosen.telemetry_age_min,
                    nearest_storm_km=chosen.nearest_storm_km,
                    window_start_utc=chosen.window_start_utc,
                    window_end_utc=chosen.window_end_utc,
                )
            )

        realized: dict[str, int] = {}
        for slot in selected:
            realized[slot.rock_type] = realized.get(slot.rock_type, 0) + 1

        return DiversityMixResult(
            target_slots=effective_slots,
            allocated_quotas=allocated,
            realized_counts=realized,
            max_consecutive_observed=_max_consecutive_rock(selected),
            slotted_routes=tuple(selected),
        )

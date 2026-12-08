"""Offline evaluation engine safely isolating empty-relevant and all-negative slices."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .contracts import (
    EvalBatchReport,
    EvalRankedItem,
    EvalSliceInput,
    EvalSliceResult,
)


def _dcg(relevances: Sequence[float], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel <= 0.0:
            continue
        gain = (2.0 ** float(rel)) - 1.0
        discount = math.log2(idx + 1.0)
        total += gain / discount
    return total


def _compute_ild(items: Sequence[EvalRankedItem], k: int) -> float:
    """Compute Intra-List Diversity across rock_type and grade pairs in top-k."""
    top = items[:k]
    n = len(top)
    if n < 2:
        return 0.0
    pair_sum = 0.0
    pair_count = 0
    for i in range(n):
        for j in range(i + 1, n):
            rock_diff = 1.0 if top[i].rock_type != top[j].rock_type else 0.0
            grade_diff = 1.0 if top[i].grade != top[j].grade else 0.0
            pair_sum += 0.65 * rock_diff + 0.35 * grade_diff
            pair_count += 1
    return pair_sum / float(pair_count) if pair_count > 0 else 0.0


def _compute_pr_auc(items: Sequence[EvalRankedItem]) -> float | None:
    """Compute exact step-wise Average Precision / PR-AUC across ranked predictions."""
    ordered = sorted(items, key=lambda x: (-x.pred_score, x.route_id))
    total_pos = sum(1 for item in ordered if item.relevance > 0.0)
    if total_pos == 0:
        return None
    hits = 0
    precisions: list[float] = []
    for idx, item in enumerate(ordered, start=1):
        if item.relevance > 0.0:
            hits += 1
            precisions.append(hits / float(idx))
    return sum(precisions) / float(total_pos)


class FerrataNdcgEvalService:
    """Evaluates ranked via ferrata slates without zero-division on empty slices."""

    def parse_slices(self, raw_slices: Sequence[Mapping[str, Any]]) -> list[EvalSliceInput]:
        parsed: list[EvalSliceInput] = []
        for idx, raw in enumerate(raw_slices):
            slice_id = str(raw.get("slice_id") or f"SLICE-{idx + 1}")
            items = tuple(
                EvalRankedItem(
                    route_id=str(item.get("route_id") or f"ITEM-{j}"),
                    rock_type=str(item.get("rock_type") or "limestone").lower(),
                    grade=str(item.get("grade") or "K3").upper(),
                    relevance=float(item.get("relevance", 0.0)),
                    pred_score=float(item.get("pred_score", 0.0)),
                )
                for j, item in enumerate(raw.get("ranked_items") or [])
            )
            total_rel = int(raw.get("total_relevant_in_pool", sum(1 for it in items if it.relevance > 0.0)))
            all_neg = bool(raw.get("all_negative", False))
            parsed.append(
                EvalSliceInput(
                    slice_id=slice_id,
                    ranked_items=items,
                    total_relevant_in_pool=max(0, total_rel),
                    all_negative=all_neg,
                )
            )
        return parsed

    def evaluate_slice(self, slice_input: EvalSliceInput, k: int = 5) -> EvalSliceResult:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        items = slice_input.ranked_items
        if not items:
            return EvalSliceResult(
                slice_id=slice_input.slice_id,
                status="EMPTY_CANDIDATE_SLICE",
                ndcg_at_k=None,
                mrr=None,
                recall_at_k=None,
                pr_auc=None,
                ild_at_k=0.0,
            )

        ild = _compute_ild(items, k)
        positive_in_items = sum(1 for it in items if it.relevance > 0.0)
        if slice_input.all_negative or (slice_input.total_relevant_in_pool == 0 and positive_in_items == 0):
            status = "ALL_NEGATIVE_SLICE" if slice_input.all_negative else "EMPTY_RELEVANT_SLICE"
            return EvalSliceResult(
                slice_id=slice_input.slice_id,
                status=status,
                ndcg_at_k=None,
                mrr=None,
                recall_at_k=None,
                pr_auc=None,
                ild_at_k=ild,
            )

        relevances = [it.relevance for it in items]
        ideal_relevances = sorted(relevances, reverse=True)
        idcg = _dcg(ideal_relevances, k)
        if idcg <= 0.0:
            return EvalSliceResult(
                slice_id=slice_input.slice_id,
                status="EMPTY_RELEVANT_SLICE",
                ndcg_at_k=None,
                mrr=None,
                recall_at_k=None,
                pr_auc=None,
                ild_at_k=ild,
            )

        dcg = _dcg(relevances, k)
        ndcg = dcg / idcg

        mrr = 0.0
        for idx, it in enumerate(items, start=1):
            if it.relevance > 0.0:
                mrr = 1.0 / float(idx)
                break

        denom_rel = max(slice_input.total_relevant_in_pool, positive_in_items)
        hits_at_k = sum(1 for it in items[:k] if it.relevance > 0.0)
        recall_at_k = min(1.0, float(hits_at_k) / float(denom_rel)) if denom_rel > 0 else None
        pr_auc = _compute_pr_auc(items)

        return EvalSliceResult(
            slice_id=slice_input.slice_id,
            status="OK",
            ndcg_at_k=ndcg,
            mrr=mrr,
            recall_at_k=recall_at_k,
            pr_auc=pr_auc,
            ild_at_k=ild,
        )

    def evaluate_batch(self, raw_or_parsed: Sequence[EvalSliceInput | Mapping[str, Any]], k: int = 5) -> EvalBatchReport:
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        slices: list[EvalSliceInput] = []
        for entry in raw_or_parsed:
            if isinstance(entry, EvalSliceInput):
                slices.append(entry)
            else:
                slices.extend(self.parse_slices([entry]))

        results = tuple(self.evaluate_slice(s, k=k) for s in slices)
        valid = [r for r in results if r.status == "OK"]
        empty_rel = sum(1 for r in results if r.status == "EMPTY_RELEVANT_SLICE")
        all_neg = sum(1 for r in results if r.status == "ALL_NEGATIVE_SLICE")
        empty_cand = sum(1 for r in results if r.status == "EMPTY_CANDIDATE_SLICE")

        def _safe_mean(vals: list[float | None]) -> float | None:
            clean = [v for v in vals if v is not None]
            return (sum(clean) / float(len(clean))) if clean else None

        mean_ild = (sum(r.ild_at_k for r in results) / float(len(results))) if results else 0.0

        return EvalBatchReport(
            k=k,
            total_slices=len(results),
            valid_slice_count=len(valid),
            empty_relevant_count=empty_rel,
            all_negative_count=all_neg,
            empty_candidate_count=empty_cand,
            mean_ndcg_at_k=_safe_mean([r.ndcg_at_k for r in valid]),
            mean_mrr=_safe_mean([r.mrr for r in valid]),
            mean_recall_at_k=_safe_mean([r.recall_at_k for r in valid]),
            mean_pr_auc=_safe_mean([r.pr_auc for r in valid]),
            mean_ild_at_k=mean_ild,
            slices=results,
        )

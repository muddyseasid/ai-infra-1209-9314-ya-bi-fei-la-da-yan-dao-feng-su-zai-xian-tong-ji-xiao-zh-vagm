"""Contracts for offline via ferrata ranking and diversity evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EvalRankedItem:
    """Single evaluated route entry with ground-truth relevance and prediction score."""

    route_id: str
    rock_type: str
    grade: str
    relevance: float
    pred_score: float


@dataclass(frozen=True)
class EvalSliceInput:
    """One offline evaluation query slice."""

    slice_id: str
    ranked_items: tuple[EvalRankedItem, ...]
    total_relevant_in_pool: int
    all_negative: bool = False


@dataclass(frozen=True)
class EvalSliceResult:
    """Computed metrics and diagnostic status for one evaluation slice."""

    slice_id: str
    status: str
    ndcg_at_k: float | None
    mrr: float | None
    recall_at_k: float | None
    pr_auc: float | None
    ild_at_k: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_id": self.slice_id,
            "status": self.status,
            "ndcg_at_k": None if self.ndcg_at_k is None else round(self.ndcg_at_k, 6),
            "mrr": None if self.mrr is None else round(self.mrr, 6),
            "recall_at_k": None if self.recall_at_k is None else round(self.recall_at_k, 6),
            "pr_auc": None if self.pr_auc is None else round(self.pr_auc, 6),
            "ild_at_k": round(self.ild_at_k, 6),
        }


@dataclass(frozen=True)
class EvalBatchReport:
    """Aggregated offline evaluation metrics isolating empty and all-negative slices."""

    k: int
    total_slices: int
    valid_slice_count: int
    empty_relevant_count: int
    all_negative_count: int
    empty_candidate_count: int
    mean_ndcg_at_k: float | None
    mean_mrr: float | None
    mean_recall_at_k: float | None
    mean_pr_auc: float | None
    mean_ild_at_k: float
    slices: tuple[EvalSliceResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "total_slices": self.total_slices,
            "valid_slice_count": self.valid_slice_count,
            "empty_relevant_count": self.empty_relevant_count,
            "all_negative_count": self.all_negative_count,
            "empty_candidate_count": self.empty_candidate_count,
            "mean_ndcg_at_k": None if self.mean_ndcg_at_k is None else round(self.mean_ndcg_at_k, 6),
            "mean_mrr": None if self.mean_mrr is None else round(self.mean_mrr, 6),
            "mean_recall_at_k": None if self.mean_recall_at_k is None else round(self.mean_recall_at_k, 6),
            "mean_pr_auc": None if self.mean_pr_auc is None else round(self.mean_pr_auc, 6),
            "mean_ild_at_k": round(self.mean_ild_at_k, 6),
            "slices": [s.to_dict() for s in self.slices],
        }

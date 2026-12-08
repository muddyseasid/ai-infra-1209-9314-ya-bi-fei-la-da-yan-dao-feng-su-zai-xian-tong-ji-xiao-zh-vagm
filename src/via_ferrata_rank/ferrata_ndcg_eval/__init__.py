"""Offline NDCG@k, MRR, PR-AUC, and ILD evaluation with safe empty-slice handling."""

from .contracts import (
    EvalBatchReport,
    EvalRankedItem,
    EvalSliceInput,
    EvalSliceResult,
)
from .service import FerrataNdcgEvalService

__all__ = [
    "EvalBatchReport",
    "EvalRankedItem",
    "EvalSliceInput",
    "EvalSliceResult",
    "FerrataNdcgEvalService",
]

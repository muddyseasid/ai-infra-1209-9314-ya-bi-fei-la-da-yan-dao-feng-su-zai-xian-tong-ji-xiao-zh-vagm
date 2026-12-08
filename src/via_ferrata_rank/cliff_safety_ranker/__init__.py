"""Batch-invariant single-sample cliff safety ranker with shifted Softmax."""

from .contracts import (
    CompiledScorerSpec,
    RankedCliffRoute,
    SafetyRankResult,
)
from .service import (
    CliffSafetyRankerService,
    decimal_logsumexp_oracle,
    decimal_softmax_oracle,
    shifted_logsumexp,
    shifted_softmax,
)

__all__ = [
    "CliffSafetyRankerService",
    "CompiledScorerSpec",
    "RankedCliffRoute",
    "SafetyRankResult",
    "decimal_logsumexp_oracle",
    "decimal_softmax_oracle",
    "shifted_logsumexp",
    "shifted_softmax",
]

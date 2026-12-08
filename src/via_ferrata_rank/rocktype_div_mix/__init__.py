"""Rock-type sliding-window diversity scatter and largest-remainder quota mixer."""

from .contracts import (
    DiversityMixResult,
    DiversifiedRouteSlot,
    RocktypeQuotaRule,
)
from .service import RocktypeDivMixService, allocate_rocktype_quotas

__all__ = [
    "DiversifiedRouteSlot",
    "DiversityMixResult",
    "RocktypeDivMixService",
    "RocktypeQuotaRule",
    "allocate_rocktype_quotas",
]

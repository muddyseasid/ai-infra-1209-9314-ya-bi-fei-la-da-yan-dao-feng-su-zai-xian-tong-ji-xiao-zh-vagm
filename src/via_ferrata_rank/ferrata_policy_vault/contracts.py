"""Contracts for optimistic-locked ferrata policy publishing and rollback."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

CODE_SCHEMA_VERSION = "ferrata-policy-schema-2026.07"


class StalePolicyVersionError(RuntimeError):
    """Raised when optimistic lock expected_version does not match active version."""

    def __init__(self, expected_version: int, actual_version: int) -> None:
        self.code = "STALE_POLICY_VERSION"
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Stale policy submission: expected_version={expected_version}, active_version={actual_version}"
        )


@dataclass(frozen=True)
class PolicySnapshot:
    """Immutable view of the currently active rock-type and storm-window policy."""

    version: int
    config_hash: str
    payload: dict[str, Any]
    actor: str
    note: str
    created_utc: str
    storage_mode: str
    degraded: bool
    fallback_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "config_hash": self.config_hash,
            "payload": self.payload,
            "actor": self.actor,
            "note": self.note,
            "created_utc": self.created_utc,
            "storage_mode": self.storage_mode,
            "degraded": self.degraded,
            "fallback_reason": self.fallback_reason,
        }


@dataclass(frozen=True)
class PolicyPublishReceipt:
    """Result of publishing or rolling back a policy with downstream cache broadcast."""

    snapshot: PolicySnapshot
    invalidated_modules: tuple[str, ...]
    action: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "snapshot": self.snapshot.to_dict(),
            "invalidated_modules": list(self.invalidated_modules),
        }

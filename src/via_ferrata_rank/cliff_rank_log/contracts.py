"""Contracts for hash-chained cliff ranking ledger and atomic JSON export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

GENESIS_HASH = "0" * 64


class ChainTamperError(RuntimeError):
    """Raised when SHA-256 hash-chain verification fails."""

    def __init__(self, seq: int, reason: str) -> None:
        self.code = "CHAIN_TAMPER_DETECTED"
        self.seq = seq
        self.reason = reason
        super().__init__(f"Ledger tamper detected at seq={seq}: {reason}")


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable SHA-256 hash-linked ranking audit record."""

    seq: int
    prev_hash: str
    entry_hash: str
    config_hash: str
    climber_id: str
    payload: dict[str, Any]
    created_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
            "config_hash": self.config_hash,
            "climber_id": self.climber_id,
            "payload": self.payload,
            "created_utc": self.created_utc,
        }


@dataclass(frozen=True)
class ChainVerificationResult:
    """Verification report across the entire ranking audit ledger."""

    valid: bool
    entry_count: int
    head_hash: str
    broken_seq: int | None = None
    failure_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "broken_seq": self.broken_seq,
            "failure_reason": self.failure_reason,
        }


@dataclass(frozen=True)
class LedgerExportReceipt:
    """Result of verified atomic JSON export."""

    export_path: str
    entry_count: int
    head_hash: str
    config_hash_context: str | None
    bytes_written: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "export_path": self.export_path,
            "entry_count": self.entry_count,
            "head_hash": self.head_hash,
            "config_hash_context": self.config_hash_context,
            "bytes_written": self.bytes_written,
        }

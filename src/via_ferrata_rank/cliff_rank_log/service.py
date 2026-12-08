"""SHA-256 hash-chained ranking log, tamper detection, and atomic JSON export."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..ferrata_db import FerrataVaultStorage
from .contracts import (
    GENESIS_HASH,
    ChainTamperError,
    ChainVerificationResult,
    LedgerEntry,
    LedgerExportReceipt,
)


def compute_entry_hash(
    *,
    seq: int,
    prev_hash: str,
    config_hash: str,
    climber_id: str,
    payload: Mapping[str, Any],
    created_utc: str,
) -> str:
    """Compute canonical SHA-256 hash for a ranking audit ledger entry."""
    body = {
        "seq": seq,
        "prev_hash": prev_hash,
        "config_hash": config_hash,
        "climber_id": climber_id,
        "payload": payload,
        "created_utc": created_utc,
    }
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class CliffRankLogService:
    """Append-only hash-chained audit ledger with config_hash cache invalidation."""

    def __init__(self, storage: FerrataVaultStorage | None = None) -> None:
        self._storage = storage
        self._entries: list[LedgerEntry] = []
        self._compiled_export_cache: dict[str, str] = {}
        self._active_config_hash: str | None = None
        self._invalidation_count: int = 0
        if self._storage is not None:
            for row in self._storage.load_ledger_rows():
                self._entries.append(
                    LedgerEntry(
                        seq=int(row["seq"]),
                        prev_hash=str(row["prev_hash"]),
                        entry_hash=str(row["entry_hash"]),
                        config_hash=str(row["config_hash"]),
                        climber_id=str(row["climber_id"]),
                        payload=dict(row["payload"]),
                        created_utc=str(row["created_utc"]),
                    )
                )

    @property
    def invalidation_count(self) -> int:
        return self._invalidation_count

    @property
    def active_config_hash(self) -> str | None:
        return self._active_config_hash

    @property
    def cache_size(self) -> int:
        return len(self._compiled_export_cache)

    def invalidate_cache(self, new_config_hash: str | None = None) -> None:
        """Invalidate cached ledger summary and update tracked config_hash."""
        self._compiled_export_cache.clear()
        self._active_config_hash = new_config_hash
        self._invalidation_count += 1

    def append_dispatch_record(
        self,
        *,
        climber_id: str,
        config_hash: str,
        dispatched_ids: Sequence[str],
        excluded_ids: Sequence[str],
        blocked_ids: Sequence[str],
        metadata: Mapping[str, Any] | None = None,
    ) -> LedgerEntry:
        """Append a new ranking dispatch audit record chained to the previous entry."""
        self._active_config_hash = config_hash
        self._compiled_export_cache.clear()
        seq = len(self._entries) + 1
        prev_hash = self._entries[-1].entry_hash if self._entries else GENESIS_HASH
        created_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        payload = {
            "dispatched_ids": list(dispatched_ids),
            "excluded_ids": list(excluded_ids),
            "blocked_ids": list(blocked_ids),
            "metadata": dict(metadata or {}),
        }
        entry_hash = compute_entry_hash(
            seq=seq,
            prev_hash=prev_hash,
            config_hash=config_hash,
            climber_id=climber_id,
            payload=payload,
            created_utc=created_utc,
        )
        entry = LedgerEntry(
            seq=seq,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
            config_hash=config_hash,
            climber_id=climber_id,
            payload=payload,
            created_utc=created_utc,
        )
        self._entries.append(entry)
        if self._storage is not None:
            self._storage.append_ledger_row(entry.to_dict())
        return entry

    def entries(self) -> list[LedgerEntry]:
        return list(self._entries)

    def verify_chain(self, records: Sequence[LedgerEntry] | None = None) -> ChainVerificationResult:
        """Verify SHA-256 chain continuity and payload integrity across all entries."""
        items = list(records) if records is not None else self._entries
        if not items:
            return ChainVerificationResult(valid=True, entry_count=0, head_hash=GENESIS_HASH)

        expected_prev = GENESIS_HASH
        for idx, entry in enumerate(items, start=1):
            if entry.seq != idx:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(items),
                    head_hash=items[-1].entry_hash,
                    broken_seq=entry.seq,
                    failure_reason=f"Sequence gap: expected {idx}, got {entry.seq}",
                )
            if entry.prev_hash != expected_prev:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(items),
                    head_hash=items[-1].entry_hash,
                    broken_seq=entry.seq,
                    failure_reason="prev_hash mismatch against predecessor entry_hash",
                )
            recomputed = compute_entry_hash(
                seq=entry.seq,
                prev_hash=entry.prev_hash,
                config_hash=entry.config_hash,
                climber_id=entry.climber_id,
                payload=entry.payload,
                created_utc=entry.created_utc,
            )
            if recomputed != entry.entry_hash:
                return ChainVerificationResult(
                    valid=False,
                    entry_count=len(items),
                    head_hash=items[-1].entry_hash,
                    broken_seq=entry.seq,
                    failure_reason="entry_hash mismatch (payload or metadata modified)",
                )
            expected_prev = entry.entry_hash

        return ChainVerificationResult(
            valid=True,
            entry_count=len(items),
            head_hash=items[-1].entry_hash,
        )

    def export_atomic_json(self, output_path: str | Path) -> LedgerExportReceipt:
        """Verify ledger integrity and atomically write JSON via temp + fsync + os.replace."""
        verification = self.verify_chain()
        if not verification.valid:
            raise ChainTamperError(
                seq=verification.broken_seq or 0,
                reason=verification.failure_reason or "hash chain invalid",
            )

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        cache_key = f"{verification.head_hash}:{self._active_config_hash or 'none'}"
        if cache_key in self._compiled_export_cache:
            serialized = self._compiled_export_cache[cache_key]
        else:
            document = {
                "schema": "via_ferrata_rank_ledger_v1",
                "config_hash_context": self._active_config_hash,
                "verification": verification.to_dict(),
                "entries": [e.to_dict() for e in self._entries],
            }
            serialized = json.dumps(document, indent=2, sort_keys=True) + "\n"
            self._compiled_export_cache[cache_key] = serialized

        data_bytes = serialized.encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=".ferrata_ledger_", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise

        return LedgerExportReceipt(
            export_path=str(target),
            entry_count=verification.entry_count,
            head_hash=verification.head_hash,
            config_hash_context=self._active_config_hash,
            bytes_written=len(data_bytes),
        )

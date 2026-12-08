"""SQLite WAL vault adapter with BEGIN IMMEDIATE locking and memory fallback."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class StorageStatus:
    """Describes the active persistence backend and fallback reason."""

    mode: str
    db_path: str
    degraded: bool
    fallback_reason: str | None = None


class FerrataVaultStorage:
    """Thread-safe SQLite WAL store with optimistic-lock transactions and fallback."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        resolved = str(db_path or os.environ.get("FERRATA_VAULT_DB") or "/tmp/via_ferrata_vault.sqlite")
        self._db_path = resolved
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        self._degraded = False
        self._fallback_reason: str | None = None
        self._mem_policies: dict[int, dict[str, Any]] = {}
        self._mem_active_version: int = 0
        self._mem_ledger: list[dict[str, Any]] = []
        self._initialize_backend()

    def _initialize_backend(self) -> None:
        with self._lock:
            try:
                target = Path(self._db_path)
                if self._db_path != ":memory:":
                    parent = target.parent
                    if parent.exists() and not parent.is_dir():
                        raise OSError(f"Parent path is not a directory: {parent}")
                    parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(
                    self._db_path,
                    timeout=5.0,
                    isolation_level=None,
                    check_same_thread=False,
                )
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA busy_timeout=5000;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ferrata_policy_versions (
                        version INTEGER PRIMARY KEY,
                        config_hash TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        actor TEXT NOT NULL,
                        note TEXT NOT NULL,
                        created_utc TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ferrata_policy_head (
                        slot_id INTEGER PRIMARY KEY CHECK (slot_id = 1),
                        active_version INTEGER NOT NULL,
                        updated_at REAL NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS ferrata_rank_ledger (
                        seq INTEGER PRIMARY KEY,
                        prev_hash TEXT NOT NULL,
                        entry_hash TEXT NOT NULL,
                        config_hash TEXT NOT NULL,
                        climber_id TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_utc TEXT NOT NULL
                    );
                    """
                )
                # Verify write capability immediately
                conn.execute("BEGIN IMMEDIATE;")
                conn.execute("COMMIT;")
                self._conn = conn
                self._degraded = False
                self._fallback_reason = None
            except (OSError, sqlite3.Error) as exc:
                self._conn = None
                self._degraded = True
                self._fallback_reason = f"{type(exc).__name__}: {exc}"

    def status(self) -> StorageStatus:
        with self._lock:
            mode = "memory_fallback" if self._degraded or self._conn is None else "sqlite_wal"
            return StorageStatus(
                mode=mode,
                db_path=self._db_path,
                degraded=self._degraded,
                fallback_reason=self._fallback_reason,
            )

    def get_active_policy_row(self) -> tuple[int, dict[str, Any] | None]:
        with self._lock:
            if self._conn is None:
                if self._mem_active_version == 0:
                    return 0, None
                return self._mem_active_version, dict(self._mem_policies[self._mem_active_version])
            try:
                head = self._conn.execute(
                    "SELECT active_version FROM ferrata_policy_head WHERE slot_id = 1;"
                ).fetchone()
                if head is None:
                    return 0, None
                ver = int(head["active_version"])
                row = self._conn.execute(
                    "SELECT * FROM ferrata_policy_versions WHERE version = ?;",
                    (ver,),
                ).fetchone()
                if row is None:
                    return 0, None
                return ver, {
                    "version": int(row["version"]),
                    "config_hash": str(row["config_hash"]),
                    "payload": json.loads(row["payload_json"]),
                    "actor": str(row["actor"]),
                    "note": str(row["note"]),
                    "created_utc": str(row["created_utc"]),
                }
            except sqlite3.Error as exc:
                self._switch_to_memory(exc)
                return self.get_active_policy_row()

    def get_policy_by_version(self, version: int) -> dict[str, Any] | None:
        with self._lock:
            if self._conn is None:
                item = self._mem_policies.get(version)
                return dict(item) if item is not None else None
            try:
                row = self._conn.execute(
                    "SELECT * FROM ferrata_policy_versions WHERE version = ?;",
                    (version,),
                ).fetchone()
                if row is None:
                    return None
                return {
                    "version": int(row["version"]),
                    "config_hash": str(row["config_hash"]),
                    "payload": json.loads(row["payload_json"]),
                    "actor": str(row["actor"]),
                    "note": str(row["note"]),
                    "created_utc": str(row["created_utc"]),
                }
            except sqlite3.Error as exc:
                self._switch_to_memory(exc)
                return self.get_policy_by_version(version)

    def list_policy_history(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._conn is None:
                return [dict(self._mem_policies[v]) for v in sorted(self._mem_policies)]
            try:
                rows = self._conn.execute(
                    "SELECT version, config_hash, actor, note, created_utc "
                    "FROM ferrata_policy_versions ORDER BY version ASC;"
                ).fetchall()
                return [
                    {
                        "version": int(r["version"]),
                        "config_hash": str(r["config_hash"]),
                        "actor": str(r["actor"]),
                        "note": str(r["note"]),
                        "created_utc": str(r["created_utc"]),
                    }
                    for r in rows
                ]
            except sqlite3.Error as exc:
                self._switch_to_memory(exc)
                return self.list_policy_history()

    def commit_policy_version(
        self,
        *,
        expected_version: int,
        new_version: int,
        config_hash: str,
        payload: dict[str, Any],
        actor: str,
        note: str,
        created_utc: str,
    ) -> tuple[bool, int]:
        """Atomically publish or rollback policy using BEGIN IMMEDIATE optimistic lock."""
        with self._lock:
            if self._conn is None:
                if self._mem_active_version != expected_version:
                    return False, self._mem_active_version
                next_ver = max(self._mem_policies.keys(), default=0) + 1
                actual_ver = max(new_version, next_ver)
                self._mem_policies[actual_ver] = {
                    "version": actual_ver,
                    "config_hash": config_hash,
                    "payload": json.loads(json.dumps(payload)),
                    "actor": actor,
                    "note": note,
                    "created_utc": created_utc,
                }
                self._mem_active_version = actual_ver
                return True, actual_ver

            try:
                self._conn.execute("BEGIN IMMEDIATE;")
                head = self._conn.execute(
                    "SELECT active_version FROM ferrata_policy_head WHERE slot_id = 1;"
                ).fetchone()
                current_active = int(head["active_version"]) if head is not None else 0
                if current_active != expected_version:
                    self._conn.execute("ROLLBACK;")
                    return False, current_active
                max_row = self._conn.execute(
                    "SELECT COALESCE(MAX(version), 0) AS max_ver FROM ferrata_policy_versions;"
                ).fetchone()
                actual_ver = max(new_version, int(max_row["max_ver"]) + 1)
                self._conn.execute(
                    """
                    INSERT INTO ferrata_policy_versions
                        (version, config_hash, payload_json, actor, note, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?);
                    """,
                    (
                        actual_ver,
                        config_hash,
                        json.dumps(payload, sort_keys=True, separators=(",", ":")),
                        actor,
                        note,
                        created_utc,
                    ),
                )
                self._conn.execute(
                    """
                    INSERT INTO ferrata_policy_head (slot_id, active_version, updated_at)
                    VALUES (1, ?, ?)
                    ON CONFLICT(slot_id) DO UPDATE SET
                        active_version = excluded.active_version,
                        updated_at = excluded.updated_at;
                    """,
                    (actual_ver, time.time()),
                )
                self._conn.execute("COMMIT;")
                return True, actual_ver
            except sqlite3.Error as exc:
                try:
                    self._conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                self._switch_to_memory(exc)
                return self.commit_policy_version(
                    expected_version=expected_version,
                    new_version=new_version,
                    config_hash=config_hash,
                    payload=payload,
                    actor=actor,
                    note=note,
                    created_utc=created_utc,
                )

    def append_ledger_row(self, row: dict[str, Any]) -> None:
        with self._lock:
            if self._conn is None:
                self._mem_ledger.append(dict(row))
                return
            try:
                self._conn.execute("BEGIN IMMEDIATE;")
                self._conn.execute(
                    """
                    INSERT INTO ferrata_rank_ledger
                        (seq, prev_hash, entry_hash, config_hash, climber_id, payload_json, created_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        int(row["seq"]),
                        str(row["prev_hash"]),
                        str(row["entry_hash"]),
                        str(row["config_hash"]),
                        str(row["climber_id"]),
                        json.dumps(row["payload"], sort_keys=True, separators=(",", ":")),
                        str(row["created_utc"]),
                    ),
                )
                self._conn.execute("COMMIT;")
            except sqlite3.Error as exc:
                try:
                    self._conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                self._switch_to_memory(exc)
                self._mem_ledger.append(dict(row))

    def load_ledger_rows(self) -> list[dict[str, Any]]:
        with self._lock:
            if self._conn is None:
                return [dict(item) for item in self._mem_ledger]
            try:
                rows = self._conn.execute(
                    "SELECT seq, prev_hash, entry_hash, config_hash, climber_id, payload_json, created_utc "
                    "FROM ferrata_rank_ledger ORDER BY seq ASC;"
                ).fetchall()
                return [
                    {
                        "seq": int(r["seq"]),
                        "prev_hash": str(r["prev_hash"]),
                        "entry_hash": str(r["entry_hash"]),
                        "config_hash": str(r["config_hash"]),
                        "climber_id": str(r["climber_id"]),
                        "payload": json.loads(r["payload_json"]),
                        "created_utc": str(r["created_utc"]),
                    }
                    for r in rows
                ]
            except sqlite3.Error as exc:
                self._switch_to_memory(exc)
                return [dict(item) for item in self._mem_ledger]

    def _switch_to_memory(self, exc: Exception) -> None:
        self._conn = None
        self._degraded = True
        self._fallback_reason = f"{type(exc).__name__}: {exc}"

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except sqlite3.Error:
                    pass
                self._conn = None

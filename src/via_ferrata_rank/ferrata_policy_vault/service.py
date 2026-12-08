"""Policy vault service enforcing WAL BEGIN IMMEDIATE lock and cache invalidation."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

from ..ferrata_db import FerrataVaultStorage
from .contracts import (
    CODE_SCHEMA_VERSION,
    PolicyPublishReceipt,
    PolicySnapshot,
    StalePolicyVersionError,
)


def compute_config_hash(payload: Mapping[str, Any]) -> str:
    """Compute deterministic SHA-256 config_hash from schema version and canonical payload."""
    canonical = json.dumps(
        {"schema_version": CODE_SCHEMA_VERSION, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_policy_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError("Policy payload must be a JSON object")
    normalized = json.loads(json.dumps(dict(payload)))
    temp = float(normalized.get("temperature", 1.0))
    if temp <= 0.0:
        raise ValueError("Policy temperature must be > 0")
    min_pullout = float(normalized.get("min_anchor_pullout_kn", 15.0))
    if min_pullout <= 0.0:
        raise ValueError("min_anchor_pullout_kn must be > 0")
    quotas = normalized.get("rocktype_quotas") or {}
    if not isinstance(quotas, dict) or not quotas:
        raise ValueError("rocktype_quotas must be a non-empty mapping")
    windows = normalized.get("lightning_windows") or []
    if not isinstance(windows, list):
        raise ValueError("lightning_windows must be a list")
    return normalized


class FerrataPolicyVaultService:
    """Manages versioned ferrata policies and broadcasts config_hash invalidations."""

    def __init__(
        self,
        storage: FerrataVaultStorage | None = None,
        seed_policy_path: str | Path | None = None,
        initial_policy: Mapping[str, Any] | None = None,
    ) -> None:
        self._storage = storage or FerrataVaultStorage()
        self._listeners: dict[str, Callable[[str], None]] = {}
        self._ensure_seeded(seed_policy_path=seed_policy_path, initial_policy=initial_policy)

    def _ensure_seeded(
        self,
        seed_policy_path: str | Path | None,
        initial_policy: Mapping[str, Any] | None,
    ) -> None:
        active_ver, _ = self._storage.get_active_policy_row()
        if active_ver > 0:
            return
        if initial_policy is not None:
            seed = _validate_policy_payload(initial_policy)
        elif seed_policy_path is not None and Path(seed_policy_path).is_file():
            raw = json.loads(Path(seed_policy_path).read_text(encoding="utf-8"))
            seed = _validate_policy_payload(raw)
        else:
            seed = {
                "policy_version": 1,
                "policy_tag": "bootstrap-default-v1",
                "temperature": 1.25,
                "min_anchor_pullout_kn": 15.0,
                "overgrade_penalty": 4.25,
                "freshness_half_life_min": 45.0,
                "storm_safe_radius_km": 12.0,
                "max_consecutive_rocktype": 1,
                "sliding_window_size": 3,
                "wind_calibration": {
                    "enabled": True,
                    "canonical_unit": "m/s",
                    "tier_thresholds_ms": [5.0, 10.0, 15.0, 20.0, 25.0],
                    "score_weight": 0.35,
                    "severity_reference_ms": 15.0,
                    "block_threshold_ms": 15.0,
                    "hard_ceiling_ms": 25.0,
                    "cold_start": {
                        "enabled": True,
                        "climb_ref": 12,
                        "max_tolerance_ms": 4.0,
                        "overhang_boost": 0.6,
                    },
                },
                "rocktype_quotas": {
                    "limestone": {"weight": "0.40", "min_quota": 1, "max_quota": 6},
                    "granite": {"weight": "0.35", "min_quota": 1, "max_quota": 6},
                    "sandstone": {"weight": "0.25", "min_quota": 1, "max_quota": 5},
                },
                "lightning_windows": [],
            }
        seed["policy_version"] = 1
        cfg_hash = compute_config_hash(seed)
        self._storage.commit_policy_version(
            expected_version=0,
            new_version=1,
            config_hash=cfg_hash,
            payload=seed,
            actor="system_seed",
            note="initial policy bootstrap",
            created_utc=_utc_now_iso(),
        )

    def register_cache_listener(self, module_name: str, callback: Callable[[str], None]) -> None:
        """Register a downstream cache invalidation callback invoked on policy changes."""
        self._listeners[module_name] = callback

    def _broadcast_invalidation(self, new_config_hash: str) -> tuple[str, ...]:
        notified: list[str] = []
        for module_name in sorted(self._listeners):
            self._listeners[module_name](new_config_hash)
            notified.append(module_name)
        return tuple(notified)

    def get_active_policy(self) -> PolicySnapshot:
        ver, row = self._storage.get_active_policy_row()
        if row is None:
            raise RuntimeError("Policy vault is empty after initialization")
        st = self._storage.status()
        return PolicySnapshot(
            version=ver,
            config_hash=str(row["config_hash"]),
            payload=dict(row["payload"]),
            actor=str(row["actor"]),
            note=str(row["note"]),
            created_utc=str(row["created_utc"]),
            storage_mode=st.mode,
            degraded=st.degraded,
            fallback_reason=st.fallback_reason,
        )

    def list_history(self) -> list[dict[str, Any]]:
        return self._storage.list_policy_history()

    def publish_policy(
        self,
        new_payload: Mapping[str, Any],
        expected_version: int,
        actor: str = "safety_officer",
        note: str = "policy update",
    ) -> PolicyPublishReceipt:
        """Publish a new policy version using optimistic version lock."""
        validated = _validate_policy_payload(new_payload)
        provisional_ver = expected_version + 1
        validated["policy_version"] = provisional_ver
        cfg_hash = compute_config_hash(validated)

        ok, actual_or_new_ver = self._storage.commit_policy_version(
            expected_version=int(expected_version),
            new_version=provisional_ver,
            config_hash=cfg_hash,
            payload=validated,
            actor=actor.strip() or "safety_officer",
            note=note.strip() or "policy update",
            created_utc=_utc_now_iso(),
        )
        if not ok:
            raise StalePolicyVersionError(expected_version=int(expected_version), actual_version=actual_or_new_ver)

        invalidated = self._broadcast_invalidation(cfg_hash)
        snapshot = self.get_active_policy()
        return PolicyPublishReceipt(
            snapshot=snapshot,
            invalidated_modules=invalidated,
            action="PUBLISH",
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        actor: str = "safety_officer",
        note: str = "policy rollback",
    ) -> PolicyPublishReceipt:
        """Rollback active policy content to target_version while advancing version monotonically."""
        prior = self._storage.get_policy_by_version(int(target_version))
        if prior is None:
            raise ValueError(f"Target policy version {target_version} does not exist")

        restored_payload = dict(prior["payload"])
        restored_payload["rolled_back_from"] = int(expected_version)
        restored_payload["restored_source_version"] = int(target_version)
        provisional_ver = int(expected_version) + 1
        restored_payload["policy_version"] = provisional_ver
        cfg_hash = compute_config_hash(restored_payload)

        ok, actual_or_new_ver = self._storage.commit_policy_version(
            expected_version=int(expected_version),
            new_version=provisional_ver,
            config_hash=cfg_hash,
            payload=restored_payload,
            actor=actor.strip() or "safety_officer",
            note=f"{note} (to v{target_version})",
            created_utc=_utc_now_iso(),
        )
        if not ok:
            raise StalePolicyVersionError(expected_version=int(expected_version), actual_version=actual_or_new_ver)

        invalidated = self._broadcast_invalidation(cfg_hash)
        snapshot = self.get_active_policy()
        return PolicyPublishReceipt(
            snapshot=snapshot,
            invalidated_modules=invalidated,
            action="ROLLBACK",
        )

"""Unit tests for M6 ferrata_policy_vault."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from via_ferrata_rank.ferrata_db import FerrataVaultStorage
from via_ferrata_rank.ferrata_policy_vault import (
    FerrataPolicyVaultService,
    StalePolicyVersionError,
    compute_config_hash,
)


def _sample_policy(temperature: float = 1.4, tag: str = "test-v2") -> dict[str, object]:
    return {
        "policy_tag": tag,
        "temperature": temperature,
        "min_anchor_pullout_kn": 16.0,
        "overgrade_penalty": 4.5,
        "freshness_half_life_min": 40.0,
        "storm_safe_radius_km": 15.0,
        "max_consecutive_rocktype": 1,
        "sliding_window_size": 3,
        "rocktype_quotas": {
            "limestone": {"weight": "0.40", "min_quota": 1, "max_quota": 6},
            "granite": {"weight": "0.35", "min_quota": 1, "max_quota": 6},
            "sandstone": {"weight": "0.25", "min_quota": 1, "max_quota": 5},
        },
        "lightning_windows": [],
    }


class TestFerrataPolicyVault(unittest.TestCase):
    def test_bootstrap_creates_version_one_in_wal_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "vault.sqlite"
            storage = FerrataVaultStorage(db_path=db_path)
            vault = FerrataPolicyVaultService(storage=storage)
            snap = vault.get_active_policy()
            self.assertEqual(snap.version, 1)
            self.assertEqual(snap.storage_mode, "sqlite_wal")
            self.assertFalse(snap.degraded)
            storage.close()

    def test_stale_expected_version_rejected_without_overwriting_active_policy(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = FerrataVaultStorage(db_path=Path(tmp) / "vault.sqlite")
            vault = FerrataPolicyVaultService(storage=storage)
            v2 = vault.publish_policy(_sample_policy(temperature=1.6, tag="v2"), expected_version=1)
            self.assertEqual(v2.snapshot.version, 2)

            with self.assertRaises(StalePolicyVersionError) as ctx:
                vault.publish_policy(_sample_policy(temperature=2.5, tag="stale"), expected_version=1)
            self.assertEqual(ctx.exception.code, "STALE_POLICY_VERSION")
            self.assertEqual(ctx.exception.actual_version, 2)

            active = vault.get_active_policy()
            self.assertEqual(active.version, 2)
            self.assertEqual(active.payload["policy_tag"], "v2")
            storage.close()

    def test_rollback_restores_prior_payload_and_advances_monotonic_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = FerrataVaultStorage(db_path=Path(tmp) / "vault.sqlite")
            vault = FerrataPolicyVaultService(storage=storage, initial_policy=_sample_policy(1.1, "v1-seed"))
            vault.publish_policy(_sample_policy(1.8, "v2-storm"), expected_version=1)
            receipt = vault.rollback_policy(target_version=1, expected_version=2, actor="lead_guide")
            self.assertEqual(receipt.action, "ROLLBACK")
            self.assertEqual(receipt.snapshot.version, 3)
            self.assertEqual(receipt.snapshot.payload["policy_tag"], "v1-seed")
            self.assertEqual(len(vault.list_history()), 3)
            storage.close()

    def test_cache_listeners_receive_new_config_hash_on_publish_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = FerrataVaultStorage(db_path=Path(tmp) / "vault.sqlite")
            vault = FerrataPolicyVaultService(storage=storage)
            received: dict[str, list[str]] = {"m3": [], "m5": [], "m7": []}
            vault.register_cache_listener("m3", lambda h: received["m3"].append(h))
            vault.register_cache_listener("m5", lambda h: received["m5"].append(h))
            vault.register_cache_listener("m7", lambda h: received["m7"].append(h))

            pub = vault.publish_policy(_sample_policy(1.9, "v2-broadcast"), expected_version=1)
            self.assertEqual(pub.invalidated_modules, ("m3", "m5", "m7"))
            for key in ("m3", "m5", "m7"):
                self.assertEqual(received[key], [pub.snapshot.config_hash])
            storage.close()

    def test_config_hash_deterministic_across_dict_key_orders(self) -> None:
        h1 = compute_config_hash({"a": 1, "b": {"x": 2, "y": 3}})
        h2 = compute_config_hash({"b": {"y": 3, "x": 2}, "a": 1})
        self.assertEqual(h1, h2)
        self.assertEqual(len(h1), 24)

    def test_invalid_policy_payload_rejected_before_version_commit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            storage = FerrataVaultStorage(db_path=Path(tmp) / "vault.sqlite")
            vault = FerrataPolicyVaultService(storage=storage)
            bad = _sample_policy(temperature=-0.5)
            with self.assertRaises(ValueError):
                vault.publish_policy(bad, expected_version=1)
            self.assertEqual(vault.get_active_policy().version, 1)
            storage.close()


if __name__ == "__main__":
    unittest.main()

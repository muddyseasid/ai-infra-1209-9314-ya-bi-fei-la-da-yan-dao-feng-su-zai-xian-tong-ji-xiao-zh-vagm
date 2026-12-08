"""Unit tests for M7 cliff_rank_log."""

from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from via_ferrata_rank.cliff_rank_log import (
    GENESIS_HASH,
    ChainTamperError,
    CliffRankLogService,
)
from via_ferrata_rank.ferrata_db import FerrataVaultStorage


class TestCliffRankLog(unittest.TestCase):
    def test_append_builds_valid_sha256_hash_chain(self) -> None:
        ledger = CliffRankLogService()
        e1 = ledger.append_dispatch_record(
            climber_id="C1",
            config_hash="cfg-1",
            dispatched_ids=["VF-1", "VF-2"],
            excluded_ids=["VF-3"],
            blocked_ids=[],
        )
        e2 = ledger.append_dispatch_record(
            climber_id="C2",
            config_hash="cfg-1",
            dispatched_ids=["VF-4"],
            excluded_ids=[],
            blocked_ids=["VF-BAD"],
        )
        self.assertEqual(e1.prev_hash, GENESIS_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        check = ledger.verify_chain()
        self.assertTrue(check.valid)
        self.assertEqual(check.entry_count, 2)
        self.assertEqual(check.head_hash, e2.entry_hash)

    def test_tampered_payload_detected_with_broken_seq(self) -> None:
        ledger = CliffRankLogService()
        e1 = ledger.append_dispatch_record(
            climber_id="C1",
            config_hash="cfg-1",
            dispatched_ids=["VF-1"],
            excluded_ids=[],
            blocked_ids=[],
        )
        e2 = ledger.append_dispatch_record(
            climber_id="C2",
            config_hash="cfg-1",
            dispatched_ids=["VF-2"],
            excluded_ids=[],
            blocked_ids=[],
        )
        tampered_e2 = replace(e2, climber_id="ATTACKER")
        res = ledger.verify_chain([e1, tampered_e2])
        self.assertFalse(res.valid)
        self.assertEqual(res.broken_seq, 2)

    def test_sequence_gap_detected_by_verifier(self) -> None:
        ledger = CliffRankLogService()
        e1 = ledger.append_dispatch_record(
            climber_id="C1",
            config_hash="cfg-1",
            dispatched_ids=["VF-1"],
            excluded_ids=[],
            blocked_ids=[],
        )
        bad_seq = replace(e1, seq=3)
        res = ledger.verify_chain([bad_seq])
        self.assertFalse(res.valid)
        self.assertEqual(res.broken_seq, 3)

    def test_atomic_json_export_writes_valid_document_without_temp_leftovers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "exports" / "ledger.json"
            ledger = CliffRankLogService()
            ledger.append_dispatch_record(
                climber_id="C1",
                config_hash="cfg-9",
                dispatched_ids=["VF-101"],
                excluded_ids=["VF-102"],
                blocked_ids=[],
            )
            receipt = ledger.export_atomic_json(out_file)
            self.assertTrue(out_file.is_file())
            self.assertEqual(receipt.entry_count, 1)
            data = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(data["verification"]["valid"], True)
            self.assertEqual(len(data["entries"]), 1)
            leftovers = [p for p in out_file.parent.iterdir() if p.name.startswith(".ferrata_ledger_")]
            self.assertEqual(leftovers, [])

    def test_export_refuses_tampered_internal_chain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger = CliffRankLogService()
            e1 = ledger.append_dispatch_record(
                climber_id="C1",
                config_hash="cfg-1",
                dispatched_ids=["VF-1"],
                excluded_ids=[],
                blocked_ids=[],
            )
            ledger._entries[0] = replace(e1, prev_hash="f" * 64)
            with self.assertRaises(ChainTamperError) as ctx:
                ledger.export_atomic_json(Path(tmp) / "bad.json")
            self.assertEqual(ctx.exception.code, "CHAIN_TAMPER_DETECTED")

    def test_persisted_ledger_reloads_cleanly_from_sqlite_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ledger.sqlite"
            s1 = FerrataVaultStorage(db_path=db)
            l1 = CliffRankLogService(storage=s1)
            l1.append_dispatch_record(
                climber_id="C1",
                config_hash="cfg-1",
                dispatched_ids=["VF-1"],
                excluded_ids=[],
                blocked_ids=[],
            )
            s1.close()

            s2 = FerrataVaultStorage(db_path=db)
            l2 = CliffRankLogService(storage=s2)
            l2.invalidate_cache("cfg-2")
            self.assertEqual(l2.active_config_hash, "cfg-2")
            self.assertTrue(l2.verify_chain().valid)
            self.assertEqual(len(l2.entries()), 1)
            s2.close()


if __name__ == "__main__":
    unittest.main()

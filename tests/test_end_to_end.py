"""End-to-end integration tests for CLI, HTTP server, cache invalidation, and DB fallback."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from via_ferrata_rank.pipeline import ViaFerrataPipeline
from via_ferrata_rank.server import create_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, object]]:
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestEndToEnd(unittest.TestCase):
    def test_cli_demo_and_degraded_commands_output_valid_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "cli.sqlite")
            env = dict(os.environ)
            env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
            for cmd in ("demo", "degraded"):
                proc = subprocess.run(
                    [sys.executable, "-m", "via_ferrata_rank.cli", "--db", db_path, cmd],
                    cwd=str(PROJECT_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                payload = json.loads(proc.stdout)
                self.assertIn("lightning_rerank", payload)
                self.assertIn("ledger_entry", payload)
                if cmd == "degraded":
                    self.assertIn("vertical_exposure_m", payload["welford_diagnostics"]["zero_variance_features"])
                    blocked_ids = {r["route_id"] for r in payload["safety_ranking"]["blocked_routes"]}
                    excluded_ids = {r["route_id"] for r in payload["lightning_rerank"]["excluded_routes"]}
                    self.assertIn("VF-DEG-BAD-BOLT", blocked_ids)
                    self.assertIn("VF-DEG-001", excluded_ids)

    def test_http_server_healthz_routes_and_dispatch_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "http.sqlite")
            server = create_server(host="127.0.0.1", port=0, db_path=db_path)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                status, health = _http_json(f"http://127.0.0.1:{port}/healthz")
                self.assertEqual(status, 200)
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["storage_mode"], "sqlite_wal")

                r_status, routes_doc = _http_json(f"http://127.0.0.1:{port}/routes")
                self.assertEqual(r_status, 200)
                paths = {r["path"] for r in routes_doc["routes"]}  # type: ignore[index]
                self.assertIn("/api/rank/dispatch", paths)

                sample = json.loads((PROJECT_ROOT / "sample_data/dolomite_sector_candidates.json").read_text(encoding="utf-8"))
                d_status, dispatch_doc = _http_json(
                    f"http://127.0.0.1:{port}/api/rank/dispatch",
                    method="POST",
                    body=json.dumps({"climber": sample["climber"], "candidates": sample["candidates"]}).encode("utf-8"),
                )
                self.assertEqual(d_status, 200)
                self.assertGreater(len(dispatch_doc["lightning_rerank"]["dispatched_routes"]), 0)  # type: ignore[index]

                bad_status, bad_doc = _http_json(
                    f"http://127.0.0.1:{port}/api/rank/dispatch",
                    method="POST",
                    body=b"{malformed-json",
                )
                self.assertEqual(bad_status, 400)
                self.assertEqual(bad_doc["error"], "INVALID_JSON")
            finally:
                server.shutdown()
                server.pipeline.close()
                server.server_close()
                thread.join(timeout=3)

    def test_policy_publish_propagates_config_hash_and_invalidates_downstream_caches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = ViaFerrataPipeline(db_path=Path(tmp) / "prop.sqlite")
            try:
                sample = json.loads((PROJECT_ROOT / "sample_data/dolomite_sector_candidates.json").read_text(encoding="utf-8"))
                first = pipe.dispatch_ranking(sample["climber"], sample["candidates"])
                self.assertEqual(pipe.safety_ranker.cache_size, 1)
                self.assertEqual(pipe.lightning_reranker.cache_size, 1)
                old_hash = first["config_hash"]

                active = pipe.policy_vault.get_active_policy()
                updated_payload = dict(active.payload)
                updated_payload["temperature"] = 2.0
                updated_payload["policy_tag"] = "dolomite-storm-tightened-v2"
                receipt = pipe.publish_policy(updated_payload, expected_version=active.version)

                self.assertEqual(
                    receipt.invalidated_modules,
                    ("cliff_rank_log", "cliff_safety_ranker", "lightning_win_rerank"),
                )
                self.assertNotEqual(receipt.snapshot.config_hash, old_hash)
                self.assertEqual(pipe.safety_ranker.cache_size, 0)
                self.assertEqual(pipe.lightning_reranker.cache_size, 0)
                self.assertEqual(pipe.rank_ledger.active_config_hash, receipt.snapshot.config_hash)

                second = pipe.dispatch_ranking(sample["climber"], sample["candidates"])
                self.assertEqual(second["policy_version"], 2)
                self.assertEqual(second["config_hash"], receipt.snapshot.config_hash)
                self.assertFalse(second["safety_ranking"]["cache_hit"])
                self.assertFalse(second["lightning_rerank"]["cache_hit"])
            finally:
                pipe.close()

    def test_unwritable_db_path_with_file_parent_falls_back_to_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            blocker = Path(tmp) / "regular_file_blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            unwritable_db = blocker / "nested.sqlite"

            pipe = ViaFerrataPipeline(db_path=unwritable_db)
            try:
                health = pipe.health_snapshot()
                self.assertEqual(health["storage_mode"], "memory_fallback")
                self.assertTrue(health["degraded"])
                self.assertIsNotNone(health["fallback_reason"])

                sample = json.loads((PROJECT_ROOT / "sample_data/dolomite_sector_candidates.json").read_text(encoding="utf-8"))
                res = pipe.dispatch_ranking(sample["climber"], sample["candidates"])
                self.assertEqual(res["storage_mode"], "memory_fallback")
                self.assertTrue(res["degraded"])
                self.assertTrue(pipe.rank_ledger.verify_chain().valid)
            finally:
                pipe.close()

    def test_http_stale_policy_publish_returns_409_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmp) / "conflict.sqlite"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                _, active_doc = _http_json(f"http://127.0.0.1:{port}/api/policy/active")
                payload = dict(active_doc["active"]["payload"])  # type: ignore[index]
                payload["temperature"] = 1.75
                ok_code, _ = _http_json(
                    f"http://127.0.0.1:{port}/api/policy/publish",
                    method="POST",
                    body=json.dumps({"payload": payload, "expected_version": 1}).encode("utf-8"),
                )
                self.assertEqual(ok_code, 200)

                stale_code, stale_doc = _http_json(
                    f"http://127.0.0.1:{port}/api/policy/publish",
                    method="POST",
                    body=json.dumps({"payload": payload, "expected_version": 1}).encode("utf-8"),
                )
                self.assertEqual(stale_code, 409)
                self.assertEqual(stale_doc["error"], "STALE_POLICY_VERSION")
            finally:
                server.shutdown()
                server.pipeline.close()
                server.server_close()
                thread.join(timeout=3)

    def test_http_ledger_export_and_offline_eval_endpoints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            server = create_server(host="127.0.0.1", port=0, db_path=str(Path(tmp) / "eval.sqlite"))
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                sample = json.loads((PROJECT_ROOT / "sample_data/dolomite_sector_candidates.json").read_text(encoding="utf-8"))
                _http_json(
                    f"http://127.0.0.1:{port}/api/rank/dispatch",
                    method="POST",
                    body=json.dumps({"climber": sample["climber"], "candidates": sample["candidates"]}).encode("utf-8"),
                )
                export_target = str(Path(tmp) / "api_export.json")
                ex_status, ex_doc = _http_json(
                    f"http://127.0.0.1:{port}/api/ledger/export",
                    method="POST",
                    body=json.dumps({"output_path": export_target}).encode("utf-8"),
                )
                self.assertEqual(ex_status, 200)
                self.assertEqual(ex_doc["entry_count"], 1)
                self.assertTrue(Path(export_target).is_file())

                bench = json.loads((PROJECT_ROOT / "sample_data/ferrata_eval_bench.json").read_text(encoding="utf-8"))
                ev_status, ev_doc = _http_json(
                    f"http://127.0.0.1:{port}/api/eval/run",
                    method="POST",
                    body=json.dumps(bench).encode("utf-8"),
                )
                self.assertEqual(ev_status, 200)
                self.assertEqual(ev_doc["valid_slice_count"], 2)
                self.assertEqual(ev_doc["empty_relevant_count"], 1)
                self.assertEqual(ev_doc["all_negative_count"], 1)
            finally:
                server.shutdown()
                server.pipeline.close()
                server.server_close()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()

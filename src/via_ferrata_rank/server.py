"""Stdlib ThreadingHTTPServer API for via_ferrata_rank."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .cliff_rank_log import ChainTamperError
from .climber_ctx_prep import ClimberValidationError
from .ferrata_policy_vault import StalePolicyVersionError
from .pipeline import ViaFerrataPipeline, extract_wind_payload

ROUTES_SPEC: list[dict[str, str]] = [
    {"method": "GET", "path": "/healthz", "summary": "Liveness, policy version, config_hash, and storage mode"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API route inventory"},
    {"method": "GET", "path": "/api/policy/active", "summary": "Active rock-type and storm-window policy snapshot"},
    {"method": "POST", "path": "/api/rank/dispatch", "summary": "Fine-rank, rock-type scatter, gust calibration, and storm-window rerank"},
    {"method": "POST", "path": "/api/gust/calibrate", "summary": "Unit-safe canyon gust tiers, cold-start tolerance, and evidence bundle"},
    {"method": "POST", "path": "/api/gust/bench", "summary": "Benchmark 10k rock-wall observation single-pass kernel vs baseline"},
    {"method": "POST", "path": "/api/gust/fuzz", "summary": "Adversarial unit/batch/affine equivalence fault-replay"},
    {"method": "POST", "path": "/api/gust/evidence/export", "summary": "Atomically export a gust evidence bundle JSON"},
    {"method": "POST", "path": "/api/gust/evidence/verify", "summary": "Verify gust evidence record and bundle hashes"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "Optimistic-locked policy publish with cache invalidation"},
    {"method": "POST", "path": "/api/policy/rollback", "summary": "Optimistic-locked policy rollback with cache invalidation"},
    {"method": "POST", "path": "/api/ledger/export", "summary": "Verify hash-chain ledger and export atomic JSON"},
    {"method": "POST", "path": "/api/eval/run", "summary": "Run offline NDCG@k / MRR / ILD / PR-AUC evaluation"},
]


class FerrataHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a shared ViaFerrataPipeline instance."""

    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], pipeline: ViaFerrataPipeline) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, FerrataRequestHandler)


class FerrataRequestHandler(BaseHTTPRequestHandler):
    """Handles JSON GET/POST requests for cliff route ranking and policy control."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValueError("INVALID_JSON: Content-Length header is required")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("INVALID_JSON: invalid Content-Length") from exc
        if length <= 0 or length > 5 * 1024 * 1024:
            raise ValueError("INVALID_JSON: body size out of bounds")
        raw_bytes = self.rfile.read(length)
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"INVALID_JSON: {exc}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("INVALID_JSON: request body must be a JSON object")
        return decoded

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        pipeline: ViaFerrataPipeline = self.server.pipeline  # type: ignore[attr-defined]
        if path == "/healthz":
            self._send_json(HTTPStatus.OK, pipeline.health_snapshot())
            return
        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": ROUTES_SPEC})
            return
        if path == "/api/policy/active":
            snap = pipeline.policy_vault.get_active_policy()
            self._send_json(
                HTTPStatus.OK,
                {"active": snap.to_dict(), "history": pipeline.policy_vault.list_history()},
            )
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        pipeline: ViaFerrataPipeline = self.server.pipeline  # type: ignore[attr-defined]
        try:
            body = self._read_json_body()
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_JSON", "message": str(exc)})
            return

        try:
            if path == "/api/rank/dispatch":
                if "climber" not in body or "candidates" not in body:
                    raise ClimberValidationError("INVALID_PARAMETERS", "Both 'climber' and 'candidates' are required")
                result = pipeline.dispatch_ranking(
                    body["climber"],
                    body["candidates"],
                    **extract_wind_payload(body),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/gust/calibrate":
                policy_override = body.get("policy")
                result = pipeline.calibrate_gust(
                    body,
                    policy=policy_override if isinstance(policy_override, dict) else None,
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/gust/bench":
                result = pipeline.run_gust_benchmark(
                    n=int(body.get("n", 10_000)),
                    rounds=int(body.get("rounds", 5)),
                    seed=int(body.get("seed", 20261208)),
                )
                self._send_json(HTTPStatus.OK, result)
                return

            if path == "/api/gust/fuzz":
                result = pipeline.run_gust_fuzz(
                    cases=int(body.get("cases", 2000)),
                    seed=int(body.get("seed", 20261208)),
                )
                status = HTTPStatus.OK if result.get("all_passed") else HTTPStatus.UNPROCESSABLE_ENTITY
                self._send_json(status, result)
                return

            if path == "/api/gust/evidence/export":
                evidence = body.get("evidence")
                if not isinstance(evidence, dict):
                    raise ValueError("'evidence' object is required")
                default_export = os.path.join(tempfile.gettempdir(), "canyon_gust_evidence.json")
                target_path = str(body.get("output_path") or default_export)
                receipt = pipeline.export_gust_evidence(evidence, target_path)
                self._send_json(HTTPStatus.OK, receipt)
                return

            if path == "/api/gust/evidence/verify":
                evidence = body.get("evidence")
                if not isinstance(evidence, dict):
                    raise ValueError("'evidence' object is required")
                verification = pipeline.verify_gust_evidence(evidence)
                self._send_json(
                    HTTPStatus.OK if verification.get("valid") else HTTPStatus.UNPROCESSABLE_ENTITY,
                    verification,
                )
                return

            if path == "/api/policy/publish":
                if "payload" not in body or "expected_version" not in body:
                    raise ValueError("Both 'payload' and 'expected_version' are required")
                receipt = pipeline.publish_policy(
                    new_payload=body["payload"],
                    expected_version=int(body["expected_version"]),
                    actor=str(body.get("actor", "http_api")),
                    note=str(body.get("note", "http policy publish")),
                )
                self._send_json(HTTPStatus.OK, receipt.to_dict())
                return

            if path == "/api/policy/rollback":
                if "target_version" not in body or "expected_version" not in body:
                    raise ValueError("Both 'target_version' and 'expected_version' are required")
                receipt = pipeline.rollback_policy(
                    target_version=int(body["target_version"]),
                    expected_version=int(body["expected_version"]),
                    actor=str(body.get("actor", "http_api")),
                    note=str(body.get("note", "http policy rollback")),
                )
                self._send_json(HTTPStatus.OK, receipt.to_dict())
                return

            if path == "/api/ledger/export":
                default_export = os.path.join(tempfile.gettempdir(), "via_ferrata_ledger_export.json")
                target_path = str(body.get("output_path") or default_export)
                receipt = pipeline.export_ledger(target_path)
                self._send_json(HTTPStatus.OK, receipt)
                return

            if path == "/api/eval/run":
                if "slices" not in body or not isinstance(body["slices"], list):
                    raise ValueError("'slices' list is required")
                k_val = int(body.get("k", 5))
                report = pipeline.evaluate_offline(body["slices"], k=k_val)
                self._send_json(HTTPStatus.OK, report)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})
        except ClimberValidationError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": exc.code, "message": exc.message})
        except StalePolicyVersionError as exc:
            self._send_json(
                HTTPStatus.CONFLICT,
                {
                    "error": exc.code,
                    "expected_version": exc.expected_version,
                    "actual_version": exc.actual_version,
                    "message": str(exc),
                },
            )
        except ChainTamperError as exc:
            self._send_json(
                HTTPStatus.UNPROCESSABLE_ENTITY,
                {"error": exc.code, "broken_seq": exc.seq, "message": exc.reason},
            )
        except (ValueError, TypeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_PARAMETERS", "message": str(exc)})


def create_server(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | None = None,
) -> FerrataHTTPServer:
    pipeline = ViaFerrataPipeline(db_path=db_path)
    return FerrataHTTPServer((host, port), pipeline)


def main() -> None:
    parser = argparse.ArgumentParser(description="via_ferrata_rank HTTP server")
    parser.add_argument("--host", default=os.environ.get("FERRATA_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("FERRATA_HTTP_PORT", "8000")))
    parser.add_argument("--db", default=None)
    args = parser.parse_args()

    srv = create_server(host=args.host, port=args.port, db_path=args.db)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.pipeline.close()
        srv.server_close()


if __name__ == "__main__":
    main()

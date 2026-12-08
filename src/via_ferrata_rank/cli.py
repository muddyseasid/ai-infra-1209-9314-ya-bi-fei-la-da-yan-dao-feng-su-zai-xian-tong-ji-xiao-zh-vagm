"""CLI entrypoint for via_ferrata_rank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .climber_ctx_prep import ClimberValidationError
from .ferrata_policy_vault import StalePolicyVersionError
from .pipeline import PROJECT_ROOT, ViaFerrataPipeline, extract_wind_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="via-ferrata-rank",
        description="Via ferrata cliff route fine-ranking, rocktype scatter, and lightning window reranker",
    )
    parser.add_argument("--db", default=None, help="Override SQLite WAL vault path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal Dolomite sector ranking scenario")
    sub.add_parser("run", help="Alias for demo: run the standard canyon/dolomite scenario")
    sub.add_parser("degraded", help="Run degraded storm & zero-variance telemetry scenario")

    rank_p = sub.add_parser("rank", help="Rank candidates from a JSON file")
    rank_p.add_argument("--input", required=True, help="JSON file with climber and candidates")

    gust_p = sub.add_parser(
        "gust",
        help="Canyon gust calibration: unit/batch-safe wind tiers, cold-start tolerance, evidence",
    )
    gust_p.add_argument("--input", default=None, help="Gust scenario JSON (candidates + wind_reports/wind_batches)")
    gust_p.add_argument("--selftest", action="store_true", help="Run the deterministic unit/batch/affine self-check")
    gust_p.add_argument(
        "--evidence-out",
        "--output",
        "--evidence-output",
        dest="evidence_out",
        default=None,
        help="Atomically write the evidence bundle JSON to this path",
    )
    gust_p.add_argument("--verify-evidence", default=None, help="Verify a previously exported evidence JSON file")
    gust_p.add_argument("--cases", type=int, default=320, help="Self-test/fuzz case count")

    bench_p = sub.add_parser("bench", help="Benchmark 10k rock-wall observation single-pass kernel vs baseline")
    bench_p.add_argument("--count", type=int, default=10_000, help="Number of observations (default 10000)")
    bench_p.add_argument("--rounds", type=int, default=5, help="Timing rounds per kernel")
    bench_p.add_argument("--seed", type=int, default=20261208)
    bench_p.add_argument("--target-speedup", type=float, default=1.3, help="Required speedup (1.3 == 30%% faster)")

    fuzz_p = sub.add_parser(
        "fuzz",
        aliases=["fault-replay"],
        help="Adversarial equivalence/fault-replay for gust calibration invariants",
    )
    fuzz_p.add_argument("--cases", type=int, default=2000)
    fuzz_p.add_argument("--seed", type=int, default=20261208)

    policy_p = sub.add_parser("policy", help="Show or publish policy")
    policy_p.add_argument("--action", choices=("active", "history", "publish", "rollback"), default="active")
    policy_p.add_argument("--payload-file", default=None, help="JSON file with new policy payload")
    policy_p.add_argument("--expected-version", type=int, default=1)
    policy_p.add_argument("--target-version", type=int, default=1)

    ledger_p = sub.add_parser("ledger", help="Verify or export hash-chained ledger")
    ledger_p.add_argument("--export", default=None, help="Output JSON path for atomic export")

    eval_p = sub.add_parser("eval", help="Run offline NDCG/MRR/ILD evaluation benchmark")
    eval_p.add_argument(
        "--input",
        default=str(PROJECT_ROOT / "sample_data/ferrata_eval_bench.json"),
        help="Evaluation benchmark JSON path",
    )
    eval_p.add_argument("--k", type=int, default=5)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    pipeline = ViaFerrataPipeline(db_path=args.db)
    exit_code = 0
    try:
        if args.command in ("demo", "run"):
            result = pipeline.run_sample_scenario("sample_data/dolomite_sector_candidates.json")
        elif args.command == "degraded":
            result = pipeline.run_sample_scenario("sample_data/degraded_storm_candidates.json")
        elif args.command == "rank":
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
            wind_kwargs = extract_wind_payload(data)
            result = pipeline.dispatch_ranking(
                data["climber"],
                data["candidates"],
                **wind_kwargs,
            )
        elif args.command == "gust":
            if args.verify_evidence:
                doc = json.loads(Path(args.verify_evidence).read_text(encoding="utf-8"))
                result = pipeline.verify_gust_evidence(doc)
                if not result.get("valid"):
                    exit_code = 1
            elif args.selftest:
                result = pipeline.run_gust_fuzz(cases=max(64, int(args.cases)))
                if not result.get("all_passed"):
                    exit_code = 1
            elif args.input:
                data = json.loads(Path(args.input).read_text(encoding="utf-8"))
                result = pipeline.calibrate_gust(data)
                if args.evidence_out:
                    receipt = pipeline.export_gust_evidence(result["evidence"], args.evidence_out)
                    result["evidence_export_receipt"] = receipt
            else:
                # Default probe: deterministic unit/batch/affine self-check.
                result = pipeline.run_gust_fuzz(cases=max(64, int(args.cases)))
                if not result.get("all_passed"):
                    exit_code = 1
        elif args.command == "bench":
            result = pipeline.run_gust_benchmark(
                n=int(args.count),
                rounds=int(args.rounds),
                seed=int(args.seed),
                target_speedup=float(args.target_speedup),
            )
        elif args.command in ("fuzz", "fault-replay"):
            result = pipeline.run_gust_fuzz(cases=int(args.cases), seed=int(args.seed))
            if not result.get("all_passed"):
                exit_code = 1
        elif args.command == "policy":
            if args.action == "active":
                result = pipeline.policy_vault.get_active_policy().to_dict()
            elif args.action == "history":
                result = {"history": pipeline.policy_vault.list_history()}
            elif args.action == "publish":
                if not args.payload_file:
                    raise ValueError("--payload-file is required for policy publish")
                payload = json.loads(Path(args.payload_file).read_text(encoding="utf-8"))
                result = pipeline.publish_policy(payload, expected_version=args.expected_version).to_dict()
            else:
                result = pipeline.rollback_policy(
                    target_version=args.target_version,
                    expected_version=args.expected_version,
                ).to_dict()
        elif args.command == "ledger":
            if args.export:
                result = pipeline.export_ledger(args.export)
            else:
                result = pipeline.rank_ledger.verify_chain().to_dict()
        elif args.command == "eval":
            bench = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = pipeline.evaluate_offline(bench["slices"], k=int(bench.get("k", args.k)))
        else:
            parser.error(f"Unknown command: {args.command}")
            return 2
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return exit_code
    except (ClimberValidationError, StalePolicyVersionError, ValueError, OSError, json.JSONDecodeError) as exc:
        err = {"error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())

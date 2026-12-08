"""CLI entrypoint for via_ferrata_rank."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from .climber_ctx_prep import ClimberValidationError
from .ferrata_policy_vault import StalePolicyVersionError
from .pipeline import PROJECT_ROOT, ViaFerrataPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="via-ferrata-rank",
        description="Via ferrata cliff route fine-ranking, rocktype scatter, and lightning window reranker",
    )
    parser.add_argument("--db", default=None, help="Override SQLite WAL vault path")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run normal Dolomite sector ranking scenario")
    sub.add_parser("degraded", help="Run degraded storm & zero-variance telemetry scenario")

    rank_p = sub.add_parser("rank", help="Rank candidates from a JSON file")
    rank_p.add_argument("--input", required=True, help="JSON file with climber and candidates")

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
    try:
        if args.command == "demo":
            result = pipeline.run_sample_scenario("sample_data/dolomite_sector_candidates.json")
        elif args.command == "degraded":
            result = pipeline.run_sample_scenario("sample_data/degraded_storm_candidates.json")
        elif args.command == "rank":
            data = json.loads(Path(args.input).read_text(encoding="utf-8"))
            result = pipeline.dispatch_ranking(data["climber"], data["candidates"])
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
        return 0
    except (ClimberValidationError, StalePolicyVersionError, ValueError, OSError, json.JSONDecodeError) as exc:
        err = {"error": getattr(exc, "code", type(exc).__name__), "message": str(exc)}
        print(json.dumps(err, ensure_ascii=False), file=sys.stderr)
        return 1
    finally:
        pipeline.close()


if __name__ == "__main__":
    raise SystemExit(main())

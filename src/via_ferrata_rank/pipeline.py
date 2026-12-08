"""End-to-end orchestration DAG for via_ferrata_rank across M1-M8."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .anchor_welford_norm import AnchorWelfordNormService
from .cliff_rank_log import CliffRankLogService
from .cliff_safety_ranker import CliffSafetyRankerService
from .climber_ctx_prep import ClimberCtxPrepService
from .ferrata_db import FerrataVaultStorage
from .ferrata_ndcg_eval import FerrataNdcgEvalService
from .ferrata_policy_vault import FerrataPolicyVaultService, PolicyPublishReceipt
from .lightning_win_rerank import LightningWinRerankService
from .rocktype_div_mix import RocktypeDivMixService

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_path(env_name: str, rel_path: str) -> Path:
    raw = os.environ.get(env_name)
    if raw:
        return Path(raw)
    cwd_candidate = Path.cwd() / rel_path
    if cwd_candidate.exists():
        return cwd_candidate
    return PROJECT_ROOT / rel_path


class ViaFerrataPipeline:
    """Coordinates climber intake, Welford norm, safety ranking, diversity mix, and storm rerank."""

    def __init__(
        self,
        *,
        db_path: str | Path | None = None,
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        self.policy_file = Path(policy_path) if policy_path else _default_path("FERRATA_POLICY_FILE", "configs/ferrata_policy.json")
        self.seed_file = Path(seed_path) if seed_path else _default_path("FERRATA_SEED_FILE", "configs/ferrata_seed.json")

        self.storage = FerrataVaultStorage(db_path=db_path)
        self.policy_vault = FerrataPolicyVaultService(
            storage=self.storage,
            seed_policy_path=self.policy_file,
        )
        self.ctx_prep = ClimberCtxPrepService()
        self.anchor_norm = AnchorWelfordNormService()
        self.safety_ranker = CliffSafetyRankerService()
        self.diversity_mixer = RocktypeDivMixService()
        self.lightning_reranker = LightningWinRerankService()
        self.rank_ledger = CliffRankLogService(storage=self.storage)
        self.eval_suite = FerrataNdcgEvalService()

        # Wire policy cache invalidation listeners to M3, M5, and M7
        self.policy_vault.register_cache_listener("cliff_safety_ranker", self.safety_ranker.invalidate_cache)
        self.policy_vault.register_cache_listener("lightning_win_rerank", self.lightning_reranker.invalidate_cache)
        self.policy_vault.register_cache_listener("cliff_rank_log", self.rank_ledger.invalidate_cache)

        self._seed_cfg: dict[str, Any] = {}
        if self.seed_file.is_file():
            self._seed_cfg = json.loads(self.seed_file.read_text(encoding="utf-8"))

    def health_snapshot(self) -> dict[str, Any]:
        snap = self.policy_vault.get_active_policy()
        chain = self.rank_ledger.verify_chain()
        return {
            "status": "degraded" if snap.degraded else "ok",
            "service": "via_ferrata_rank",
            "policy_version": snap.version,
            "config_hash": snap.config_hash,
            "storage_mode": snap.storage_mode,
            "degraded": snap.degraded,
            "fallback_reason": snap.fallback_reason,
            "ledger_entries": chain.entry_count,
            "ledger_valid": chain.valid,
            "cache_state": {
                "ranker_cache_size": self.safety_ranker.cache_size,
                "ranker_invalidations": self.safety_ranker.invalidation_count,
                "reranker_cache_size": self.lightning_reranker.cache_size,
                "reranker_invalidations": self.lightning_reranker.invalidation_count,
                "ledger_invalidations": self.rank_ledger.invalidation_count,
            },
        }

    def dispatch_ranking(
        self,
        raw_climber: Mapping[str, Any],
        raw_candidates: Sequence[Mapping[str, Any]],
        *,
        record_ledger: bool = True,
    ) -> dict[str, Any]:
        active = self.policy_vault.get_active_policy()
        policy_payload = active.payload

        # M1: Climber profile & route candidate intake
        ctx = self.ctx_prep.prepare(dict(raw_climber), [dict(c) for c in raw_candidates])

        # M2: Welford one-pass standardization (locked baseline when provided by policy)
        locked_baseline = policy_payload.get("baseline_feature_stats")
        norm_report = self.anchor_norm.standardize_candidates(
            ctx.candidates,
            locked_baseline=locked_baseline,
        )

        # M3: Batch-invariant safety fine ranking & shifted Softmax
        feature_weights = self._seed_cfg.get("feature_weights")
        safety_result = self.safety_ranker.rank_candidates(
            candidates=ctx.candidates,
            normalized_map=norm_report.normalized_routes,
            policy=policy_payload,
            config_hash=active.config_hash,
            feature_weights=feature_weights,
        )

        # M4: Rock-type quota conservation & sliding-window diversity scatter
        mix_result = self.diversity_mixer.scatter_routes(
            ranked_routes=safety_result.ranked_routes,
            policy=policy_payload,
            target_slots=ctx.climber.top_k,
        )

        # M5: Half-open [start, end) thunderstorm exclusion & freshness rerank
        rerank_result = self.lightning_reranker.rerank(
            slotted_routes=mix_result.slotted_routes,
            query_utc=ctx.climber.query_utc,
            policy=policy_payload,
            config_hash=active.config_hash,
        )

        dispatched_ids = [r.route_id for r in rerank_result.dispatched_routes]
        excluded_ids = [r.route_id for r in rerank_result.excluded_routes]
        blocked_ids = [r.route_id for r in safety_result.blocked_routes]

        ledger_entry = None
        if record_ledger:
            ledger_entry = self.rank_ledger.append_dispatch_record(
                climber_id=ctx.climber.climber_id,
                config_hash=active.config_hash,
                dispatched_ids=dispatched_ids,
                excluded_ids=excluded_ids,
                blocked_ids=blocked_ids,
                metadata={
                    "policy_version": active.version,
                    "storage_mode": active.storage_mode,
                    "zero_variance_features": list(norm_report.zero_variance_features),
                },
            )

        return {
            "policy_version": active.version,
            "config_hash": active.config_hash,
            "storage_mode": active.storage_mode,
            "degraded": active.degraded,
            "climber": {
                "climber_id": ctx.climber.climber_id,
                "max_grade": ctx.climber.max_grade,
                "lanyard_class": ctx.climber.lanyard_class,
                "lanyard_within_band": ctx.climber.lanyard_within_band,
                "query_utc": ctx.climber.query_utc,
                "top_k": ctx.climber.top_k,
                "warnings": list(ctx.climber.warnings),
            },
            "intake_summary": {
                "accepted_count": len(ctx.candidates),
                "rejected_count": len(ctx.rejected_candidates),
                "deduplicated_count": ctx.deduplicated_count,
                "rejected_candidates": list(ctx.rejected_candidates),
            },
            "welford_diagnostics": norm_report.to_summary_dict(),
            "safety_ranking": {
                "cache_hit": safety_result.cache_hit,
                "logsumexp": round(safety_result.logsumexp, 8),
                "blocked_routes": [r.to_dict() for r in safety_result.blocked_routes],
            },
            "diversity_mix": {
                "target_slots": mix_result.target_slots,
                "allocated_quotas": mix_result.allocated_quotas,
                "realized_counts": mix_result.realized_counts,
                "max_consecutive_observed": mix_result.max_consecutive_observed,
            },
            "lightning_rerank": {
                "cache_hit": rerank_result.cache_hit,
                "dispatched_routes": [r.to_dict() for r in rerank_result.dispatched_routes],
                "excluded_routes": [r.to_dict() for r in rerank_result.excluded_routes],
            },
            "ledger_entry": ledger_entry.to_dict() if ledger_entry else None,
        }

    def publish_policy(
        self,
        new_payload: Mapping[str, Any],
        expected_version: int,
        actor: str = "safety_officer",
        note: str = "policy update",
    ) -> PolicyPublishReceipt:
        return self.policy_vault.publish_policy(
            new_payload=new_payload,
            expected_version=expected_version,
            actor=actor,
            note=note,
        )

    def rollback_policy(
        self,
        target_version: int,
        expected_version: int,
        actor: str = "safety_officer",
        note: str = "policy rollback",
    ) -> PolicyPublishReceipt:
        return self.policy_vault.rollback_policy(
            target_version=target_version,
            expected_version=expected_version,
            actor=actor,
            note=note,
        )

    def export_ledger(self, output_path: str | Path) -> dict[str, Any]:
        receipt = self.rank_ledger.export_atomic_json(output_path)
        return receipt.to_dict()

    def evaluate_offline(self, slices: Sequence[Mapping[str, Any]], k: int = 5) -> dict[str, Any]:
        report = self.eval_suite.evaluate_batch(slices, k=k)
        return report.to_dict()

    def run_sample_scenario(self, sample_rel_path: str) -> dict[str, Any]:
        sample_file = _default_path("FERRATA_SAMPLE_FILE", sample_rel_path)
        payload = json.loads(sample_file.read_text(encoding="utf-8"))
        return self.dispatch_ranking(payload["climber"], payload["candidates"])

    def close(self) -> None:
        self.storage.close()

"""Unit tests for M8 ferrata_ndcg_eval."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from via_ferrata_rank.ferrata_ndcg_eval import (
    EvalRankedItem,
    EvalSliceInput,
    FerrataNdcgEvalService,
)


class TestFerrataNdcgEval(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = FerrataNdcgEvalService()

    def test_ideal_ranking_achieves_ndcg_and_mrr_one(self) -> None:
        sl = EvalSliceInput(
            slice_id="IDEAL",
            ranked_items=(
                EvalRankedItem("R1", "limestone", "K3", 3.0, 0.95),
                EvalRankedItem("R2", "granite", "K4", 2.0, 0.80),
                EvalRankedItem("R3", "sandstone", "K2", 1.0, 0.60),
                EvalRankedItem("R4", "limestone", "K5", 0.0, 0.20),
            ),
            total_relevant_in_pool=3,
        )
        res = self.svc.evaluate_slice(sl, k=4)
        self.assertEqual(res.status, "OK")
        self.assertAlmostEqual(res.ndcg_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(res.mrr or 0.0, 1.0, places=6)
        self.assertAlmostEqual(res.recall_at_k or 0.0, 1.0, places=6)
        self.assertAlmostEqual(res.pr_auc or 0.0, 1.0, places=6)

    def test_empty_and_all_negative_slices_isolated_without_zero_division(self) -> None:
        empty_rel = EvalSliceInput(
            slice_id="EMPTY-REL",
            ranked_items=(
                EvalRankedItem("X1", "limestone", "K4", 0.0, 0.7),
                EvalRankedItem("X2", "granite", "K3", 0.0, 0.4),
            ),
            total_relevant_in_pool=0,
            all_negative=False,
        )
        all_neg = EvalSliceInput(
            slice_id="ALL-NEG",
            ranked_items=(
                EvalRankedItem("N1", "sandstone", "K2", 0.0, 0.3),
                EvalRankedItem("N2", "limestone", "K5", 0.0, 0.1),
            ),
            total_relevant_in_pool=0,
            all_negative=True,
        )
        empty_cands = EvalSliceInput(
            slice_id="EMPTY-CAND",
            ranked_items=(),
            total_relevant_in_pool=0,
        )
        report = self.svc.evaluate_batch([empty_rel, all_neg, empty_cands], k=5)
        self.assertEqual(report.valid_slice_count, 0)
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.all_negative_count, 1)
        self.assertEqual(report.empty_candidate_count, 1)
        self.assertIsNone(report.mean_ndcg_at_k)
        self.assertIsNone(report.mean_mrr)
        self.assertIsNone(report.mean_pr_auc)

    def test_valid_slice_macro_average_excludes_empty_slices(self) -> None:
        valid = EvalSliceInput(
            slice_id="VALID",
            ranked_items=(
                EvalRankedItem("R1", "limestone", "K3", 2.0, 0.9),
                EvalRankedItem("R2", "granite", "K4", 0.0, 0.2),
            ),
            total_relevant_in_pool=1,
        )
        empty_rel = EvalSliceInput(
            slice_id="EMPTY",
            ranked_items=(EvalRankedItem("R3", "sandstone", "K2", 0.0, 0.4),),
            total_relevant_in_pool=0,
        )
        report = self.svc.evaluate_batch([valid, empty_rel], k=2)
        self.assertEqual(report.valid_slice_count, 1)
        self.assertAlmostEqual(report.mean_ndcg_at_k or 0.0, 1.0, places=6)

    def test_ild_distinguishes_diverse_slate_from_homogeneous_slate(self) -> None:
        diverse = EvalSliceInput(
            slice_id="DIV",
            ranked_items=(
                EvalRankedItem("A", "limestone", "K2", 1.0, 0.9),
                EvalRankedItem("B", "granite", "K4", 1.0, 0.8),
                EvalRankedItem("C", "sandstone", "K3", 1.0, 0.7),
            ),
            total_relevant_in_pool=3,
        )
        homogeneous = EvalSliceInput(
            slice_id="HOMO",
            ranked_items=(
                EvalRankedItem("A", "limestone", "K3", 1.0, 0.9),
                EvalRankedItem("B", "limestone", "K3", 1.0, 0.8),
                EvalRankedItem("C", "limestone", "K3", 1.0, 0.7),
            ),
            total_relevant_in_pool=3,
        )
        res_div = self.svc.evaluate_slice(diverse, k=3)
        res_homo = self.svc.evaluate_slice(homogeneous, k=3)
        self.assertGreater(res_div.ild_at_k, res_homo.ild_at_k)
        self.assertEqual(res_homo.ild_at_k, 0.0)

    def test_sample_eval_bench_runs_cleanly(self) -> None:
        bench_path = Path(__file__).resolve().parents[1] / "sample_data" / "ferrata_eval_bench.json"
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        report = self.svc.evaluate_batch(bench["slices"], k=int(bench["k"]))
        self.assertEqual(report.total_slices, 4)
        self.assertEqual(report.valid_slice_count, 2)
        self.assertEqual(report.empty_relevant_count, 1)
        self.assertEqual(report.all_negative_count, 1)
        self.assertGreater(report.mean_ndcg_at_k or 0.0, 0.8)

    def test_invalid_k_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            self.svc.evaluate_batch([], k=0)


if __name__ == "__main__":
    unittest.main()

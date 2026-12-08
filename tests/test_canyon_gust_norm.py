"""Acceptance tests for the canyon gust enhancement (峡谷阵风增强).

Locks the narrative invariants:
* m/s vs km/h reporting and arbitrary batch arrival yield the same 风速档,
  safety score and recommendation order;
* global translation / proportional scaling leave the unbiased variance
  estimator correct and variance-based ranks stable;
* 10k rock-wall observations run through the optimized single-pass kernel at
  >= 30% less time than the materialized baseline with O(1) auxiliary state;
* the system computes bounded cold-start tolerance for sparse-climb overhang
  lines without relaxing the hard safety ceiling;
* every decision is bundled into a hash-verifiable credential that is also
  committed to the SHA-256 audit ledger.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from via_ferrata_rank.canyon_gust_norm import (
    DEFAULT_WIND_POLICY,
    CanyonGustCalibrationService,
    WindGustAccumulator,
    affine_standardize,
    classify_wind_tier,
    generate_observation_rows,
    normalize_wind_speed,
    process_rockwall_observations,
    process_rockwall_observations_naive,
    reduce_wind_batches,
    unbiased_variance,
)
from via_ferrata_rank.pipeline import ViaFerrataPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLIMBER = {
    "climber_id": "GUIDE-GUST-TEST",
    "max_grade": "K4",
    "weight_kg": 76.0,
    "lanyard_class": "standard_40_120",
    "query_utc": "2026-07-19T10:00:00Z",
    "top_k": 6,
}

# Clean m/s <-> km/h pairs on tier edges and interior values.
UNIT_PAIRS = [
    (0.0, "m/s", 0.0, "km/h"),
    (5.0, "m/s", 18.0, "km/h"),
    (8.0, "m/s", 28.8, "km/h"),
    (10.0, "m/s", 36.0, "km/h"),
    (12.5, "m/s", 45.0, "km/h"),
    (15.0, "m/s", 54.0, "km/h"),
    (17.0, "m/s", 61.2, "km/h"),
    (20.0, "m/s", 72.0, "km/h"),
    (26.0, "m/s", 93.6, "km/h"),
]


def _raw_route(
    route_id: str,
    *,
    sector: str = "canyon_west",
    overhang: float = 0.25,
    climbs: int = 6,
    base_logit: float = 3.2,
) -> dict:
    return {
        "route_id": route_id,
        "sector_name": sector,
        "rock_type": "limestone",
        "grade": "K3",
        "anchor_pullout_kn": 26.0,
        "vertical_exposure_m": 180.0,
        "cable_tension_kn": 11.5,
        "overhang_ratio": overhang,
        "step_spacing_cm": 32.0,
        "base_logit": base_logit,
        "telemetry_age_min": 10.0,
        "nearest_storm_km": 30.0,
        "climb_count": climbs,
        "route_window_utc": ["2026-07-19T09:30:00Z", "2026-07-19T11:20:00Z"],
    }


def _gust_scenario():
    routes = [
        _raw_route("R-RARE-OH", overhang=0.62, climbs=0, base_logit=3.9),
        _raw_route("R-NEW-LOW", overhang=0.10, climbs=0, base_logit=3.1),
        _raw_route("R-WARM-OH", overhang=0.48, climbs=15, base_logit=4.0),
        _raw_route("R-CALM", sector="canyon_east", overhang=0.20, climbs=9, base_logit=2.8),
    ]
    ms_reports = [
        {"route_id": "R-RARE-OH", "wind_speed": 17.0, "wind_unit": "m/s"},
        {"route_id": "R-NEW-LOW", "wind_speed": 17.0, "wind_unit": "m/s"},
        {"route_id": "R-WARM-OH", "wind_speed": 17.0, "wind_unit": "m/s"},
        {"route_id": "R-CALM", "wind_speed": 8.0, "wind_unit": "m/s"},
    ]
    kmh_reports = [
        {"route_id": "R-RARE-OH", "wind_speed": 61.2, "wind_unit": "km/h"},
        {"route_id": "R-NEW-LOW", "wind_speed": 61.2, "wind_unit": "km/h"},
        {"route_id": "R-WARM-OH", "wind_speed": 61.2, "wind_unit": "km/h"},
        {"route_id": "R-CALM", "wind_speed": 28.8, "wind_unit": "km/h"},
    ]
    batches = [
        [ms_reports[0], ms_reports[1]],
        [ms_reports[2]],
        [ms_reports[3]],
    ]
    return routes, ms_reports, kmh_reports, batches


class TestWindUnitAndTierEquivalence(unittest.TestCase):
    def test_mps_and_kmh_pairs_canonicalize_identically(self) -> None:
        for ms_value, ms_unit, kmh_value, kmh_unit in UNIT_PAIRS:
            with self.subTest(pair=(ms_value, kmh_value)):
                as_ms = normalize_wind_speed(ms_value, ms_unit)
                as_kmh = normalize_wind_speed(kmh_value, kmh_unit)
                self.assertEqual(as_ms, as_kmh)
                self.assertEqual(
                    classify_wind_tier(as_ms).code,
                    classify_wind_tier(as_kmh).code,
                )

    def test_unit_aliases_and_knots_accepted(self) -> None:
        self.assertEqual(normalize_wind_speed(10, "m/s"), normalize_wind_speed(36, "km/h"))
        self.assertEqual(normalize_wind_speed("10", "MPS"), 10.0)  # type: ignore[arg-type]
        self.assertAlmostEqual(normalize_wind_speed(1, "kt"), 0.514444, places=5)
        with self.assertRaises(Exception):
            normalize_wind_speed(10, "beaufort")
        with self.assertRaises(Exception):
            normalize_wind_speed(-3, "m/s")

    def test_tier_edges_are_half_open(self) -> None:
        # 10 m/s == 36 km/h is the lower edge of W2 [10, 15)
        self.assertEqual(classify_wind_tier(10.0).code, "W2")
        self.assertEqual(classify_wind_tier(10.0).ordinal, 2)
        # 15 m/s == 54 km/h is the lower edge of W3 [15, 20)
        self.assertEqual(classify_wind_tier(15.0).code, "W3")
        self.assertEqual(normalize_wind_speed(54, "km/h"), 15.0)
        self.assertEqual(classify_wind_tier(normalize_wind_speed(54, "km/h")).code, "W3")
        # Just below an edge stays in the lower tier.
        self.assertEqual(classify_wind_tier(9.999999).code, "W1")
        self.assertEqual(classify_wind_tier(30.0).code, "W5")


class TestBatchArrivalConsistency(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CanyonGustCalibrationService()
        self.routes, self.ms_reports, self.kmh_reports, self.batches = _gust_scenario()

    def test_flat_mps_flat_kmh_and_batches_produce_identical_calibration(self) -> None:
        rep_ms = self.svc.calibrate(
            self.routes, policy=DEFAULT_WIND_POLICY, config_hash="eq", wind_reports=self.ms_reports
        )
        rep_kmh = self.svc.calibrate(
            self.routes, policy=DEFAULT_WIND_POLICY, config_hash="eq", wind_reports=self.kmh_reports
        )
        rep_batch = self.svc.calibrate(
            self.routes, policy=DEFAULT_WIND_POLICY, config_hash="eq", wind_batches=self.batches
        )
        ms_by_id = {c.route_id: c for c in rep_ms.routes}
        for other, label in ((rep_kmh, "kmh"), (rep_batch, "batches")):
            for cal in other.routes:
                base = ms_by_id[cal.route_id]
                self.assertEqual(cal.tier_code, base.tier_code, msg=f"{label} tier drift {cal.route_id}")
                self.assertEqual(cal.gate.reason_code, base.gate.reason_code, msg=f"{label} gate drift")
                self.assertEqual(cal.gate.decision, base.gate.decision, msg=f"{label} decision drift")
                self.assertAlmostEqual(cal.score_term, base.score_term, places=12, msg=f"{label} score drift")
                self.assertAlmostEqual(cal.peak_ms, base.peak_ms, places=9, msg=f"{label} peak drift")

    def test_random_batch_splits_and_unit_mixing_are_order_invariant(self) -> None:
        import random

        rnd = random.Random(20261208)
        base_scores = {r["route_id"]: r["base_logit"] for r in self.routes}
        reference = self.svc.calibrate(
            self.routes, policy=DEFAULT_WIND_POLICY, config_hash="rand", wind_reports=self.ms_reports
        )
        ref_order, ref_blocked = self.svc.recommendation_order(reference, base_scores)
        for trial in range(20):
            shuffled = list(self.ms_reports)
            rnd.shuffle(shuffled)
            cuts = sorted(rnd.sample(range(1, len(shuffled)), k=rnd.randint(1, 2)))
            batches: list[list[dict]] = []
            start = 0
            for cut in cuts + [len(shuffled)]:
                batches.append(shuffled[start:cut])
                start = cut
            # Flip units on half the reports to the paired km/h spelling.
            mixed_batches = []
            for batch in batches:
                mixed = []
                for rep in batch:
                    if rnd.random() < 0.5:
                        mixed.append(
                            {**rep, "wind_speed": rep["wind_speed"] * 3.6, "wind_unit": "km/h"}
                        )
                    else:
                        mixed.append(dict(rep))
                mixed_batches.append(mixed)
            rep = self.svc.calibrate(
                self.routes, policy=DEFAULT_WIND_POLICY, config_hash="rand", wind_batches=mixed_batches
            )
            order, blocked = self.svc.recommendation_order(rep, base_scores)
            self.assertEqual((order, blocked), (ref_order, ref_blocked), msg=f"trial {trial} order drift")

    def test_accumulator_merge_matches_sequential_welford(self) -> None:
        import random

        rnd = random.Random(7)
        values = [rnd.uniform(0.0, 30.0) for _ in range(500)]
        sequential = WindGustAccumulator()
        for x in values:
            sequential.update_value(x)
        split = 250
        left = WindGustAccumulator()
        right = WindGustAccumulator()
        for x in values[:split]:
            left.update_value(x)
        for x in values[split:]:
            right.update_value(x)
        merged = WindGustAccumulator.merge_all([left, right])
        s_seq = sequential.snapshot()
        s_merge = merged.snapshot()
        self.assertEqual(s_seq.count, s_merge.count)
        self.assertAlmostEqual(s_seq.mean_ms, s_merge.mean_ms, places=12)
        self.assertAlmostEqual(s_seq.variance_unbiased, s_merge.variance_unbiased, places=9)
        self.assertEqual(s_seq.peak_ms, s_merge.peak_ms)

        batch_summary = reduce_wind_batches(
            [[{"wind_speed": x, "wind_unit": "m/s"}] for x in values]
        )
        self.assertEqual(batch_summary.count, 500)
        # Merging 500 singleton batches accumulates ~1e-9 relative FP rounding;
        # tier/score/order are peak-driven and remain exact (covered above).
        self.assertAlmostEqual(
            batch_summary.variance_unbiased, s_seq.variance_unbiased, delta=1e-5 * s_seq.variance_unbiased
        )


class TestAffineVarianceAndRankStability(unittest.TestCase):
    def test_unbiased_variance_translation_and_scaling(self) -> None:
        values = [2.0 + 0.37 * i + 0.01 * (i % 5) for i in range(200)]
        base_var = unbiased_variance(values)
        self.assertGreater(base_var, 0.0)

        shifted = [x + 1.0e5 for x in values]
        self.assertAlmostEqual(unbiased_variance(shifted), base_var, delta=1e-6 * base_var + 1e-9)

        scale = 2.5
        scaled = [scale * x for x in values]
        self.assertAlmostEqual(unbiased_variance(scaled), scale * scale * base_var, delta=1e-6 * base_var)

        affine = [3.0 * x - 7.0e4 for x in values]
        self.assertAlmostEqual(unbiased_variance(affine), 9.0 * base_var, delta=1e-5 * base_var)

    def test_standardized_values_affine_invariant_for_positive_scale(self) -> None:
        values = [3.0 + 0.2 * i for i in range(60)]
        z_base = affine_standardize(values)
        for a, b in ((1.0, 1000.0), (4.0, -5000.0), (0.5, 0.0)):
            transformed = [a * x + b for x in values]
            z_t = affine_standardize(transformed)
            for z0, z1 in zip(z_base, z_t):
                self.assertAlmostEqual(z0, z1, places=7, msg=f"affine a={a},b={b} z drift")

    def test_variance_rank_does_not_drift_under_global_affine(self) -> None:
        import random

        rnd = random.Random(11)
        series_by_route = {
            f"R{i}": [rnd.uniform(2.0, 28.0) for _ in range(80)] for i in range(12)
        }
        rank_before = sorted(series_by_route, key=lambda rid: (-unbiased_variance(series_by_route[rid]), rid))
        for a, b in ((1.0, 1.0e5), (3.0, 0.0), (0.25, -1.0e4)):
            transformed = {rid: [a * x + b for x in s] for rid, s in series_by_route.items()}
            rank_after = sorted(
                transformed, key=lambda rid: (-unbiased_variance(transformed[rid]), rid)
            )
            self.assertEqual(rank_after, rank_before)

    def test_accumulator_state_is_constant_size(self) -> None:
        acc = WindGustAccumulator()
        size_empty = acc.state_bytes
        for i in range(100_000):
            acc.update_value(float(i % 30))
        self.assertEqual(acc.count, 100_000)
        self.assertEqual(acc.state_bytes, size_empty)


class TestColdStartToleranceAndEvidence(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CanyonGustCalibrationService()
        self.sample = json.loads((PROJECT_ROOT / "sample_data/canyon_gust_scenario.json").read_text(encoding="utf-8"))

    def test_curated_scenario_decisions_match_narrative(self) -> None:
        report = self.svc.calibrate_payload(self.sample, config_hash="sample-test")
        got = {
            c.route_id: f"{c.gate.decision}:{c.gate.reason_code}"
            for c in report.routes
        }
        for route_id, expected in self.sample["expected_decisions"].items():
            self.assertEqual(got[route_id], expected, msg=f"{route_id}: {got[route_id]} != {expected}")
        # The rare overhang line is rescued by the system tolerance...
        self.assertIn("VF-CG-01", report.cold_start_tolerated_ids)
        # ...while strict gate still blocks the low-angle new line, warm line and extreme gust.
        self.assertEqual(
            set(report.wind_blocked_ids),
            {"VF-CG-02", "VF-CG-03", "VF-CG-04"},
        )

    def test_tolerance_formula_bounds_and_hard_ceiling(self) -> None:
        from via_ferrata_rank.canyon_gust_norm import compute_cold_start_decision, compile_wind_policy

        pol = compile_wind_policy(DEFAULT_WIND_POLICY)
        zero_low = compute_cold_start_decision(
            route_id="X", climb_count=0, overhang_ratio=0.0, wind_policy=pol
        )
        self.assertAlmostEqual(zero_low.tolerance_ms, 1.6, places=9)
        zero_high = compute_cold_start_decision(
            route_id="X", climb_count=0, overhang_ratio=1.0, wind_policy=pol
        )
        self.assertAlmostEqual(zero_high.tolerance_ms, 4.0, places=9)
        warm = compute_cold_start_decision(
            route_id="X", climb_count=12, overhang_ratio=1.0, wind_policy=pol
        )
        self.assertEqual(warm.tolerance_ms, 0.0)

        tight = compile_wind_policy(
            {
                "wind_calibration": {
                    "block_threshold_ms": 15.0,
                    "hard_ceiling_ms": 20.0,
                    "cold_start": {"max_tolerance_ms": 10.0, "climb_ref": 1, "overhang_boost": 1.0},
                }
            }
        )
        capped = compute_cold_start_decision(
            route_id="X", climb_count=0, overhang_ratio=1.0, wind_policy=tight
        )
        self.assertAlmostEqual(capped.effective_threshold_ms, 20.0, places=9)
        self.assertLessEqual(capped.effective_threshold_ms, tight["hard_ceiling_ms"])

    def test_evidence_bundle_verifies_and_tamper_is_detected(self) -> None:
        report = self.svc.calibrate_payload(self.sample, config_hash="evidence-test")
        document = report.evidence.to_dict()
        verification = self.svc.verify_evidence_document(document)
        self.assertTrue(verification["valid"], verification)
        self.assertTrue(verification["bundle_hash_match"])
        self.assertTrue(verification["all_record_hashes_match"])

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            receipt = self.svc.export_evidence_atomic(report.evidence, path)
            self.assertTrue(path.is_file())
            self.assertEqual(receipt["bundle_hash"], report.evidence.bundle_hash)
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(self.svc.verify_evidence_document(loaded)["valid"])

            loaded["decisions"][0]["score_term"] = 12345.0
            self.assertFalse(self.svc.verify_evidence_document(loaded)["valid"])

            loaded2 = json.loads(path.read_text(encoding="utf-8"))
            loaded2["bundle_hash"] = "0" * 64
            self.assertFalse(self.svc.verify_evidence_document(loaded2)["valid"])


class TestPipelineIntegrationAndLedgerCredentials(unittest.TestCase):
    def _dispatch_pair(self, tmp: Path) -> tuple[dict, dict]:
        routes, ms_reports, kmh_reports, _batches = _gust_scenario()
        pipe = ViaFerrataPipeline(db_path=tmp / "gust_pair.sqlite")
        try:
            d_ms = pipe.dispatch_ranking(CLIMBER, routes, wind_reports=ms_reports)
            d_kmh = pipe.dispatch_ranking(CLIMBER, routes, wind_reports=kmh_reports)
            return d_ms, d_kmh
        finally:
            pipe.close()

    def test_full_dispatch_unit_variants_same_scores_and_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d_ms, d_kmh = self._dispatch_pair(Path(tmp))

        g_ms = {r["route_id"]: r for r in d_ms["canyon_gust"]["routes"]}
        g_kmh = {r["route_id"]: r for r in d_kmh["canyon_gust"]["routes"]}
        self.assertEqual(set(g_ms), set(g_kmh))
        for rid in g_ms:
            a, b = g_ms[rid], g_kmh[rid]
            self.assertEqual(a["tier"]["code"], b["tier"]["code"])
            self.assertEqual(a["score_term"], b["score_term"])
            self.assertEqual(a["gate"], b["gate"])

        order_ms = [r["route_id"] for r in d_ms["lightning_rerank"]["dispatched_routes"]]
        order_kmh = [r["route_id"] for r in d_kmh["lightning_rerank"]["dispatched_routes"]]
        self.assertEqual(order_ms, order_kmh)
        score_ms = {r["route_id"]: r["final_rerank_score"] for r in d_ms["lightning_rerank"]["dispatched_routes"]}
        score_kmh = {r["route_id"]: r["final_rerank_score"] for r in d_kmh["lightning_rerank"]["dispatched_routes"]}
        self.assertEqual(score_ms, score_kmh)

        blocked_ms = {r["route_id"]: r["safety_flags"] for r in d_ms["safety_ranking"]["blocked_routes"]}
        blocked_kmh = {r["route_id"]: r["safety_flags"] for r in d_kmh["safety_ranking"]["blocked_routes"]}
        self.assertEqual(blocked_ms, blocked_kmh)
        self.assertIn("R-NEW-LOW", blocked_ms)
        self.assertIn("WIND_GUST_CLOSED", blocked_ms["R-NEW-LOW"])
        # The tolerated rare overhang route is not in the blocked bucket.
        self.assertNotIn("R-RARE-OH", blocked_ms)

    def test_wind_evidence_is_committed_to_hash_chain_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = ViaFerrataPipeline(db_path=Path(tmp) / "ledger_gust.sqlite")
            try:
                routes, reports, _, _ = _gust_scenario()
                result = pipe.dispatch_ranking(CLIMBER, routes, wind_reports=reports)
                chain = pipe.rank_ledger.verify_chain()
                self.assertTrue(chain.valid)
                meta = result["ledger_entry"]["payload"]["metadata"]["canyon_gust"]
                self.assertEqual(meta["evidence_bundle_hash"], result["canyon_gust"]["evidence"]["bundle_hash"])
                self.assertEqual(meta["wind_blocked_ids"], ["R-NEW-LOW", "R-WARM-OH"])
                self.assertEqual(meta["cold_start_tolerated_ids"], ["R-RARE-OH"])
                # Export the ledger and re-verify the chained document.
                export_path = Path(tmp) / "ledger.json"
                receipt = pipe.export_ledger(export_path)
                self.assertTrue(export_path.is_file())
                self.assertEqual(receipt["entry_count"], 1)
            finally:
                pipe.close()

    def test_no_wind_data_leaves_scores_and_order_unaffected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pipe = ViaFerrataPipeline(db_path=Path(tmp) / "no_wind.sqlite")
            try:
                routes = [_raw_route("PLAIN-1"), _raw_route("PLAIN-2", overhang=0.4, climbs=0)]
                result = pipe.dispatch_ranking(CLIMBER, routes)
                self.assertEqual(result["canyon_gust"]["wind_blocked_ids"], [])
                self.assertEqual(result["canyon_gust"]["cold_start_tolerated_ids"], [])
                self.assertTrue(all(r["score_term"] == 0.0 for r in result["canyon_gust"]["routes"]))
                self.assertEqual(len(result["lightning_rerank"]["dispatched_routes"]), 2)
                self.assertTrue(pipe.rank_ledger.verify_chain().valid)
            finally:
                pipe.close()


class TestObservationPerformanceContract(unittest.TestCase):
    def test_ten_kernels_match_and_streaming_is_at_least_30pct_faster(self) -> None:
        rows = generate_observation_rows(10_000, seed=20261208)
        baseline = process_rockwall_observations_naive(rows)
        streaming = process_rockwall_observations(rows)
        self.assertEqual(baseline.count, 10_000)
        self.assertEqual(baseline.tier_counts, streaming.tier_counts)
        self.assertAlmostEqual(baseline.peak_ms, streaming.peak_ms, places=9)
        self.assertAlmostEqual(baseline.mean_ms, streaming.mean_ms, places=9)
        self.assertAlmostEqual(baseline.variance_unbiased, streaming.variance_unbiased, places=7)

        report = CanyonGustCalibrationService().run_observation_benchmark(n=10_000, rounds=3)
        self.assertTrue(report.result_matches_baseline)
        # The narrative contract: single-pass time reduced by at least 30%.
        self.assertGreaterEqual(report.speedup_ratio_median, 1.3, msg=report.to_dict())
        self.assertTrue(report.meets_30pct_target)
        # Auxiliary state is fixed-size and memory scaling stays O(1).
        self.assertTrue(all(item["state_bytes"] == report.accumulator_state_bytes for item in report.memory_scaling))
        self.assertTrue(all(item["retained_records"] == 0 for item in report.memory_scaling))
        # The streaming kernel's traced peak is far below the materialized baseline.
        self.assertLess(report.stream_peak_tracemalloc_kib, report.baseline_peak_tracemalloc_kib)
        self.assertTrue(report.report_hash)


class TestGustCliAndFuzz(unittest.TestCase):
    def test_cli_gust_sample_export_verify_and_fuzz(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        with tempfile.TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "cli_gust.sqlite")
            evidence = str(Path(tmp) / "evidence.json")
            proc = subprocess.run(
                [sys.executable, "-m", "via_ferrata_rank.cli", "--db", db, "gust",
                 "--input", str(PROJECT_ROOT / "sample_data/canyon_gust_scenario.json"),
                 "--evidence-out", evidence],
                cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertEqual(len(payload["routes"]), 8)
            self.assertTrue(Path(evidence).is_file())

            verify_proc = subprocess.run(
                [sys.executable, "-m", "via_ferrata_rank.cli", "--db", db, "gust",
                 "--verify-evidence", evidence],
                cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(verify_proc.returncode, 0, msg=verify_proc.stderr)
            verification = json.loads(verify_proc.stdout)
            self.assertTrue(verification["valid"])

            fuzz_proc = subprocess.run(
                [sys.executable, "-m", "via_ferrata_rank.cli", "fuzz", "--cases", "120", "--seed", "3"],
                cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(fuzz_proc.returncode, 0, msg=fuzz_proc.stderr)
            fuzz_doc = json.loads(fuzz_proc.stdout)
            self.assertTrue(fuzz_doc["all_passed"])
            self.assertTrue(fuzz_doc["report_hash"])


if __name__ == "__main__":
    unittest.main()

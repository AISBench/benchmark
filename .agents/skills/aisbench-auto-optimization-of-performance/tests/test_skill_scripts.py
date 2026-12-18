import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path


SKILL_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = SKILL_DIR / "scripts"
REPO_ROOT = SKILL_DIR.parents[2]
PLUGIN_ROOT = REPO_ROOT / "plugins" / "prefix_cache"


def _load_script(name: str):
    path = SCRIPTS_DIR / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"skill_script_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _write_aisbench_bundle(
    root: Path,
    ts: str,
    run_id: str,
    abbr: str,
    *,
    stage: str = "stable",
    tpot_avg: float = 15.0,
    ttft_avg: float = 100.0,
    in_len: float = 4097.0,
    out_len: float = 2048.0,
    e2el_avg: float = 30000.0,
    e2el_max: float = 31000.0,
    duration_ms: float = 200000.0,
    total_requests: int = 63,
    failed_requests: int = 0,
    hit_rate: float | None = 4096 / 4097,
    write_analysis: bool = True,
):
    perf_dir = root / "aisbench" / ts / "performances" / abbr
    perf_dir.mkdir(parents=True, exist_ok=True)
    csv_path = perf_dir / f"{abbr}.csv"
    csv_path.write_text(
        "\n".join(
            [
                "Performance Parameters,Stage,Average,Min,Max,Median,P75,P90,P99,N",
                f"E2EL,{stage},{e2el_avg} ms,{e2el_avg} ms,{e2el_max} ms,{e2el_avg} ms,{e2el_avg} ms,{e2el_avg} ms,{e2el_max} ms,{total_requests}",
                f"TTFT,{stage},{ttft_avg} ms,{ttft_avg} ms,{ttft_avg} ms,{ttft_avg} ms,{ttft_avg} ms,{ttft_avg} ms,{ttft_avg} ms,{total_requests}",
                f"TPOT,{stage},{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{total_requests}",
                f"ITL,{stage},{tpot_avg} ms,0.0 ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{tpot_avg} ms,{total_requests}",
                f"InputTokens,{stage},{in_len},{in_len},{in_len},{in_len},{in_len},{in_len},{in_len},{total_requests}",
                f"OutputTokens,{stage},{out_len},{out_len},{out_len},{out_len},{out_len},{out_len},{out_len},{total_requests}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    json_path = perf_dir / f"{abbr}.json"
    json_path.write_text(
        json.dumps(
            {
                "Benchmark Duration": {stage: f"{duration_ms} ms"},
                "Total Requests": {stage: total_requests},
                "Failed Requests": {stage: failed_requests},
                "Concurrency": {stage: 7},
                "Max Concurrency": {stage: 7},
                "Request Throughput": {stage: "0.5 req/s"},
                "Input Token Throughput": {stage: "2000 token/s"},
                "Output Token Throughput": {stage: "1000 token/s"},
                "Total Token Throughput": {stage: "3000 token/s"},
            }
        ),
        encoding="utf-8",
    )
    if write_analysis:
        res_dir = root / "result"
        res_dir.mkdir(parents=True, exist_ok=True)
        (res_dir / f"{run_id}.analysis.json").write_text(
            json.dumps(
                {
                    "theoretical_hit_rate": 4096 / 4097,
                    "actual": {
                        "global_hit_rate": hit_rate,
                        "by_dp": {"0": {"hit_rate": hit_rate}},
                    },
                }
            ),
            encoding="utf-8",
        )


class CompareRowsTest(unittest.TestCase):
    def test_collect_rows_deduplicates_summary_and_detail_files(self):
        compare_rows = _load_script("compare_rows")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "exp_group"
            (root / "cc1").mkdir(parents=True)
            (root / "cc2").mkdir(parents=True)
            row1 = {"mode": "pured", "K": 1, "N": 10, "TPOT_avg_ms": 10.0, "target_status": "PASS"}
            row2 = {"mode": "pured", "K": 2, "N": 20, "TPOT_avg_ms": 12.0, "target_status": "PASS"}
            (root / "cc1" / "result.json").write_text(json.dumps(row1), encoding="utf-8")
            (root / "cc2" / "result.json").write_text(json.dumps(row2), encoding="utf-8")
            (root / "rows.json").write_text(json.dumps([row1, row2]), encoding="utf-8")

            collected = compare_rows.collect_rows([], [str(root)])
            self.assertEqual(len(collected), 2)
            self.assertEqual([item["row"]["K"] for item in collected], [1, 2])
            self.assertTrue(all(item["src"] == "exp_group" for item in collected))

    def test_collect_rows_mixed_tree_reads_summary_where_present_and_details_otherwise(self):
        compare_rows = _load_script("compare_rows")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            exp1 = base / "exp1"
            (exp1 / "cc1").mkdir(parents=True)
            (exp1 / "cc2").mkdir(parents=True)
            r1 = {"mode": "purep", "K": 1, "N": 10, "TTFT_avg_ms": 100.0, "target_status": "PASS"}
            r2 = {"mode": "purep", "K": 2, "N": 20, "TTFT_avg_ms": 200.0, "target_status": "PASS"}
            (exp1 / "cc1" / "result.json").write_text(json.dumps(r1), encoding="utf-8")
            (exp1 / "cc2" / "result.json").write_text(json.dumps(r2), encoding="utf-8")
            (exp1 / "rows.json").write_text(json.dumps([r1, r2]), encoding="utf-8")

            exp2_cc = base / "exp2" / "cc4"
            exp2_cc.mkdir(parents=True)
            r3 = {"mode": "purep", "K": 4, "N": 40, "TTFT_avg_ms": 300.0, "target_status": "PASS"}
            (exp2_cc / "result.json").write_text(json.dumps(r3), encoding="utf-8")

            collected = compare_rows.collect_rows([], [str(base)])
            self.assertEqual([item["row"]["K"] for item in collected], [1, 2, 4])


class TestRunnerReviewFixesTest(unittest.TestCase):
    def test_artifact_locking_prevents_stale_run_mismatch(self):
        runner = _load_script("test_runner")
        with tempfile.TemporaryDirectory() as tmp:
            src_dir = Path(tmp) / "source"
            out_dir = Path(tmp) / "out"
            out_dir.mkdir(parents=True)

            _write_aisbench_bundle(
                src_dir, "20261217_010000", "pured_k16_n160_20261217_010000",
                "pured_k16_n160_20261217_010000", tpot_avg=15.0, hit_rate=4096 / 4097,
            )
            _write_aisbench_bundle(
                src_dir, "20261217_020000", "pured_k16_n160_20261217_020000",
                "pured_k16_n160_20261217_020000", tpot_avg=28.0, hit_rate=4096 / 4097,
            )

            # Without run_id disambiguation, mixed directory is rejected rather than guessing.
            res_ambig, err_ambig = runner.parse_result("pured", str(src_dir))
            self.assertIsNone(res_ambig)
            self.assertIn("expected 1", err_ambig)

            # Locking second run reads 28ms and save_raw copies the exact 28ms files.
            run2 = "pured_k16_n160_20261217_020000"
            artifacts, err = runner.locate_trial_artifacts(str(src_dir), run_id=run2)
            self.assertIsNone(err)
            res2, err2 = runner.parse_result("pured", str(src_dir), run_id=run2, artifacts=artifacts)
            self.assertIsNone(err2)
            self.assertEqual(res2["TPOT_avg_ms"], 28.0)

            runner.save_raw(str(out_dir), artifacts)
            raw_csv = (out_dir / "raw_performance_parameters.csv").read_text(encoding="utf-8")
            self.assertIn("TPOT,stable,28.0 ms", raw_csv)

    def test_validity_gate_and_finalize_exclude_invalid_trials(self):
        runner = _load_script("test_runner")
        finalize = _load_script("finalize")

        with tempfile.TemporaryDirectory() as tmp:
            # Case A: only total stage and no analysis.json -> UNVERIFIED, not PASS
            dir_a = Path(tmp) / "a"
            _write_aisbench_bundle(
                dir_a, "20261217_010000", "r1", "r1",
                stage="total", tpot_avg=15.0, total_requests=70, write_analysis=False,
            )
            res_a, err_a = runner.parse_result("pured", str(dir_a), run_id="r1")
            self.assertIsNone(err_a)
            runner.evaluate_trial_result(res_a, "pured", K=7, N=70, target_ms=20.0, block_size=128)
            self.assertEqual(res_a["performance_validity"], "UNVERIFIED")
            self.assertEqual(res_a["target_status"], "UNVERIFIED")

            # Case B: stable stage TPOT=15ms but 50% hit rate -> INVALID, not PASS
            dir_b = Path(tmp) / "b"
            _write_aisbench_bundle(
                dir_b, "20261217_020000", "r2", "r2",
                stage="stable", tpot_avg=15.0, total_requests=63, hit_rate=0.50,
            )
            res_b, err_b = runner.parse_result("pured", str(dir_b), run_id="r2")
            self.assertIsNone(err_b)
            runner.evaluate_trial_result(res_b, "pured", K=7, N=70, target_ms=20.0, block_size=128)
            self.assertEqual(res_b["performance_validity"], "INVALID")
            self.assertEqual(res_b["target_status"], "INVALID")

            # Case C: valid pured PASS at K=4
            dir_c = Path(tmp) / "c"
            _write_aisbench_bundle(
                dir_c, "20261217_030000", "r3", "r3",
                stage="stable", tpot_avg=18.0, total_requests=36, hit_rate=4096 / 4097,
            )
            res_c, err_c = runner.parse_result("pured", str(dir_c), run_id="r3")
            self.assertIsNone(err_c)
            runner.evaluate_trial_result(res_c, "pured", K=4, N=40, target_ms=20.0, block_size=128)
            self.assertEqual(res_c["performance_validity"], "VALID")
            self.assertEqual(res_c["target_status"], "PASS")

            # Check finalize skips legacy/invalid rows even if target_status was manually PASS
            rows = [
                {
                    "mode": "pured", "K": 4, "N": 40, "npu_num": 8, "max_num_seqs": 64,
                    "max_k": 64, "max_rounds": 12, "target_ms": 20.0, "target_metric": "TPOT",
                    "TPOT_avg_ms": 18.0, "TPOT_p99_ms": 19.0, "qps": 0.4, "in_len": 4097, "out_len": 2048,
                    "stage": "stable", "hbm_hit_rate": 4096 / 4097, "theoretical_hit_rate": 4096 / 4097,
                    "failed": 0, "input_len_status": "PASS", "performance_validity": "VALID",
                    "target_status": "PASS",
                },
                {
                    "mode": "pured", "K": 16, "N": 160, "npu_num": 8, "max_num_seqs": 64,
                    "max_k": 64, "max_rounds": 12, "target_ms": 20.0, "target_metric": "TPOT",
                    "TPOT_avg_ms": 15.0, "TPOT_p99_ms": 16.0, "qps": 0.8, "in_len": 4097, "out_len": 2048,
                    "stage": "total", "hbm_hit_rate": None, "failed": 0, "input_len_status": "PASS",
                    "target_status": "PASS",
                },
                {
                    "mode": "pured", "K": 32, "N": 320, "npu_num": 8, "max_num_seqs": 64,
                    "max_k": 64, "max_rounds": 12, "target_ms": 20.0, "target_metric": "TPOT",
                    "TPOT_avg_ms": 15.0, "TPOT_p99_ms": 16.0, "qps": 1.2, "in_len": 4097, "out_len": 2048,
                    "stage": "stable", "hbm_hit_rate": 0.50, "theoretical_hit_rate": 4096 / 4097,
                    "failed": 0, "input_len_status": "PASS", "target_status": "PASS",
                },
            ]
            report = finalize.build_sequence_report(rows, "pured")
            self.assertIn("最大并发 K = **4** ★", report)
            self.assertNotIn("最大并发 K = **16**", report)
            self.assertNotIn("最大并发 K = **32**", report)

    def test_resume_reconstructs_binary_search_bracket_identically(self):
        runner = _load_script("test_runner")
        true_limit = 21
        max_k = 32

        def fake_run(mode, K, N, block_size=128, block_size_source="default_128"):
            status = "PASS" if K <= true_limit else "FAIL"
            return {
                "mode": mode, "K": K, "N": N,
                "TPOT_avg_ms": 15.0 if status == "PASS" else 25.0,
                "hbm_hit_rate": 4096 / 4097,
                "performance_validity": "VALID",
                "target_status": status,
                "invalid_reasons": [],
            }, None

        # Continuous execution
        cont_state = {"done": {}, "lo": None, "hi": None, "phase": "growth", "status": "running", "log": [], "invalid": [], "reverify": [], "rounds": 0}
        runner.run_search_loop("pured", cont_state, fake_run, max_k=max_k, max_rounds=12)
        cont_best = max(int(k) for k, r in cont_state["done"].items() if r["target_status"] == "PASS")
        self.assertEqual(cont_best, 21)

        # Interrupted right after K=16 PASS and K=32 FAIL (bracket formed)
        part_state = {"done": {}, "lo": None, "hi": None, "phase": "growth", "status": "running", "log": [], "invalid": [], "reverify": [], "rounds": 0}
        runner.run_search_loop("pured", part_state, fake_run, max_k=max_k, max_rounds=6)
        self.assertEqual(part_state["lo"], 16)
        self.assertEqual(part_state["hi"], 32)
        self.assertEqual(part_state["phase"], "binary_search")

        # Reload via JSON (also verify legacy state without lo/hi reconstructs cleanly)
        reloaded = json.loads(json.dumps(part_state))
        runner.run_search_loop("pured", reloaded, fake_run, max_k=max_k, max_rounds=12)
        resumed_best = max(int(k) for k, r in reloaded["done"].items() if r["target_status"] == "PASS")
        self.assertEqual(resumed_best, 21)
        self.assertEqual(sorted(int(k) for k in reloaded["done"]), sorted(int(k) for k in cont_state["done"]))

        legacy_reloaded = json.loads(json.dumps(part_state))
        legacy_reloaded["lo"] = None
        legacy_reloaded["hi"] = None
        runner.run_search_loop("pured", legacy_reloaded, fake_run, max_k=max_k, max_rounds=12)
        legacy_best = max(int(k) for k, r in legacy_reloaded["done"].items() if r["target_status"] == "PASS")
        self.assertEqual(legacy_best, 21)

    def test_force_k_reverify_preserves_history_and_handles_fail_without_value_error(self):
        runner = _load_script("test_runner")
        prior_done = {
            "1": {"mode": "pured", "TPOT_avg_ms": 12.0, "performance_validity": "VALID", "target_status": "PASS"},
            "16": {"mode": "pured", "TPOT_avg_ms": 18.0, "performance_validity": "VALID", "target_status": "PASS"},
        }
        state = {
            "done": dict(prior_done),
            "lo": 16,
            "hi": 32,
            "phase": "binary_search",
            "status": "running",
            "log": [],
            "invalid": [],
            "reverify": [],
            "rounds": 6,
        }

        def failing_reverify(mode, K, N, block_size=128, block_size_source="default_128"):
            return {
                "mode": mode, "K": K, "N": N,
                "TPOT_avg_ms": 24.5,
                "hbm_hit_rate": 4096 / 4097,
                "performance_validity": "VALID",
                "target_status": "FAIL",
                "invalid_reasons": [],
            }, None

        entry = runner.run_reverify_k("pured", 16, state, failing_reverify)
        self.assertEqual(entry["K"], 16)
        self.assertEqual(entry["target_status"], "FAIL")
        self.assertEqual(state["done"], prior_done)
        self.assertEqual(state["lo"], 16)
        self.assertEqual(state["hi"], 32)
        self.assertEqual(state["rounds"], 6)
        self.assertEqual(len(state["reverify"]), 1)

    def test_calc_theoretical_hit_rate_matches_solver_for_4096_and_4097(self):
        runner = _load_script("test_runner")
        sys.path.insert(0, str(PLUGIN_ROOT))
        try:
            from ais_bench_prefix_cache.generation import solve_prefix_lengths
        finally:
            if str(PLUGIN_ROOT) in sys.path:
                sys.path.remove(str(PLUGIN_ROOT))

        for length in (4096, 4097):
            solved = solve_prefix_lengths(
                [length] * 4, [16] * 4, ["group-0"] * 4, [None] * 4, [None] * 4,
                128, 0, "warmup", 1.0,
            )
            script_rate = runner.calc_theoretical_hit_rate("pured", length, 128)
            self.assertAlmostEqual(script_rate, solved.effective_hit_rate, places=12)


if __name__ == "__main__":
    unittest.main()

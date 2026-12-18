import json
import itertools
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover - exercised only without the optional parser
    pa = pq = None

from ais_bench_prefix_cache.errors import ArtifactValidationError, ScenarioValidationError
from ais_bench_prefix_cache.generation import (
    RequestPlan,
    _prefix_trajectory_issues,
    _rate_trajectory_issues,
    _repeat_tokens,
    _scalable_cold_prefixes,
    assign_cold_routes,
    assign_groups,
    build_canonical_prefixes,
    build_input_lengths,
    build_output_lengths,
    build_prompt,
    build_unique_seed,
    build_unique_seed_tokens,
    find_boundary_safe_token_ids,
    CanonicalPrefix,
    GSMRecord,
    load_gsm8k,
    order_indices,
    select_gsm8k,
    simulate_theory,
    solve_prefix_lengths,
)


class _FakeTokenizer:
    """Ids 0..25 map to single letters; the pair 'ab' re-encodes as id 52."""

    def __init__(self):
        self.all_special_ids = []

    def __len__(self):
        return 64

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(97 + (token_id % 26)) for token_id in token_ids)

    def encode(self, text, add_special_tokens=False):
        ids = [ord(ch) - 97 for ch in text if "a" <= ch <= "z"]
        out, i = [], 0
        while i < len(ids):
            if ids[i] == 0 and i + 1 < len(ids) and ids[i + 1] == 1:
                out.append(52)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        return out
from ais_bench_prefix_cache.scenario import load_scenario


def scenario_dict(root: Path, mode: str = "cold", dp_size: int = 2) -> dict:
    return {
        "schema_version": "1.0",
        "run": {"run_id": "pc-test", "random_seed": 42, "output_dir": str(root / "out")},
        "tokenizer": {"path": "fake", "block_size": 4},
        "corpus": {"path": str(root / "gsm.jsonl"), "field": "question", "selection": {"mode": "random"}},
        "requests": {"count": 8, "input_length": {"mode": "fixed", "value": 32}, "output_length": {"mode": "fixed", "value": 2}},
        "prefix_cache": {"mode": mode, "target_hit_rate": 0.5, "seed_blocks": 1, "groups": {"count": 2, "assignment": {"mode": "uniform"}}, "order": {"strategy": "interleave"}},
        "service": {"inference_url": "http://127.0.0.1:8000/v1/completions", "metrics_url": "http://127.0.0.1:8000/metrics", "reset_url": "http://127.0.0.1:8000/reset_prefix_cache", "model": "m", "dp_size": dp_size, "assume_empty_cache": False},
        "validation": {"target_warning_pp": 1.0, "actual_warning_pp": 5.0},
    }


class CoreTest(unittest.TestCase):
    def test_omitted_values_use_current_example_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "scenario.json"
            path.write_text("{}", encoding="utf-8")
            scenario = load_scenario(path)
            effective = scenario.to_effective_dict()
            self.assertEqual(effective["schema_version"], "1.0")
            self.assertEqual(effective["run"]["run_id"], "gsm8k-prefix-cache-60")
            self.assertEqual(effective["run"]["random_seed"], 42)
            self.assertEqual(effective["run"]["output_dir"], str((root / "outputs/gsm8k-prefix-cache-60").resolve()))
            self.assertEqual(effective["tokenizer"]["path"], "/home/weights/Qwen3.6-27B")
            self.assertEqual(effective["tokenizer"]["block_size"], 16)
            self.assertEqual(effective["corpus"]["path"], str((root / "GSM8K.jsonl").resolve()))
            self.assertEqual(effective["corpus"]["selection"], {"mode": "random"})
            self.assertEqual(effective["requests"]["count"], 100)
            self.assertEqual(effective["requests"]["input_length"], {"mode": "fixed", "value": 1024})
            self.assertEqual(effective["requests"]["output_length"], {"mode": "fixed", "value": 32})
            self.assertEqual(effective["output"], {"output_key": None})
            self.assertEqual(effective["prefix_cache"]["mode"], "warmup")
            self.assertEqual(effective["prefix_cache"]["target_hit_rate"], 0.6)
            self.assertEqual(effective["prefix_cache"]["minimum_non_shared_length"], 16)
            self.assertEqual(effective["prefix_cache"]["groups"]["count"], 1)
            self.assertEqual(effective["prefix_cache"]["groups"]["assignment"], {"mode": "uniform"})
            self.assertEqual(effective["service"]["dp_size"], 2)
            self.assertEqual(effective["service"]["inference_url"], "http://127.0.0.1:8000/v1/completions")
            self.assertEqual(effective["validation"], {"target_warning_pp": 1.0, "actual_warning_pp": 5.0})
            self.assertEqual(effective["aisbench"], {
                "config": "./plugins/prefix_cache/config_examples/prefix_cache_perf.py",
                "work_dir": "./outputs/default",
                "extra_args": {},
                "dataset": {
                    "abbr": None,
                    "input_columns": ["question", "max_out_len"],
                    "output_column": "answer",
                    "prompt_template": "{question}",
                    "pred_role": "BOT",
                },
                "model": {
                    "abbr": None,
                    "attr": "service",
                    "stream": True,
                    "max_out_len": 1,
                    "retry": 2,
                    "batch_size": 1,
                    "generation_kwargs": {"temperature": 0, "ignore_eos": True},
                },
            })

    def test_partially_empty_sections_receive_nested_defaults(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "scenario.json"
            path.write_text(json.dumps({
                "run": {},
                "tokenizer": {},
                "corpus": {"selection": {}},
                "requests": {"input_length": {}, "output_length": {}},
                "output": {},
                "prefix_cache": {"groups": {"assignment": {}}, "order": {}},
                "service": {},
                "validation": {},
                "aisbench": {"dataset": {}, "model": {}},
            }), encoding="utf-8")
            effective = load_scenario(path).to_effective_dict()
            self.assertEqual(effective["corpus"]["selection"]["mode"], "random")
            self.assertEqual(effective["requests"]["input_length"], {"mode": "fixed", "value": 1024})
            self.assertEqual(effective["requests"]["output_length"], {"mode": "fixed", "value": 32})
            self.assertEqual(effective["output"], {"output_key": None})
            self.assertEqual(effective["prefix_cache"]["groups"]["count"], 1)
            self.assertEqual(effective["prefix_cache"]["groups"]["assignment"]["mode"], "uniform")
            self.assertEqual(effective["prefix_cache"]["order"]["strategy"], "interleave")
            self.assertEqual(effective["aisbench"]["dataset"]["prompt_template"], "{question}")
            self.assertIs(effective["aisbench"]["model"]["stream"], True)

    def test_scenario_rejects_unknown_multi_instance_field(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = scenario_dict(root)
            data["service"]["instances"] = ["forbidden"]
            path = root / "scenario.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "service.instances"):
                load_scenario(path)

    def test_lengths_are_deterministic(self):
        ranges = {"mode": "range", "ranges": [{"min": 10, "max": 12, "count": 5}]}
        self.assertEqual(build_input_lengths(ranges, 5, 7), build_input_lengths(ranges, 5, 7))
        normal = {"mode": "truncated_normal", "min": 2, "max": 8}
        self.assertEqual(build_output_lengths(normal, 6, 9), build_output_lengths(normal, 6, 9))

    def test_explicit_and_truncated_normal_input_lengths(self):
        self.assertEqual(
            build_input_lengths({"mode": "explicit", "values": [8, 12, 16]}, 3, 7),
            [8, 12, 16],
        )
        normal = {"mode": "truncated_normal", "min": 8, "max": 16, "mean": 12, "std": 2}
        first = build_input_lengths(normal, 20, 9)
        self.assertEqual(first, build_input_lengths(normal, 20, 9))
        self.assertTrue(all(8 <= value <= 16 for value in first))

    def test_csv_lengths_and_specified_gsm_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "lengths.csv").write_text(
                "input_tokens,output_tokens\n16,2\n20,3\n", encoding="utf-8"
            )
            self.assertEqual(
                build_input_lengths({"mode": "csv", "path": str(root / "lengths.csv")}, 2, 1),
                [16, 20],
            )
            self.assertEqual(
                build_output_lengths({"mode": "csv", "path": str(root / "lengths.csv")}, 2, 1),
                [2, 3],
            )
            corpus = root / "gsm.jsonl"
            corpus.write_text(
                "".join(json.dumps({"question": value}) + "\n" for value in ("alpha", "beta", "gamma")),
                encoding="utf-8",
            )
            records = load_gsm8k(corpus)
            by_index = select_gsm8k(records, {"mode": "indices", "values": [2, 0]}, 3, 1)
            self.assertEqual([row.line_index for row in by_index], [2, 0, 2])
            by_hash = select_gsm8k(
                records,
                {"mode": "question_sha256", "values": [records[1].question_sha256]},
                2,
                1,
            )
            self.assertEqual([row.line_index for row in by_hash], [1, 1])

    def test_mixed_selection_allows_hashes_without_indices(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            corpus = root / "gsm.jsonl"
            corpus.write_text(
                "".join(json.dumps({"question": value}) + "\n" for value in ("alpha", "beta")),
                encoding="utf-8",
            )
            records = load_gsm8k(corpus)
            selected = select_gsm8k(
                records,
                {"mode": "mixed", "indices": [], "question_sha256": [records[1].question_sha256]},
                3,
                1,
            )
            self.assertEqual([row.line_index for row in selected], [1, 1, 1])

    def test_load_gsm8k_accepts_strings_messages_and_lists(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.jsonl"
            rows = [
                {"prompt": "  alpha \n beta  "},
                {"prompt": ["gamma", "delta"]},
                {
                    "prompt": [
                        {"role": "user", "content": "epsilon"},
                        {"role": "assistant", "content": "zeta"},
                    ]
                },
                {"prompt": {"role": "user", "content": "eta"}},
                {"prompt": {"content": "theta"}},
            ]
            corpus.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            records = load_gsm8k(corpus, field="prompt")
            self.assertEqual(
                [record.question for record in records],
                [
                    "alpha beta",
                    "gamma delta",
                    "user: epsilon assistant: zeta",
                    "user: eta",
                    "theta",
                ],
            )

    def test_load_gsm8k_rejects_unsupported_field_items(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.jsonl"
            corpus.write_text(
                json.dumps({"question": [123]}) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(
                ScenarioValidationError, "corpus field list items"
            ):
                load_gsm8k(corpus)

    @unittest.skipUnless(pq is not None, "pyarrow is required")
    def test_load_gsm8k_reads_parquet_and_decodes_json_messages(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.parquet"
            pq.write_table(
                pa.table(
                    {
                        "question": ["  alpha \n beta  ", "gamma"],
                        "prompt": [
                            json.dumps(
                                [
                                    {"role": "user", "content": "epsilon"},
                                    {"role": "assistant", "content": "zeta"},
                                ]
                            ),
                            json.dumps({"role": "user", "content": "eta"}),
                        ],
                    }
                ),
                corpus,
            )
            self.assertEqual(
                [record.question for record in load_gsm8k(corpus)],
                ["alpha beta", "gamma"],
            )
            records = load_gsm8k(corpus, field="prompt")
            self.assertEqual(
                [record.question for record in records],
                ["user: epsilon assistant: zeta", "user: eta"],
            )
            self.assertEqual([record.line_index for record in records], [0, 1])

    @unittest.skipUnless(pq is not None, "pyarrow is required")
    def test_load_gsm8k_reads_native_parquet_message_lists(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.parquet"
            pq.write_table(
                pa.table(
                    {
                        "prompt": [
                            [{"role": "user", "content": "epsilon"}],
                            [
                                {"role": "user", "content": "eta"},
                                {"role": "assistant", "content": "theta"},
                            ],
                        ]
                    }
                ),
                corpus,
            )
            self.assertEqual(
                [
                    record.question
                    for record in load_gsm8k(corpus, field="prompt")
                ],
                ["user: epsilon", "user: eta assistant: theta"],
            )

    @unittest.skipUnless(pq is not None, "pyarrow is required")
    def test_load_gsm8k_parquet_reports_available_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "corpus.parquet"
            pq.write_table(pa.table({"question": ["alpha"]}), corpus)
            with self.assertRaisesRegex(
                ScenarioValidationError, "available fields: question"
            ):
                load_gsm8k(corpus, field="prompt")

    @unittest.skipUnless(pq is not None, "pyarrow is required")
    def test_load_gsm8k_parquet_malformed_json_warns_with_row(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus = Path(folder) / "mrcr.parquet"
            malformed = '[{"role": "user", "content": "broken"'
            pq.write_table(pa.table({"prompt": [malformed]}), corpus)
            with self.assertLogs("ais_bench_prefix_cache.generation", level="WARNING") as logs:
                records = load_gsm8k(corpus, field="prompt")
            self.assertEqual(records[0].question, malformed)
            self.assertIn("row 0", "\n".join(logs.output))
            self.assertIn("malformed", "\n".join(logs.output))

    def test_canonical_collision_uses_group_fallback(self):
        class CharTokenizer:
            def encode(self, text, add_special_tokens=False):
                return [ord(char) for char in text]

            def decode(self, token_ids, skip_special_tokens=False):
                return "".join(chr(token_id) for token_id in token_ids)

        record = GSMRecord(0, "same question", "hash")
        canonical = build_canonical_prefixes(
            CharTokenizer(),
            {"group-0": [record], "group-1": [record]},
            {"group-0": 8, "group-1": 8},
            4,
        )
        self.assertNotEqual(
            canonical["group-0"].token_ids[:4], canonical["group-1"].token_ids[:4]
        )
        self.assertGreater(canonical["group-1"].marker_tokens, 0)

    def test_seed_capacity_is_rejected_during_scenario_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = scenario_dict(root)
            data["requests"]["input_length"] = {"mode": "fixed", "value": 2}
            path = root / "scenario.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "at least 4 tokens"):
                load_scenario(path)

    def test_seed_generation_round_trips(self):
        tokenizer = _FakeTokenizer()
        safe_ids = find_boundary_safe_token_ids(tokenizer, 8)
        self.assertNotIn(52, safe_ids)
        for index in range(20):
            seed = build_unique_seed(tokenizer, safe_ids, f"r{index}", 4, 42)
            self.assertEqual(tokenizer.encode(tokenizer.decode(seed), add_special_tokens=False), list(seed))

    def test_groups_and_orders(self):
        groups = assign_groups(10, {"count": 3, "assignment": {"mode": "weights", "weights": [0.5, 0.3, 0.2]}}, 42)
        self.assertEqual([groups.count(f"group-{i}") for i in range(3)], [5, 3, 2])
        for strategy in ("sequential", "within_group_shuffle", "interleave", "global_shuffle"):
            self.assertEqual(sorted(order_indices(groups, strategy, 42)), list(range(10)))
        lengths = [30, 20, 10, 40, 15, 25]
        grouped = ["g0", "g1", "g0", "g1", "g0", "g1"]
        ordered = order_indices(grouped, "input_len_asc", 42, lengths)
        for group in ("g0", "g1"):
            selected = [lengths[index] for index in ordered if grouped[index] == group]
            self.assertEqual(selected, sorted(selected))

    def test_routes_and_dp_watermarks(self):
        groups = ["g0", "g1", "g0", "g1", "g0", "g1", "g0", "g1"]
        ranks, lanes = assign_cold_routes(groups, 2)
        self.assertEqual(ranks, [0, 0, 1, 1, 0, 0, 1, 1])
        plans = [RequestPlan(f"r{i}", i, group, i // 2, rank, lane, 32, 32, 1, 16, 4, 12) for i, (group, rank, lane) in enumerate(zip(groups, ranks, lanes))]
        theory = simulate_theory(plans, "cold")
        self.assertEqual([row.theoretical_hit_tokens for row in theory.rows], [0, 0, 0, 0, 16, 16, 16, 16])

    def test_unique_seed_and_solver(self):
        seeds = build_unique_seed_tokens(list(range(32, 96)), [f"r{i}" for i in range(20)], 4, 42)
        self.assertEqual(len(set(seeds.values())), 20)
        groups = ["g0"] * 4
        ranks, lanes = assign_cold_routes(groups, 1)
        result = solve_prefix_lengths([32] * 4, [1] * 4, groups, ranks, lanes, 4, 4, "cold", 0.5)
        self.assertTrue(all(value % 4 == 0 for value in result.shared_prefix_tokens))
        self.assertLessEqual(result.effective_hit_rate, result.max_reachable_rate)
        self.assertIn("g0", result.group_reachability)

    def test_solver_reserves_minimum_non_shared_length(self):
        groups = ["g0", "g0"]
        ranks, lanes = assign_cold_routes(groups, 1)
        result = solve_prefix_lengths([20, 20], [1, 1], groups, ranks, lanes, 4, 8, "cold", 1.0)
        self.assertTrue(all(prefix <= 12 for prefix in result.shared_prefix_tokens))
        self.assertFalse(result.target_reachable)

    def test_unreachable_large_cold_target_uses_exact_upper_boundary(self):
        lengths = [
            2504, 2150, 3174, 3051, 2962, 2619, 2467, 2404, 3776, 2178,
            2170, 2431, 2943, 3000, 2156, 2862, 3766, 2950, 3887, 3187,
        ]
        groups = ["g0"] * len(lengths)
        ranks, lanes = assign_cold_routes(groups, 1)
        result = solve_prefix_lengths(
            lengths, [32] * len(lengths), groups, ranks, lanes,
            128, 128, "cold", 0.9,
        )
        self.assertEqual(result.effective_hit_tokens, 48_896)
        self.assertEqual(result.effective_hit_rate, result.max_reachable_rate)
        self.assertFalse(result.target_reachable)

    def test_cold_solver_converges_without_cumulative_target_overshoot(self):
        lengths = [
            2504, 2150, 3174, 3051, 2962, 2619, 2467, 2404, 3776, 2178,
            2170, 2431, 2943, 3000, 2156, 2862, 3766, 2950, 3887, 3187,
        ]
        groups = ["g0"] * len(lengths)
        ranks, lanes = assign_cold_routes(groups, 1)
        result = solve_prefix_lengths(
            lengths, [32] * len(lengths), groups, ranks, lanes,
            128, 128, "cold", 0.7,
        )
        plans = [
            RequestPlan(
                f"r{index}", index, "g0", index, ranks[index], lanes[index],
                length, length, 32, prefix, 128, length - prefix - 128,
            )
            for index, (length, prefix) in enumerate(zip(lengths, result.shared_prefix_tokens))
        ]
        rows = simulate_theory(plans, "cold", verbose=False).rows
        cumulative_input = 0
        cumulative_hit = 0
        rates = []
        for row in rows:
            cumulative_input += row.actual_input_tokens
            cumulative_hit += row.theoretical_hit_tokens
            rates.append(cumulative_hit / cumulative_input)
        self.assertTrue(
            all(later + 1e-12 >= earlier for earlier, later in zip(rates, rates[1:])),
            rates,
        )
        self.assertLessEqual(max(rates), result.effective_hit_rate + 1e-12)
        self.assertAlmostEqual(rates[-1], result.effective_hit_rate)

    def test_warmup_solver_balances_prefixes_instead_of_front_loading(self):
        lengths = [32] * 4
        result = solve_prefix_lengths(
            lengths, [1] * 4, ["g0"] * 4, [None] * 4, [None] * 4,
            4, 4, "warmup", 0.5,
        )
        self.assertEqual(result.shared_prefix_tokens, (16, 16, 16, 16))
        self.assertEqual(result.effective_hit_tokens, 64)
        self.assertEqual(result.effective_hit_rate, 0.5)

    def test_cold_multi_dp_converges_after_each_lane_first_miss(self):
        lengths = [32] * 8
        groups = ["g0"] * len(lengths)
        ranks, lanes = assign_cold_routes(groups, 2)
        result = solve_prefix_lengths(
            lengths, [1] * len(lengths), groups, ranks, lanes,
            4, 4, "cold", 0.5,
        )
        plans = [
            RequestPlan(
                f"r{index}", index, "g0", index, ranks[index], lanes[index],
                length, length, 1, prefix, 4, length - prefix - 4,
            )
            for index, (length, prefix) in enumerate(zip(lengths, result.shared_prefix_tokens))
        ]
        rows = simulate_theory(plans, "cold", verbose=False).rows
        cumulative_input = 0
        cumulative_hit = 0
        rates = []
        for row in rows:
            cumulative_input += row.actual_input_tokens
            cumulative_hit += row.theoretical_hit_tokens
            rates.append(cumulative_hit / cumulative_input)
        self.assertEqual([row.theoretical_hit_tokens for row in rows[:2]], [0, 0])
        self.assertEqual(result.trajectory_status, "PASS")
        self.assertEqual(_prefix_trajectory_issues(rows, "cold", 4), [])
        self.assertTrue(
            all(later + 1e-12 >= earlier for earlier, later in zip(rates, rates[1:])),
            rates,
        )
        self.assertLessEqual(max(rates), result.effective_hit_rate + 1e-12)
        self.assertAlmostEqual(rates[-1], result.effective_hit_rate)

    def test_large_monotonic_cold_solver_is_exact_and_non_overshooting(self):
        count = 1818
        lengths = [29_580 + index * 90 for index in range(count)]
        groups = [f"group-{index % 6}" for index in range(count)]
        ranks, lanes = assign_cold_routes(groups, 1)
        result = solve_prefix_lengths(
            lengths, [1] * count, groups, ranks, lanes,
            128, 128, "cold", 0.9,
        )

        self.assertEqual(result.trajectory_status, "PASS")
        self.assertFalse(result.trajectory_issues)
        self.assertLessEqual(
            abs(result.effective_hit_tokens - round(sum(lengths) * 0.9)),
            64,
        )

        plans = [
            RequestPlan(
                f"r{index}", index, group, index, rank, lane,
                length, length, 1, prefix, 128, length - prefix - 128,
            )
            for index, (length, group, rank, lane, prefix) in enumerate(
                zip(lengths, groups, ranks, lanes, result.shared_prefix_tokens)
            )
        ]
        rows = simulate_theory(plans, "cold", verbose=False).rows
        cumulative_input = cumulative_hit = 0
        rates = []
        for row in rows:
            cumulative_input += row.actual_input_tokens
            cumulative_hit += row.theoretical_hit_tokens
            rates.append(cumulative_hit / cumulative_input)
        self.assertTrue(all(later + 1e-12 >= earlier for earlier, later in zip(rates, rates[1:])))
        self.assertLessEqual(max(rates), result.effective_hit_rate + 1e-12)
        self.assertAlmostEqual(rates[-1], result.effective_hit_rate)

    def test_block_rounding_does_not_report_a_trajectory_warning(self):
        lengths = [29_580 + index * 90 for index in range(3000)]
        for mode, target in (("cold", 0.5), ("warmup", 0.9)):
            with self.subTest(mode=mode):
                result = solve_prefix_lengths(
                    lengths, [1] * len(lengths), ["g0"] * len(lengths),
                    [0] * len(lengths), list(range(len(lengths))),
                    128, 128, mode, target,
                )
                self.assertEqual(result.trajectory_status, "PASS")
                self.assertLessEqual(abs(result.effective_hit_tokens - sum(lengths) * target), 64)

    def test_scalable_accepts_length_dips_with_equal_block_capacities(self):
        lengths = [2040, 1930] * 300
        # Large requests must never re-enter enumerative beam search.
        with patch("ais_bench_prefix_cache.generation._target_convergent_cold_prefixes", side_effect=AssertionError("unexpected beam")):
            result = solve_prefix_lengths(
                lengths, [1] * len(lengths), ["g0"] * len(lengths),
                [0] * len(lengths), list(range(len(lengths))),
                128, 128, "cold", 0.4,
            )
        self.assertEqual(result.trajectory_status, "PASS")
        self.assertFalse(result.trajectory_issues)
        self.assertEqual(result.effective_hit_tokens, 476416)
        prefixes = result.shared_prefix_tokens
        self.assertTrue(all(a <= b for a, b in zip(prefixes, prefixes[1:])))

    def test_beam_failure_tries_scalable_before_exact_fallback(self):
        args = ([32] * 8, [1] * 8, ["g0"] * 8, [0] * 8, list(range(8)), 4, 4, "cold", 0.5)
        with patch("ais_bench_prefix_cache.generation._target_convergent_cold_prefixes", return_value=None):
            result = solve_prefix_lengths(*args)
        self.assertEqual(result.effective_hit_tokens, 128)
        self.assertEqual(result.trajectory_status, "PASS")
        self.assertFalse(result.trajectory_issues)
        with (
            patch("ais_bench_prefix_cache.generation._target_convergent_cold_prefixes", return_value=None),
            patch("ais_bench_prefix_cache.generation._scalable_cold_prefixes", return_value=(None, "scalable allocation failed")),
        ):
            result = solve_prefix_lengths(*args)
        self.assertEqual(result.effective_hit_tokens, 128)
        reasons = " ".join(result.trajectory_issues)
        self.assertIn("beam search exhausted", reasons)
        self.assertIn("scalable allocation failed", reasons)

    def test_scalable_arithmetic_lengths_allow_block_rounding(self):
        lengths = list(range(500, 1500, 100))
        caps = [(length - 128) // 128 for length in lengths]
        prefixes, reason = _scalable_cold_prefixes(lengths, ["g0"] * 10, [0] * 10, caps, 30, 128)
        self.assertIsNone(reason)
        plans = [RequestPlan(f"r{i}", i, "g0", i, 0, i, length, length, 1, prefix, 128, 0)
                 for i, (length, prefix) in enumerate(zip(lengths, prefixes))]
        rows = simulate_theory(plans, "cold", verbose=False).rows
        self.assertEqual(sum(row.theoretical_hit_tokens for row in rows), 3840)
        self.assertEqual(_prefix_trajectory_issues(rows, "cold", 128), [])

    def test_quantization_tolerance_does_not_hide_real_or_accumulated_declines(self):
        # Each individual decrease is small, but their total exceeds rounding.
        plans = [RequestPlan(f"r{i}", i, "g0", i, 0, i, 10000, 10000, 1, 0, 0, 0,
                             theoretical_hit_tokens=hit)
                 for i, hit in enumerate([8000] + [4000] * 10)]
        issues = _rate_trajectory_issues("g0", plans, 128)
        self.assertTrue(any("not monotonic" in issue for issue in issues))
        self.assertTrue(any("overshoots" in issue for issue in issues))

    def test_scalable_tail_capacity_warning_remains_visible(self):
        lengths = [2000] * 6 + [8000]
        prefixes, reason = _scalable_cold_prefixes(
            lengths, ["g0"] * 7, [0] * 7, [(length - 128) // 128 for length in lengths], 78, 128,
        )
        self.assertIsNone(reason)
        plans = [RequestPlan(f"r{i}", i, "g0", i, 0, i, length, length, 1, prefix, 128, 0)
                 for i, (length, prefix) in enumerate(zip(lengths, prefixes))]
        rows = simulate_theory(plans, "cold", verbose=False).rows
        self.assertEqual(sum(row.theoretical_hit_tokens for row in rows), 9984)
        self.assertTrue(_prefix_trajectory_issues(rows, "cold", 128))

    def test_corpus_token_cache_isolated_between_tokenizers(self):
        class ShiftTokenizer:
            __hash__ = None  # A tokenizer need not be hashable.

            def __init__(self, shift):
                self.shift = shift
                self.calls = 0

            def encode(self, text, add_special_tokens=False):
                self.calls += 1
                return [ord(char) + self.shift for char in text]

        first, second = ShiftTokenizer(0), ShiftTokenizer(1000)
        records = [GSMRecord(0, "abc", "sha")]
        cache = {}
        before = _repeat_tokens(records, first, 7, cache)
        after = _repeat_tokens(records, second, 7, cache)
        self.assertNotEqual(before[0], after[0])
        calls = first.calls
        self.assertEqual(_repeat_tokens(records, first, 7, cache), before)
        self.assertEqual(first.calls, calls)

    def test_cold_trajectory_is_checked_per_independent_lane(self):
        plans = [
            RequestPlan(
                f"r{index}", index, group, index % 3, 0, index % 3,
                16, 16, 1, 8, 4, 4,
            )
            for index, group in enumerate(["g0", "g0", "g0", "g1", "g1", "g1"])
        ]
        rows = simulate_theory(plans, "cold", verbose=False).rows
        global_rates = [
            sum(row.theoretical_hit_tokens for row in rows[:index])
            / sum(row.actual_input_tokens for row in rows[:index])
            for index in range(1, len(rows) + 1)
        ]

        self.assertLess(global_rates[3], global_rates[2])
        self.assertEqual(_prefix_trajectory_issues(rows, "cold"), [])

    def test_large_non_monotonic_lane_reports_exact_fallback_reason(self):
        lengths = [1_000_000, 500_000, 750_000]
        groups = ["g0"] * len(lengths)
        ranks, lanes = assign_cold_routes(groups, 1)
        result = solve_prefix_lengths(
            lengths, [1] * len(lengths), groups, ranks, lanes,
            128, 128, "cold", 0.2,
        )

        self.assertEqual(result.strategy, "exact_lane_fallback")
        self.assertEqual(result.trajectory_status, "BEST_EFFORT")
        self.assertTrue(
            any("non-monotonic" in issue for issue in result.trajectory_issues),
            result.trajectory_issues,
        )

    def test_solver_matches_exhaustive_small_oracle(self):
        lengths = [16, 20, 24]
        outputs = [1, 1, 1]
        groups = ["g0", "g0", "g0"]
        ranks, lanes = assign_cold_routes(groups, 1)
        for mode in ("cold", "warmup"):
            for target in (0.2, 0.4, 0.6):
                result = solve_prefix_lengths(lengths, outputs, groups, ranks if mode == "cold" else [None] * 3, lanes if mode == "cold" else [None] * 3, 4, 4, mode, target)
                target_tokens = int(sum(lengths) * target + 0.5)
                best_error = None
                for prefixes in itertools.product(*(range(0, ((length - 4) // 4) * 4 + 1, 4) for length in lengths)):
                    plans = [RequestPlan(f"r{i}", i, "g0", i, ranks[i] if mode == "cold" else None, lanes[i] if mode == "cold" else None, lengths[i], lengths[i], 1, prefixes[i], 4, lengths[i] - prefixes[i] - 4) for i in range(3)]
                    warm = {"g0": max(prefixes)} if mode == "warmup" else None
                    hit = simulate_theory(plans, mode, warm).total_hit_tokens
                    error = abs(hit - target_tokens)
                    best_error = error if best_error is None else min(best_error, error)
                self.assertEqual(abs(result.effective_hit_tokens - target_tokens), best_error, (mode, target, result))

    def test_exact_cold_solver_matches_multi_lane_exhaustive_oracle(self):
        lengths = [16, 20, 24, 28]
        outputs = [1] * len(lengths)
        groups = ["g0"] * len(lengths)
        ranks = [0, 0, 1, 1]
        lanes = [0, 1, 0, 1]
        candidates = [range(0, ((length - 4) // 4) * 4 + 1, 4) for length in lengths]
        for target in (0.0, 0.1, 0.35, 0.6, 0.95, 1.0):
            result = solve_prefix_lengths(lengths, outputs, groups, ranks, lanes, 4, 4, "cold", target)
            target_tokens = int(sum(lengths) * target + 0.5)
            best_error = min(
                abs(
                    simulate_theory([
                        RequestPlan(
                            f"r{i}", i, "g0", i, ranks[i], lanes[i], lengths[i], lengths[i],
                            1, prefixes[i], 4, lengths[i] - prefixes[i] - 4,
                        )
                        for i in range(len(lengths))
                    ], "cold").total_hit_tokens - target_tokens
                )
                for prefixes in itertools.product(*candidates)
            )
            self.assertEqual(abs(result.effective_hit_tokens - target_tokens), best_error)

    def test_zero_seed_solver_respects_vllm_last_block_rule_for_4096_and_4097(self):
        groups = ["group-0"] * 4
        ranks = [None] * 4
        lanes = [None] * 4

        res_4096 = solve_prefix_lengths(
            [4096] * 4, [16] * 4, groups, ranks, lanes,
            128, 0, "warmup", 1.0,
        )
        self.assertEqual(res_4096.shared_prefix_tokens, (3968,) * 4)
        self.assertAlmostEqual(res_4096.effective_hit_rate, 3968 / 4096)
        self.assertFalse(res_4096.target_reachable)

        res_4097 = solve_prefix_lengths(
            [4097] * 4, [16] * 4, groups, ranks, lanes,
            128, 0, "warmup", 1.0,
        )
        self.assertEqual(res_4097.shared_prefix_tokens, (4096,) * 4)
        self.assertAlmostEqual(res_4097.effective_hit_rate, 4096 / 4097)
        self.assertFalse(res_4097.target_reachable)

        # Normal seeded mode (minimum_non_shared_tokens=128) at 0%, 60%, 100% remains unchanged.
        for target in (0.0, 0.6, 1.0):
            seeded = solve_prefix_lengths(
                [4096] * 4, [16] * 4, groups, ranks, lanes,
                128, 128, "warmup", target,
            )
            self.assertTrue(all(p <= 3968 for p in seeded.shared_prefix_tokens))


class SourceTailPromptTest(unittest.TestCase):
    class CharTokenizer:
        def encode(self, text, add_special_tokens=False):
            return [ord(char) for char in text]

        def decode(self, token_ids, skip_special_tokens=False):
            return "".join(chr(token_id) for token_id in token_ids)

    def setUp(self):
        self.tokenizer = self.CharTokenizer()
        self.record = GSMRecord(0, "abcdefgh", "hash")
        self.case_tokens = tuple(self.tokenizer.encode(self.record.question))
        self.canonical = CanonicalPrefix(
            "g0", self.record.question, self.case_tokens, "sha", (0,), ("hash",),
        )

    def test_source_tail_exact_boundary_keeps_original_ending(self):
        text, actual, indices, hashes = build_prompt(
            self.tokenizer, self.canonical, 6, (ord("Z"),), [self.record], 9,
            source_case_tokens=self.case_tokens,
        )
        self.assertEqual(text, "abcdefZgh")
        self.assertEqual(len(actual), 9)
        self.assertEqual(text[-2:], self.record.question[-2:])
        self.assertEqual(indices, (0,))
        self.assertEqual(hashes, ("hash",))

    def test_source_tail_rejects_prefix_suffix_overlap(self):
        with self.assertRaisesRegex(ArtifactValidationError, "requires the source case to cover"):
            build_prompt(
                self.tokenizer, self.canonical, 6, (ord("Z"),), [self.record], 10,
                source_case_tokens=self.case_tokens,
            )

    def test_source_tail_zero_suffix_has_no_source(self):
        text, actual, indices, hashes = build_prompt(
            self.tokenizer, self.canonical, 7, (ord("Z"),), [self.record], 8,
            source_case_tokens=self.case_tokens,
        )
        self.assertEqual(text, "abcdefgZ")
        self.assertEqual(len(actual), 8)
        self.assertEqual(indices, ())
        self.assertEqual(hashes, ())


if __name__ == "__main__":
    unittest.main()

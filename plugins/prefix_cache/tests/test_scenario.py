import json
import tempfile
import unittest
from pathlib import Path

from ais_bench_prefix_cache.errors import ScenarioValidationError
from ais_bench_prefix_cache.scenario import (
    Scenario,
    _minimum_input_tokens,
    _mode,
    _non_negative,
    _positive,
    _require_dict,
    _strict_keys,
    _validate_input_config,
    _validate_output_config,
    load_scenario,
    validate_scenario_mode,
    with_execution_timestamp,
)
from tests.test_core import scenario_dict


class ValidationHelpersTest(unittest.TestCase):
    def test_require_dict_rejects_non_object(self):
        with self.assertRaisesRegex(ScenarioValidationError, "must be an object"):
            _require_dict([], "run")

    def test_strict_keys_rejects_unknown_top_level_and_nested(self):
        with self.assertRaisesRegex(ScenarioValidationError, "unknown field: bogus"):
            _strict_keys({"bogus": 1}, "")
        with self.assertRaisesRegex(ScenarioValidationError, "unknown field: run.bogus"):
            _strict_keys({"run": {"bogus": 1}}, "")
        # 合法嵌套结构应静默通过。
        _strict_keys({"run": {"run_id": "x"}, "service": {"model": "m"}}, "")

    def test_positive_rejects_bool_zero_negative_and_non_int(self):
        for value in (True, 0, -1, "3", 3.0):
            with self.assertRaisesRegex(ScenarioValidationError, "positive integer"):
                _positive(value, "x")
        self.assertEqual(_positive(3, "x"), 3)

    def test_non_negative_accepts_zero(self):
        self.assertEqual(_non_negative(0, "x"), 0)
        self.assertEqual(_non_negative(3, "x"), 3)
        for value in (True, -1, "0", 1.0):
            with self.assertRaisesRegex(ScenarioValidationError, "non-negative integer"):
                _non_negative(value, "x")

    def test_mode_rejects_unknown_mode(self):
        with self.assertRaisesRegex(ScenarioValidationError, "mode must be one of"):
            _mode({"mode": "bogus"}, {"fixed", "csv"}, "requests.input_length")
        self.assertEqual(_mode({"mode": "csv"}, {"fixed", "csv"}, "p"), "csv")


class AISBenchExtraArgsTest(unittest.TestCase):
    def test_key_value_mapping_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scenario.json"
            data = scenario_dict(Path(folder))
            data["aisbench"] = {
                "extra_args": {
                    "--num-warmups": 0,
                    "--models": ["model-a", "model-b"],
                    "--debug": True,
                    "--reuse": False,
                }
            }
            source.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_scenario(source).section("aisbench")["extra_args"], data["aisbench"]["extra_args"])

    def test_flat_string_list_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "scenario.json"
            data = scenario_dict(Path(folder))
            data["aisbench"] = {"extra_args": ["--num-warmups", "0"]}
            source.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "aisbench.extra_args must be an object"):
                load_scenario(source)

    def test_invalid_option_name_and_value_are_rejected(self):
        invalid_values = [
            ({"num-warmups": 0}, "keys must be non-empty CLI option names"),
            ({"--num-warmups": None}, "must be a string, number, boolean"),
            ({"--models": []}, "must be a string, number, boolean"),
            ({"--models": ["model-a", True]}, "must be a string, number, boolean"),
        ]
        for extra_args, message in invalid_values:
            with self.subTest(extra_args=extra_args), tempfile.TemporaryDirectory() as folder:
                source = Path(folder) / "scenario.json"
                data = scenario_dict(Path(folder))
                data["aisbench"] = {"extra_args": extra_args}
                source.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ScenarioValidationError, message):
                    load_scenario(source)


class InputConfigTest(unittest.TestCase):
    def test_explicit_mode_valid(self):
        config = {"mode": "explicit", "values": [32, 32, 32, 32]}
        _validate_input_config(config, "requests.input_length", Path("."), 4)

    def test_explicit_mode_rejects_bad_values(self):
        with self.assertRaisesRegex(ScenarioValidationError, "non-empty list"):
            _validate_input_config({"mode": "explicit", "values": []}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "non-empty list"):
            _validate_input_config({"mode": "explicit", "values": "32"}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "positive integer"):
            _validate_input_config({"mode": "explicit", "values": [32, -1]}, "p", Path("."), 2)
        with self.assertRaisesRegex(ScenarioValidationError, "must equal expected request count"):
            _validate_input_config({"mode": "explicit", "values": [32, 32]}, "p", Path("."), 3)

    def test_range_mode_valid(self):
        config = {
            "mode": "range",
            "ranges": [
                {"min": 16, "max": 32, "count": 2},
                {"min": 64, "max": 64, "count": 2},
            ],
        }
        _validate_input_config(config, "p", Path("."), 4)

    def test_range_mode_rejects_bad_ranges(self):
        with self.assertRaisesRegex(ScenarioValidationError, "non-empty list"):
            _validate_input_config({"mode": "range", "ranges": []}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "invalid fields"):
            _validate_input_config({"mode": "range", "ranges": ["x"]}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "invalid fields"):
            _validate_input_config({"mode": "range", "ranges": [{"min": 1, "max": 2, "count": 1, "bogus": 1}]}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "must be >= min"):
            _validate_input_config({"mode": "range", "ranges": [{"min": 8, "max": 4, "count": 1}]}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "must equal expected request count"):
            _validate_input_config({"mode": "range", "ranges": [{"min": 8, "max": 16, "count": 2}]}, "p", Path("."), 3)

    def test_truncated_normal_valid(self):
        _validate_input_config({"mode": "truncated_normal", "min": 16, "max": 64, "std": 8}, "p", Path("."), None)
        # std 缺省时不校验，也合法。
        _validate_input_config({"mode": "truncated_normal", "min": 16, "max": 64}, "p", Path("."), None)

    def test_truncated_normal_rejects_bad_bounds(self):
        with self.assertRaisesRegex(ScenarioValidationError, "must be >= min"):
            _validate_input_config({"mode": "truncated_normal", "min": 64, "max": 16}, "p", Path("."), None)
        with self.assertRaisesRegex(ScenarioValidationError, "std must be positive"):
            _validate_input_config({"mode": "truncated_normal", "min": 16, "max": 64, "std": 0}, "p", Path("."), None)

    def test_csv_mode_resolves_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {"mode": "csv", "path": "lens.csv"}
            _validate_input_config(config, "p", root, None)
            self.assertEqual(config["path"], str((root / "lens.csv").resolve()))

    def test_csv_mode_rejects_missing_path(self):
        for path in (None, ""):
            with self.assertRaisesRegex(ScenarioValidationError, "non-empty string"):
                _validate_input_config({"mode": "csv", "path": path}, "p", Path("."), None)

    def test_unknown_field_rejected(self):
        with self.assertRaisesRegex(ScenarioValidationError, "unknown field: p.bogus"):
            _validate_input_config({"mode": "fixed", "value": 32, "bogus": 1}, "p", Path("."), None)


class OutputConfigTest(unittest.TestCase):
    def test_uniform_valid(self):
        _validate_output_config({"mode": "uniform", "min": 1, "max": 8}, "p", Path("."))

    def test_uniform_rejects_max_below_min(self):
        with self.assertRaisesRegex(ScenarioValidationError, "must be >= min"):
            _validate_output_config({"mode": "uniform", "min": 8, "max": 1}, "p", Path("."))

    def test_truncated_normal_rejects_non_positive_std(self):
        with self.assertRaisesRegex(ScenarioValidationError, "std must be positive"):
            _validate_output_config({"mode": "truncated_normal", "min": 1, "max": 8, "std": 0}, "p", Path("."))

    def test_csv_mode_resolves_path(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {"mode": "csv", "path": "lens.csv"}
            _validate_output_config(config, "p", root)
            self.assertEqual(config["path"], str((root / "lens.csv").resolve()))

    def test_csv_mode_rejects_missing_path(self):
        with self.assertRaisesRegex(ScenarioValidationError, "non-empty string"):
            _validate_output_config({"mode": "csv", "path": ""}, "p", Path("."))

    def test_unknown_field_rejected(self):
        with self.assertRaisesRegex(ScenarioValidationError, "unknown field: p.bogus"):
            _validate_output_config({"mode": "uniform", "min": 1, "max": 8, "bogus": 1}, "p", Path("."))


class MinimumInputTokensTest(unittest.TestCase):
    def test_mode_dispatch(self):
        self.assertEqual(_minimum_input_tokens({"mode": "fixed", "value": 32}, "p"), 32)
        self.assertEqual(_minimum_input_tokens({"mode": "explicit", "values": [64, 32]}, "p"), 32)
        self.assertEqual(_minimum_input_tokens({"mode": "range", "ranges": [{"min": 48}]}, "p"), 48)
        self.assertEqual(_minimum_input_tokens({"mode": "truncated_normal", "min": 24}, "p"), 24)

    def test_csv_reads_min_of_aliases(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for alias in ("input_prompt_tokens", "content_tokens", "input_tokens"):
                csv_path = root / f"{alias}.csv"
                csv_path.write_text(f"{alias}\n32\n48\n", encoding="utf-8")
                self.assertEqual(_minimum_input_tokens({"mode": "csv", "path": str(csv_path)}, "p"), 32)

    def test_csv_handles_bom_header(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "lens.csv"
            csv_path.write_text("﻿input_tokens\n40\n", encoding="utf-8")
            self.assertEqual(_minimum_input_tokens({"mode": "csv", "path": str(csv_path)}, "p"), 40)

    def test_csv_empty_rows_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "lens.csv"
            csv_path.write_text("input_tokens\n", encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "at least one data row"):
                _minimum_input_tokens({"mode": "csv", "path": str(csv_path)}, "p")

    def test_csv_missing_column_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "lens.csv"
            csv_path.write_text("bogus\n32\n", encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "requires one of columns"):
                _minimum_input_tokens({"mode": "csv", "path": str(csv_path)}, "p")

    def test_csv_invalid_value_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "lens.csv"
            csv_path.write_text("input_tokens\nabc\n", encoding="utf-8")
            with self.assertRaisesRegex(ScenarioValidationError, "invalid input length"):
                _minimum_input_tokens({"mode": "csv", "path": str(csv_path)}, "p")

    def test_csv_unreadable_rejected(self):
        with self.assertRaisesRegex(ScenarioValidationError, "cannot be read"):
            _minimum_input_tokens({"mode": "csv", "path": "/nonexistent/lens.csv"}, "p")


class ScenarioObjectTest(unittest.TestCase):
    def test_section_and_to_effective_dict_are_independent(self):
        scenario = Scenario(Path("s.json"), {"run": {"run_id": "r"}})
        self.assertEqual(scenario.section("run")["run_id"], "r")
        effective = scenario.to_effective_dict()
        effective["run"]["run_id"] = "changed"
        self.assertEqual(scenario.run_id, "r")

    def test_with_execution_timestamp_rejects_malformed_timestamps(self):
        scenario = Scenario(Path("s.json"), {"run": {"run_id": "r", "output_dir": "/tmp/out"}})
        for timestamp in ("2026-08-25 12:00:00", "20260825123456", "abcd1234_5678"):
            with self.assertRaisesRegex(ScenarioValidationError, "YYYYMMDD_HHMMSS"):
                with_execution_timestamp(scenario, timestamp)

    def test_with_execution_timestamp_rejects_empty_output_dir_name(self):
        scenario = Scenario(Path("s.json"), {"run": {"run_id": "r", "output_dir": "/"}})
        with self.assertRaisesRegex(ScenarioValidationError, "final directory name"):
            with_execution_timestamp(scenario, "20260825_123456")


class LoadScenarioErrorTest(unittest.TestCase):
    def _write(self, folder, content) -> Path:
        path = Path(folder) / "scenario.json"
        path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
        return path

    def _expect(self, content, pattern):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ScenarioValidationError, pattern):
                load_scenario(self._write(folder, content))

    def test_non_object_scenario_rejected(self):
        self._expect("[1, 2]", "must be an object")

    def test_unknown_field_rejected(self):
        self._expect({"run": {}, "bogus": 1}, "unknown field: bogus")
        self._expect({"run": {"bogus": 1}}, "unknown field: run.bogus")

    def test_schema_version_rejected(self):
        self._expect({"schema_version": "2.0"}, "schema_version")

    def test_run_id_rejected(self):
        self._expect({"run": {"run_id": ""}}, "run.run_id")
        self._expect({"run": {"run_id": 123}}, "run.run_id")

    def test_random_seed_rejected(self):
        self._expect({"run": {"random_seed": True}}, "random_seed")
        self._expect({"run": {"random_seed": "42"}}, "random_seed")

    def test_block_size_rejected(self):
        self._expect({"tokenizer": {"block_size": 0}}, "block_size")

    def test_input_length_must_be_object(self):
        self._expect({"requests": {"input_length": "x"}}, "input_length must be an object")

    def test_target_hit_rate_rejected(self):
        self._expect({"prefix_cache": {"target_hit_rate": 1.5}}, "target_hit_rate")
        self._expect({"prefix_cache": {"target_hit_rate": True}}, "target_hit_rate")

    def test_steady_state_must_be_boolean(self):
        self._expect({"aisbench": {"steady_state": "yes"}}, "steady_state")

    def test_steady_state_true_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario = load_scenario(
                self._write(folder, {"aisbench": {"steady_state": True}})
            )
            self.assertTrue(scenario.section("aisbench")["steady_state"])

    def test_seed_blocks_zero_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario = load_scenario(self._write(folder, {"prefix_cache": {"seed_blocks": 0}}))
            self.assertEqual(scenario.section("prefix_cache")["seed_blocks"], 0)
            self.assertEqual(scenario.section("prefix_cache")["minimum_non_shared_length"], 0)

    def test_full_prompt_input_must_exceed_block(self):
        self._expect(
            {
                "prefix_cache": {"seed_blocks": 0, "target_hit_rate": 1.0},
                "requests": {"input_length": {"mode": "fixed", "value": 16}},
            },
            "greater than one block",
        )

    def test_full_prompt_unaligned_tail_allowed(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario = load_scenario(
                self._write(
                    folder,
                    {
                        "prefix_cache": {"seed_blocks": 0, "target_hit_rate": 1.0},
                        "requests": {"input_length": {"mode": "fixed", "value": 1032}},
                    },
                )
            )
            self.assertEqual(scenario.section("prefix_cache")["minimum_non_shared_length"], 0)

    def test_minimum_non_shared_below_seed_rejected(self):
        self._expect({"prefix_cache": {"minimum_non_shared_length": 8}}, "non_shared_length")

    def test_input_too_small_for_reserved_region_rejected(self):
        self._expect(
            {"requests": {"input_length": {"mode": "fixed", "value": 8}}},
            "at least 16 tokens",
        )

    def test_groups_must_be_object(self):
        self._expect({"prefix_cache": {"groups": "x"}}, "groups must be an object")

    def test_groups_count_rejected(self):
        self._expect({"prefix_cache": {"groups": {"count": 0}}}, "groups.count")

    def test_assignment_mode_rejected(self):
        self._expect(
            {"prefix_cache": {"groups": {"assignment": {"mode": "bogus"}}}},
            "assignment.mode must be one of",
        )

    def test_overrides_must_be_object(self):
        self._expect({"prefix_cache": {"groups": {"overrides": []}}}, "overrides must be an object")

    def test_override_invalid_group_id_rejected(self):
        self._expect(
            {"prefix_cache": {"groups": {"overrides": {"bad": {}}}}},
            "invalid Prefix Group override id",
        )
        self._expect(
            {"prefix_cache": {"groups": {"count": 2, "overrides": {"group-9": {}}}}},
            "invalid Prefix Group override id",
        )

    def test_override_must_be_object(self):
        self._expect(
            {"prefix_cache": {"groups": {"overrides": {"group-0": []}}}},
            "must be an object",
        )

    def test_override_unknown_field_rejected(self):
        self._expect(
            {"prefix_cache": {"groups": {"overrides": {"group-0": {"bogus": 1}}}}},
            "unknown field: prefix_cache.groups.overrides.group-0.bogus",
        )

    def test_override_input_length_too_small_rejected(self):
        self._expect(
            {"prefix_cache": {"groups": {"overrides": {"group-0": {"input_length": {"mode": "fixed", "value": 8}}}}}},
            "at least 16 tokens",
        )

    def test_override_corpus_selection_mode_rejected(self):
        self._expect(
            {"prefix_cache": {"groups": {"overrides": {"group-0": {"corpus_selection": {"mode": "bogus"}}}}}},
            "corpus_selection.mode must be one of",
        )

    def test_order_strategy_rejected(self):
        self._expect({"prefix_cache": {"order": {"strategy": "bogus"}}}, "order.strategy")

    def test_output_key_rejected(self):
        self._expect({"output": {"output_key": "bogus"}}, "output.output_key")

    def test_service_fields_rejected(self):
        for field in ("inference_url", "metrics_url", "model"):
            self._expect({"service": {field: ""}}, f"service.{field}")

    def test_aisbench_model_fields_rejected(self):
        invalid_cases = [
            ({"stream": "true"}, "stream must be a boolean"),
            ({"max_out_len": 0}, "max_out_len must be a positive integer"),
            ({"retry": -1}, "retry must be a non-negative integer"),
            ({"batch_size": 0}, "batch_size must be a positive integer"),
            ({"generation_kwargs": []}, "generation_kwargs must be an object"),
            ({"abbr": ""}, "abbr must be null or a non-empty string"),
        ]
        for model, message in invalid_cases:
            with self.subTest(model=model):
                self._expect({"aisbench": {"model": model}}, message)

    def test_aisbench_dataset_contract_fields_rejected(self):
        invalid_cases = [
            ({"input_columns": ["question"]}, "input_columns must equal"),
            ({"output_column": "gold"}, "output_column must be 'answer'"),
            ({"prompt_template": "Question: {question}"}, "prompt_template must be '{question}'"),
            ({"pred_role": ""}, "pred_role must be a non-empty string"),
            ({"abbr": ""}, "abbr must be null or a non-empty string"),
        ]
        for dataset, message in invalid_cases:
            with self.subTest(dataset=dataset):
                self._expect({"aisbench": {"dataset": dataset}}, message)

    def test_unreadable_file_rejected(self):
        with self.assertRaisesRegex(ScenarioValidationError, "cannot read scenario"):
            load_scenario(Path("/nonexistent/scenario.json"))

    def test_multimodal_scenarios_reject_unknown_and_duplicates(self):
        self._expect(
            {"multimodal": {"scenarios": ["unknown"]}},
            "multimodal.scenarios entries",
        )
        self._expect(
            {"multimodal": {"scenarios": ["single_1080p", "single_1080p"]}},
            "must not contain duplicates",
        )

    def test_invalid_json_rejected(self):
        self._expect("not json", "cannot read scenario")


class ScenarioModeTest(unittest.TestCase):
    def _load(self, root: Path, updates: dict | None = None):
        data = scenario_dict(root)
        if updates:
            data.update(updates)
        path = root / "scenario.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return load_scenario(path)

    def test_multimodal_defaults_to_single_image(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario = self._load(Path(folder))
            self.assertEqual(scenario.section("multimodal")["scenarios"], ["single_1080p"])
            validate_scenario_mode(scenario, "text")
            with self.assertRaisesRegex(ScenarioValidationError, "mmmu_parquet_dir is required"):
                validate_scenario_mode(scenario, "mm")

    def test_multimodal_path_is_resolved_and_fixed_lengths_are_accepted(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scenario = self._load(
                root,
                {"multimodal": {"mmmu_parquet_dir": "MMMU", "scenarios": ["multi_720p_5"]}},
            )
            self.assertEqual(
                scenario.section("multimodal")["mmmu_parquet_dir"],
                str((root / "MMMU").resolve()),
            )
            validate_scenario_mode(scenario, "mm")

    def test_multimodal_rejects_non_fixed_lengths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = scenario_dict(root)
            data["multimodal"] = {"mmmu_parquet_dir": "MMMU"}
            data["requests"]["input_length"] = {
                "mode": "explicit",
                "values": [32] * data["requests"]["count"],
            }
            path = root / "scenario.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            scenario = load_scenario(path)
            with self.assertRaisesRegex(ScenarioValidationError, "input_length.mode"):
                validate_scenario_mode(scenario, "mm")

    def test_multimodal_ignores_prefix_cache_block_constraints(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = scenario_dict(root)
            data["tokenizer"]["block_size"] = 128
            data["requests"] = {
                "count": 1319,
                "input_length": {"mode": "fixed", "value": 30},
                "output_length": {"mode": "fixed", "value": 256},
            }
            data.pop("prefix_cache")
            data["multimodal"] = {"mmmu_parquet_dir": "MMMU"}
            path = root / "scenario.json"
            path.write_text(json.dumps(data), encoding="utf-8")

            scenario = load_scenario(path, mode="mm")

            validate_scenario_mode(scenario, "mm")
            self.assertEqual(scenario.section("requests")["input_length"]["value"], 30)
            self.assertEqual(scenario.section("prefix_cache"), {})

class LoadScenarioMultimodeTest(unittest.TestCase):
    def test_valid_explicit_zipf_scenario_with_overrides(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data = scenario_dict(root)
            data["requests"] = {
                "count": 4,
                "input_length": {"mode": "explicit", "values": [32, 32, 32, 32]},
                "output_length": {"mode": "uniform", "min": 1, "max": 8},
            }
            data["corpus"]["selection"] = {"mode": "indices", "indices": [0, 1]}
            data["prefix_cache"] = {
                "mode": "cold",
                "target_hit_rate": 0.5,
                "seed_blocks": 1,
                "groups": {
                    "count": 2,
                    "assignment": {"mode": "zipf", "exponent": 1.2},
                    "overrides": {
                        "group-0": {
                            "input_length": {"mode": "fixed", "value": 32},
                            "output_length": {"mode": "uniform", "min": 1, "max": 4},
                            "corpus_selection": {"mode": "indices"},
                        }
                    },
                },
                "order": {"strategy": "input_len_asc"},
            }
            path = root / "scenario.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            scenario = load_scenario(path)
            # 多态配置不应被注入 fixed 模式的默认字段。
            self.assertNotIn("value", scenario.data["requests"]["input_length"])
            self.assertNotIn("value", scenario.data["requests"]["output_length"])
            self.assertEqual(scenario.data["prefix_cache"]["groups"]["assignment"]["mode"], "zipf")
            self.assertEqual(scenario.data["prefix_cache"]["order"]["strategy"], "input_len_asc")

    def test_valid_csv_input_scenario(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            csv_path = root / "lens.csv"
            csv_path.write_text("input_tokens\n32\n40\n", encoding="utf-8")
            data = scenario_dict(root)
            data["requests"] = {
                "count": 8,
                "input_length": {"mode": "csv", "path": str(csv_path)},
                "output_length": {"mode": "fixed", "value": 2},
            }
            path = root / "scenario.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            scenario = load_scenario(path)
            self.assertEqual(scenario.data["requests"]["input_length"]["path"], str(csv_path.resolve()))


if __name__ == "__main__":
    unittest.main()

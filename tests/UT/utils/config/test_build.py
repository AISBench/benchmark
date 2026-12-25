import unittest
from unittest.mock import patch, MagicMock

from mmengine.config import ConfigDict

from ais_bench.benchmark.utils.config import (
    build_dataset_from_cfg,
    build_model_from_cfg,
    build_perf_metric_calculator_from_cfg,
)
from ais_bench.benchmark.utils.logging.exceptions import AISBenchConfigError


class MockDataset:
    def __init__(self, **kwargs):
        self.abbr = kwargs.get("abbr", "test_dataset")
        self.path = kwargs.get("path", "")
        self.reader_cfg = kwargs.get("reader_cfg", {})
        self.type = kwargs.get("type", "MockDataset")


class TestConfigBuildUtilities(unittest.TestCase):
    """Test suite for public build utilities from ais_bench.benchmark.utils.config"""

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("os.path.exists", return_value=True)
    @patch("ais_bench.benchmark.utils.config.build.MODELS")
    def test_build_model_from_cfg_success(self, mock_models, _mock_exists, mock_logger):
        """Test successful model building with valid configuration"""
        mock_model = MagicMock()
        mock_models.build.return_value = mock_model

        valid_cfg = ConfigDict(
            {
                "attr": "local",
                "abbr": "test-model",
                "path": "/some/valid/path",
                "model": "gpt-4",
                "request_rate": 100,
                "retry": 5,
                "host_ip": "127.0.0.1",
                "host_port": 8080,
                "max_out_len": 512,
                "batch_size": 32,
                "generation_kwargs": {},
                "type": "some.model.Type",
                "run_cfg": {},
                "summarizer_abbr": "summ",
                "pred_postprocessor": None,
                "min_out_len": 10,
            }
        )

        result = build_model_from_cfg(valid_cfg)

        self.assertEqual(result, mock_model)
        mock_models.build.assert_called_once()

        # Verify that internal keys are removed before building
        passed_cfg = mock_models.build.call_args[0][0]
        self.assertNotIn("run_cfg", passed_cfg)
        self.assertNotIn("request_rate", passed_cfg)
        self.assertNotIn("prefill_concurrency", passed_cfg)
        self.assertNotIn("batch_size", passed_cfg)
        self.assertNotIn("abbr", passed_cfg)
        self.assertNotIn("attr", passed_cfg)
        self.assertNotIn("summarizer_abbr", passed_cfg)
        self.assertNotIn("pred_postprocessor", passed_cfg)
        self.assertNotIn("min_out_len", passed_cfg)

        # Verify logging was called
        mock_logger.debug.assert_called()

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("ais_bench.benchmark.utils.config.build.MODELS")
    def test_build_model_from_cfg_validation_errors(self, _mock_models, mock_logger):
        """Test model building with various validation errors"""
        # Invalid attr
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(ConfigDict({"attr": "invalid", "type": "model.Type"}))
        mock_logger.warning.assert_called()

        # Invalid request_rate
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(ConfigDict({"request_rate": 100000, "type": "model.Type"}))

        # Invalid retry
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(ConfigDict({"retry": 2000, "type": "model.Type"}))

        # Invalid host_port
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(ConfigDict({"host_port": 70000, "type": "model.Type"}))

        # Invalid batch_size
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(ConfigDict({"batch_size": 200000, "type": "model.Type"}))

        # Invalid generation_kwargs
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(ConfigDict({"generation_kwargs": "not a dict", "type": "model.Type"}))

    @patch("ais_bench.benchmark.utils.config.build.MODELS")
    def test_prefill_concurrency_validation(self, mock_models):
        mock_models.build.return_value = MagicMock()

        for value in (0, 1, 8):
            cfg = ConfigDict({
                "type": "model.Type",
                "stream": True,
                "prefill_concurrency": value,
            })
            build_model_from_cfg(cfg)
            passed_cfg = mock_models.build.call_args[0][0]
            self.assertNotIn("prefill_concurrency", passed_cfg)

        for value in (-1, 1.5, "8", True):
            with self.subTest(value=value):
                with self.assertRaises(AISBenchConfigError):
                    build_model_from_cfg(ConfigDict({
                        "type": "model.Type",
                        "stream": True,
                        "prefill_concurrency": value,
                    }))

        with self.assertRaisesRegex(AISBenchConfigError, "requires stream=True"):
            build_model_from_cfg(ConfigDict({
                "type": "model.Type",
                "stream": False,
                "prefill_concurrency": 1,
            }))

    def test_prefill_uses_model_stream_default(self):
        from ais_bench.benchmark.models.api_models.mindie_stream_api import MindieStreamApi
        from ais_bench.benchmark.utils.config.build import validate_prefill_schedule

        validate_prefill_schedule(ConfigDict({
            "type": MindieStreamApi,
            "prefill_concurrency": 1,
        }))

        with patch(
            "ais_bench.benchmark.utils.config.build.MODELS.get",
            return_value=MindieStreamApi,
        ) as mock_get:
            validate_prefill_schedule(ConfigDict({
                "type": "ais_bench.benchmark.models.api_models.mindie_stream_api.MindieStreamApi",
                "prefill_concurrency": 1,
            }))
            mock_get.assert_called_once_with(
                "ais_bench.benchmark.models.api_models.mindie_stream_api.MindieStreamApi"
            )

        with self.assertRaisesRegex(AISBenchConfigError, "requires stream=True"):
            validate_prefill_schedule(ConfigDict({
                "type": MindieStreamApi,
                "stream": False,
                "prefill_concurrency": 1,
            }))

        class NonStreamModel:
            def __init__(self, stream=False):
                pass

        with self.assertRaisesRegex(AISBenchConfigError, "requires stream=True"):
            validate_prefill_schedule(ConfigDict({
                "type": NonStreamModel,
                "prefill_concurrency": 1,
            }))

        with patch("ais_bench.benchmark.utils.config.build.MODELS.get") as mock_get:
            validate_prefill_schedule(ConfigDict({
                "type": "model.Type",
                "prefill_concurrency": 0,
            }))
            mock_get.assert_not_called()

    def test_schedule_mode_conflicts(self):
        conflict_cases = [
            {"use_timestamp": True, "prefill_concurrency": 1},
            {"use_timestamp": True, "request_rate": 10},
            {"prefill_concurrency": 1, "request_rate": 10},
            {
                "prefill_concurrency": 1,
                "traffic_cfg": {"ramp_up_strategy": "linear"},
            },
        ]
        for overrides in conflict_cases:
            with self.subTest(overrides=overrides):
                cfg = ConfigDict({
                    "type": "model.Type",
                    "stream": True,
                    **overrides,
                })
                with self.assertRaisesRegex(AISBenchConfigError, "mutually exclusive"):
                    build_model_from_cfg(cfg)

        with self.assertRaises(AISBenchConfigError) as ctx:
            build_model_from_cfg(ConfigDict({
                "type": "model.Type",
                "stream": True,
                "use_timestamp": True,
                "prefill_concurrency": 1,
                "request_rate": 10,
            }))
        message = str(ctx.exception)
        self.assertIn("use_timestamp=True conflicts with prefill_concurrency=1", message)
        self.assertIn("use_timestamp=True conflicts with request_rate/traffic_cfg", message)
        self.assertIn("prefill_concurrency=1 conflicts with request_rate/traffic_cfg", message)

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("ais_bench.benchmark.utils.config.build.MODELS")
    def test_build_model_from_cfg_with_url_skips_host_validation(self, mock_models, _mock_logger):
        """host_ip/host_port are ignored once a non-empty url is provided"""
        mock_models.build.return_value = MagicMock()

        # A custom url makes host_ip/host_port irrelevant: empty values are fine.
        cfg = ConfigDict(
            {
                "attr": "service",
                "type": "some.model.Type",
                "url": "http://example.com/v1/chat/completions",
                "host_ip": "",
                "host_port": "",
                "retry": 2,
            }
        )
        build_model_from_cfg(cfg)
        mock_models.build.assert_called_once()

        # Without url the same empty host fields are still rejected.
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(
                ConfigDict(
                    {
                        "attr": "service",
                        "type": "some.model.Type",
                        "host_ip": "",
                        "host_port": "",
                    }
                )
            )

        # A whitespace-only url must not bypass the validation either.
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(
                ConfigDict(
                    {
                        "attr": "service",
                        "type": "some.model.Type",
                        "url": "   ",
                        "host_ip": "",
                        "host_port": "",
                    }
                )
            )

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("os.path.exists", return_value=True)
    @patch("ais_bench.benchmark.utils.config.build.MODELS")
    def test_build_model_from_cfg_with_traffic_cfg(self, mock_models, _mock_exists, _mock_logger):
        """Test model building with traffic configuration"""
        mock_models.build.return_value = MagicMock()

        cfg_with_traffic = ConfigDict(
            {
                "type": "model.Type",
                "attr": "service",
                "abbr": "test",
                "traffic_cfg": {
                    "burstiness": 1.5,
                    "ramp_up_strategy": "linear",
                    "ramp_up_start_rps": 10,
                    "ramp_up_end_rps": 100,
                },
            }
        )

        result = build_model_from_cfg(cfg_with_traffic)
        self.assertIsNotNone(result)

        # Test invalid traffic_cfg
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(
                ConfigDict(
                    {
                        "type": "model.Type",
                        "traffic_cfg": "not a dict",
                    }
                )
            )

        # Test invalid burstiness
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(
                ConfigDict(
                    {
                        "type": "model.Type",
                        "traffic_cfg": {"burstiness": -1},
                    }
                )
            )

        # Test invalid ramp_up_strategy
        with self.assertRaises(AISBenchConfigError):
            build_model_from_cfg(
                ConfigDict(
                    {
                        "type": "model.Type",
                        "traffic_cfg": {"ramp_up_strategy": "invalid"},
                    }
                )
            )

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("ais_bench.benchmark.utils.config.build.LOAD_DATASET")
    def test_build_dataset_from_cfg(self, mock_load_dataset, mock_logger):
        """Test dataset building with config sanitization"""
        mock_load_dataset.build.return_value = MockDataset(abbr="gsm8k")

        cfg = ConfigDict(
            {
                "type": "GSM8KDataset",
                "abbr": "gsm8k",
                "path": "ais_bench/datasets/gsm8k",
                "reader_cfg": {
                    "input_columns": ["question"],
                    "output_column": "answer",
                },
                "infer_cfg": {"prompt_template": {"type": "PromptTemplate"}},
                "eval_cfg": {"evaluator": {"type": "Gsm8kEvaluator"}},
            }
        )
        original_cfg = cfg.copy()

        result = build_dataset_from_cfg(cfg)

        # Verify infer_cfg and eval_cfg are removed
        call_cfg = mock_load_dataset.build.call_args[0][0]
        self.assertEqual(result.abbr, "gsm8k")
        self.assertNotIn("infer_cfg", call_cfg)
        self.assertNotIn("eval_cfg", call_cfg)
        self.assertEqual(call_cfg["type"], "GSM8KDataset")

        # Verify original config is not modified (deep copy)
        self.assertEqual(cfg, original_cfg)

        # Verify logging
        mock_logger.debug.assert_called()

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("ais_bench.benchmark.utils.config.build.LOAD_DATASET")
    def test_build_dataset_from_cfg_without_optional_keys(self, mock_load_dataset, _mock_logger):
        """Test dataset building without optional infer_cfg and eval_cfg"""
        mock_load_dataset.build.return_value = MockDataset(abbr="simple")

        cfg = ConfigDict(
            {
                "type": "SimpleDataset",
                "abbr": "simple",
                "path": "ais_bench/datasets/simple",
            }
        )

        result = build_dataset_from_cfg(cfg)

        self.assertEqual(result.abbr, "simple")
        mock_load_dataset.build.assert_called_once()

    @patch("ais_bench.benchmark.utils.config.build.logger")
    @patch("ais_bench.benchmark.utils.config.build.PERF_METRIC_CALCULATORS")
    def test_build_perf_metric_calculator_from_cfg(self, mock_calculators, mock_logger):
        """Test performance metric calculator building with deep copy"""
        mock_calc = MagicMock()
        mock_calculators.build.return_value = mock_calc

        cfg = ConfigDict(
            {
                "type": "DefaultPerfMetricCalculator",
                "metrics": ["latency", "throughput"],
                "percentiles": [50, 90, 95, 99],
            }
        )

        result = build_perf_metric_calculator_from_cfg(cfg)

        # Verify deep copy (passed config is not the same object)
        passed_cfg = mock_calculators.build.call_args[0][0]
        self.assertIsNot(passed_cfg, cfg)
        self.assertEqual(passed_cfg["metrics"], ["latency", "throughput"])
        self.assertEqual(passed_cfg["percentiles"], [50, 90, 95, 99])
        self.assertEqual(result, mock_calc)
        mock_logger.debug.assert_called()


if __name__ == "__main__":
    unittest.main()

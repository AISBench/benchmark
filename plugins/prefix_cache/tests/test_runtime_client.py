import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from ais_bench_prefix_cache.errors import PrefixCacheError, RuntimeCapabilityError
from ais_bench_prefix_cache.metrics import MetricSnapshot, RankMetrics
from ais_bench_prefix_cache.pipeline import prepare_scenario
from ais_bench_prefix_cache.runtime import (
    VLLMClient,
    _safe_url,
    render_aisbench_config,
    run_aisbench_with_polling,
    run_scenario,
)
from ais_bench_prefix_cache.scenario import load_scenario, with_execution_timestamp
from tests.test_pipeline import FakeTokenizer, write_case


class _FakeURLResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def _load_scenario_with_overrides(root: Path, overrides: dict):
    root.mkdir(parents=True, exist_ok=True)
    source = write_case(root)
    raw = json.loads(source.read_text(encoding="utf-8"))
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(raw.get(section), dict):
            raw[section].update(values)
        else:
            raw[section] = values
    source.write_text(json.dumps(raw), encoding="utf-8")
    return load_scenario(source)


class VLLMClientTest(unittest.TestCase):
    def test_safe_url_handles_empty_and_invalid_values(self):
        self.assertIsNone(_safe_url(None))
        self.assertEqual(_safe_url(""), "")
        self.assertEqual(_safe_url("http://host:notaport/v1"), "<invalid-url>")

    def test_request_sets_auth_and_dp_headers_without_mutating_base_headers(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario = _load_scenario_with_overrides(
                Path(folder), {"service": {"api_key": "secret-token", "timeout_seconds": 12}}
            )
            client = VLLMClient(scenario)
            self.assertEqual(client.base_headers["Authorization"], "Bearer secret-token")

            captured = []

            def fake_urlopen(request, timeout):
                captured.append((request, timeout))
                return _FakeURLResponse(b'{"ok": true}', status=200)

            with patch("ais_bench_prefix_cache.runtime.urllib.request.urlopen", side_effect=fake_urlopen):
                raw_post = client._request(
                    "http://localhost:8000/v1/completions", method="POST", body={"prompt": "hi"}, dp_rank=3
                )
                raw_get = client._request("http://localhost:8000/metrics")

            self.assertEqual((raw_post, raw_get), (b'{"ok": true}', b'{"ok": true}'))
            self.assertNotIn("X-data-parallel-rank", client.base_headers)

            post_req, post_timeout = captured[0]
            self.assertEqual((post_req.get_method(), post_timeout), ("POST", 12.0))
            self.assertEqual(post_req.get_header("X-data-parallel-rank"), "3")
            self.assertEqual(json.loads(post_req.data.decode("utf-8")), {"prompt": "hi"})

            get_req, _ = captured[1]
            self.assertEqual(get_req.get_method(), "GET")
            self.assertIsNone(get_req.data)
            self.assertIsNone(get_req.get_header("X-data-parallel-rank"))

    def test_request_wraps_network_and_timeout_errors_with_redacted_url(self):
        with tempfile.TemporaryDirectory() as folder:
            client = VLLMClient(_load_scenario_with_overrides(Path(folder), {}))
            secret_url = "http://user:pw@localhost:8000/v1/completions?token=abc"
            for exc in (urllib.error.URLError("conn refused"), TimeoutError("timed out")):
                with patch("ais_bench_prefix_cache.runtime.urllib.request.urlopen", side_effect=exc):
                    with self.assertRaises(RuntimeCapabilityError) as ctx:
                        client._request(secret_url, method="POST", body={"a": 1})
                msg = str(ctx.exception)
                self.assertIn("http://localhost:8000/v1/completions", msg)
                self.assertNotIn("pw", msg)
                self.assertNotIn("token=abc", msg)

    def test_send_completion_parses_json_and_rejects_invalid_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            scenario = _load_scenario_with_overrides(Path(folder), {})
            client = VLLMClient(scenario)
            with patch.object(client, "_request", return_value=b'{"choices": [{"text": "ok"}]}') as req:
                result = client.send_completion("hello", 4, dp_rank=1)
            self.assertEqual(result, {"choices": [{"text": "ok"}]})
            req.assert_called_once_with(
                scenario.section("service")["inference_url"],
                "POST",
                {"model": scenario.section("service")["model"], "prompt": "hello", "max_tokens": 4, "temperature": 0, "stream": False},
                1,
            )
            with patch.object(client, "_request", return_value=b"not-json"):
                with self.assertRaises(RuntimeCapabilityError):
                    client.send_completion("hello", 4)

    def test_snapshot_and_precheck_single_and_multi_dp(self):
        single_prom = (
            'vllm:prefix_cache_queries{engine="0"} 10\nvllm:prefix_cache_hits{engine="0"} 5\n'
        ).encode("utf-8")
        multi_prom = (
            'vllm:prefix_cache_queries{engine="e0"} 10\nvllm:prefix_cache_hits{engine="e0"} 5\n'
            'vllm:prefix_cache_queries{engine="e1"} 20\nvllm:prefix_cache_hits{engine="e1"} 10\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="e0"} 4\n'
            'vllm:spec_decode_num_accepted_tokens_total{engine="e0"} 3\n'
            'vllm:spec_decode_num_emitted_tokens_total{engine="e0"} 4\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="e1"} 4\n'
            'vllm:spec_decode_num_accepted_tokens_total{engine="e1"} 2\n'
            'vllm:spec_decode_num_emitted_tokens_total{engine="e1"} 3\n'
        ).encode("utf-8")

        with tempfile.TemporaryDirectory() as folder:
            single_client = VLLMClient(_load_scenario_with_overrides(Path(folder) / "single", {"service": {"dp_size": 1}}))
            with (
                patch.object(single_client, "send_completion", return_value={}) as send_mock,
                patch.object(single_client, "_request", return_value=single_prom),
            ):
                precheck = single_client.precheck()
            send_mock.assert_called_once_with("prefix-cache-capability-probe-0", 1, None)
            self.assertEqual(precheck["ranks"], [0])
            self.assertFalse(precheck["spec_decode_available"])
            self.assertEqual(precheck["spec_decode_metric_names"], {})

            multi_client = VLLMClient(
                _load_scenario_with_overrides(
                    Path(folder) / "multi",
                    {"service": {"dp_size": 2, "engine_label_map": {"e0": 0, "e1": 1}}},
                )
            )
            with (
                patch.object(multi_client, "send_completion", return_value={}) as send_mock,
                patch.object(multi_client, "_request", return_value=multi_prom),
            ):
                precheck_multi = multi_client.precheck()
            self.assertEqual(
                [call.args for call in send_mock.call_args_list],
                [("prefix-cache-capability-probe-0", 1, 0), ("prefix-cache-capability-probe-1", 1, 1)],
            )
            self.assertEqual(precheck_multi["ranks"], [0, 1])
            self.assertTrue(precheck_multi["spec_decode_available"])
            self.assertIn("draft_tokens", precheck_multi["spec_decode_metric_names"])

    def test_reset_handles_missing_url_success_and_failure_policies(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            strict = VLLMClient(_load_scenario_with_overrides(root / "s1", {"service": {"reset_url": "", "assume_empty_cache": False}}))
            with self.assertRaises(RuntimeCapabilityError):
                strict.reset()

            assumed = VLLMClient(_load_scenario_with_overrides(root / "s2", {"service": {"reset_url": "", "assume_empty_cache": True}}))
            self.assertEqual(assumed.reset()[0]["code"], "ASSUME_EMPTY_CACHE")

            with_url = VLLMClient(
                _load_scenario_with_overrides(root / "s3", {"service": {"reset_url": "http://localhost:8000/reset", "assume_empty_cache": False}})
            )
            with patch.object(with_url, "_request", return_value=b"") as req_mock:
                self.assertEqual(with_url.reset(), [])
            req_mock.assert_called_once_with("http://localhost:8000/reset", "POST", {})

            with patch.object(with_url, "_request", side_effect=RuntimeCapabilityError("down")):
                with self.assertRaises(RuntimeCapabilityError):
                    with_url.reset()

            fallback = VLLMClient(
                _load_scenario_with_overrides(root / "s4", {"service": {"reset_url": "http://localhost:8000/reset", "assume_empty_cache": True}})
            )
            with patch.object(fallback, "_request", side_effect=RuntimeCapabilityError("down")):
                fallback_warnings = fallback.reset()
            self.assertEqual(fallback_warnings[0]["code"], "ASSUME_EMPTY_CACHE")
            self.assertIn("reset failed", fallback_warnings[0]["message"])

    def test_warm_every_group_rank_validates_completeness_and_sorts_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            client = VLLMClient(_load_scenario_with_overrides(Path(folder), {"service": {"dp_size": 2}}))
            with self.assertRaises(RuntimeCapabilityError):
                client.warm_every_group_rank([{"group_id": "g0", "dp_rank": 0, "prompt": "p0"}])

            plan = [
                {"group_id": "g1", "dp_rank": 1, "prompt": "p11", "max_tokens": 2},
                {"group_id": "g0", "dp_rank": 1, "prompt": "p01"},
                {"group_id": "g0", "dp_rank": 0, "prompt": "p00"},
                {"group_id": "g1", "dp_rank": 0, "prompt": "p10"},
            ]
            with patch.object(client, "send_completion", return_value={}) as send_mock:
                results = client.warm_every_group_rank(plan)
            self.assertEqual(
                [(item["group_id"], item["dp_rank"]) for item in results],
                [("g0", 0), ("g0", 1), ("g1", 0), ("g1", 1)],
            )
            self.assertEqual(
                [call.args for call in send_mock.call_args_list],
                [("p00", 1, 0), ("p01", 1, 1), ("p10", 1, 0), ("p11", 2, 1)],
            )


class RuntimeOrchestrationEdgeTest(unittest.TestCase):
    def test_render_aisbench_config_handles_work_dir_class_refs_and_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scenario = with_execution_timestamp(
                _load_scenario_with_overrides(root, {"aisbench": {"work_dir": "custom_out"}}),
                "20260917_120000",
            )
            cfg = root / "valid.py"
            cfg.write_text(
                "import os\nfrom pathlib import Path\n"
                "class Outer:\n    class Inner:\n        pass\n"
                "datasets = [{'type': Outer.Inner, 'again': Outer.Inner}]\n"
                "models = [{'type': Path}]\ninfer = {'runner': {'type': Outer}}\n"
                "extra_section = {'work': os.environ['AISBENCH_PREFIX_CACHE_WORK_DIR']}\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"AISBENCH_PREFIX_CACHE_WORK_DIR": "before"}):
                generated = render_aisbench_config(cfg, scenario)
                self.assertEqual(os.environ["AISBENCH_PREFIX_CACHE_WORK_DIR"], "before")
            rendered_text = generated.read_text(encoding="utf-8")
            self.assertIn(repr(str((scenario.source_path.parent / "custom_out").resolve())), rendered_text)
            self.assertIn("from pathlib import Path as _ref", rendered_text)

            broken = root / "broken.py"
            broken.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
            with self.assertRaises(PrefixCacheError):
                render_aisbench_config(broken, scenario)

            incomplete = root / "incomplete.py"
            incomplete.write_text("datasets = []\nmodels = []\n", encoding="utf-8")
            with self.assertRaises(PrefixCacheError) as ctx:
                render_aisbench_config(incomplete, scenario)
            self.assertIn("infer", str(ctx.exception))

    def test_run_aisbench_with_polling_disabled_and_recovers_from_poll_errors(self):
        class WaitOnlyProcess:
            def __init__(self, command, **kwargs):
                pass

            def wait(self):
                return 0

        with patch("ais_bench_prefix_cache.runtime.subprocess.Popen", WaitOnlyProcess):
            self.assertEqual(run_aisbench_with_polling(["cmd"], {}, object(), 0), (0, []))

        class TwoTickProcess:
            def __init__(self, command, **kwargs):
                self.calls = 0

            def poll(self):
                self.calls += 1
                return None if self.calls < 3 else 0

        outcomes = [
            RuntimeCapabilityError("metrics glitch"),
            MetricSnapshot({0: RankMetrics(5, 3, 0.75)}, {"queries": "q", "hits": "h"}, ""),
        ]

        class FlakyClient:
            def snapshot(self):
                item = outcomes.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        with (
            patch("ais_bench_prefix_cache.runtime.subprocess.Popen", TwoTickProcess),
            patch("ais_bench_prefix_cache.runtime.time.sleep"),
        ):
            code, samples = run_aisbench_with_polling(["cmd"], {}, FlakyClient(), 0.05)
        self.assertEqual(code, 0)
        self.assertEqual([row for _, row in samples], [{0: 0.75}])

    def test_run_scenario_stale_manifest_overwrite_nonzero_exit_and_deviation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = write_case(root)
            timestamp = "20260917_120000"
            with patch("ais_bench_prefix_cache.pipeline._tokenizer_loader", return_value=FakeTokenizer()):
                prepared_paths = prepare_scenario(source, execution_timestamp=timestamp)

            raw = json.loads(source.read_text(encoding="utf-8"))
            raw["service"]["timeout_seconds"] = 99
            raw["run"]["overwrite"] = False
            source.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(PrefixCacheError) as ctx:
                run_scenario(source, execution_timestamp=timestamp)
            self.assertIn("different scenario", str(ctx.exception))

            perf_cfg = root / "perf.py"
            perf_cfg.write_text("datasets = []\nmodels = []\ninfer = {}\n", encoding="utf-8")
            raw["run"]["overwrite"] = True
            raw["service"]["dp_size"] = 1
            raw["prefix_cache"]["mode"] = "warmup"
            raw["validation"] = {"actual_warning_pp": 1.0}
            raw["aisbench"] = {"work_dir": "out_perf"}
            source.write_text(json.dumps(raw), encoding="utf-8")

            baseline = MetricSnapshot({0: RankMetrics(100, 0, 0.2)}, {"queries": "q", "hits": "h"}, "")
            after = MetricSnapshot({0: RankMetrics(200, 10, 0.5)}, {"queries": "q", "hits": "h"}, "")
            with (
                patch("ais_bench_prefix_cache.pipeline._tokenizer_loader", return_value=FakeTokenizer()),
                patch.object(VLLMClient, "precheck", return_value={"ok": True}),
                patch.object(VLLMClient, "reset", return_value=[]),
                patch.object(VLLMClient, "warm_every_group_rank", return_value=[{"group_id": "g0", "dp_rank": 0, "success": True}]),
                patch.object(VLLMClient, "snapshot", side_effect=[baseline, after]),
                patch("ais_bench_prefix_cache.runtime.run_aisbench_with_polling", return_value=(2, [])),
            ):
                with self.assertRaises(PrefixCacheError) as err:
                    run_scenario(source, aisbench_config=perf_cfg, execution_timestamp=timestamp)
            self.assertIn("exit code 2", str(err.exception))

            with (
                patch("ais_bench_prefix_cache.pipeline._tokenizer_loader", return_value=FakeTokenizer()),
                patch.object(VLLMClient, "precheck", return_value={"ok": True}),
                patch.object(VLLMClient, "reset", return_value=[]),
                patch.object(VLLMClient, "warm_every_group_rank", return_value=[{"group_id": "g0", "dp_rank": 0, "success": True}]) as warm_mock,
                patch.object(VLLMClient, "snapshot", side_effect=[baseline, after]),
                patch("ais_bench_prefix_cache.runtime.run_aisbench_with_polling", return_value=(0, [(0.1, {0: 0.4}), (0.2, {0: 0.8})])),
            ):
                result = run_scenario(source, aisbench_config=perf_cfg, execution_timestamp=timestamp)

            warm_mock.assert_called_once()
            self.assertIn("warmup", result["runtime"]["phases"])
            self.assertEqual(result["validation"]["actual_status"], "PASS_WITH_WARNING")
            self.assertTrue(any(w.get("code") == "ACTUAL_DEVIATION" for w in result["warnings"]))
            self.assertEqual(result["actual"]["by_dp"]["0"]["kv_cache_usage_peak"], 0.8)
            self.assertAlmostEqual(result["actual"]["by_dp"]["0"]["kv_cache_usage_avg"], 0.6)
            updated = json.loads(prepared_paths.manifest.read_text(encoding="utf-8"))
            self.assertEqual(updated["effective_config"]["service"]["timeout_seconds"], 99)


if __name__ == "__main__":
    unittest.main()

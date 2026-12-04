"""Offline regressions for response anomaly smoke simulator, validator, and cases."""

import csv
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

try:
    import zstandard
except ImportError:
    zstandard = None

try:
    import msprobe.response_anomaly as _msprobe_pkg
    from msprobe.response_anomaly.detector import ILLDetector
except ImportError:
    _msprobe_pkg = None
    ILLDetector = None

ROOT = Path(__file__).resolve().parents[3]
SIMULATOR = ROOT / "tools/infer_serve_simulator"
SMOKE_GROUP = ROOT / "smoke_tests/test-case/run_server_accuracy/response_anomaly"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _parse_sse(raw_text: str) -> list[dict]:
    chunks = raw_text.split("\n\n")
    assert chunks[-1] == "data: [DONE]"
    return [json.loads(chunk.removeprefix("data: ")) for chunk in chunks[:-1]]


class SimulatorResponseAnomalyTest(unittest.TestCase):
    def setUp(self):
        importlib.import_module("flask")
        importlib.import_module("yaml")
        with patch.dict(sys.modules), patch.object(sys, "path", [str(SIMULATOR)] + sys.path):
            for name in list(sys.modules):
                if name == "api" or name.startswith("api."):
                    del sys.modules[name]
            self.service = _load_module("_anomaly_smoke_service", SIMULATOR / "flask_service.py")
            self.base = sys.modules["api.base_api"]
        self.service.app.config["TESTING"] = True
        self.client = self.service.app.test_client()
        self.config = self.base.load_yaml_config()
        self.config["general"]["enable_mtp"] = False
        self.config["random_dataset"]["random_content"] = False
        self.loader = patch.object(self.base, "load_yaml_config", return_value=self.config)
        self.loader.start()
        self.addCleanup(self.loader.stop)

    def _chat_post(self, model: str, prompt: str, *, max_tokens: int = 16, stream: bool = False, logprobs: bool = True):
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens, "ignore_eos": True, "stream": stream}
        if logprobs:
            body.update(logprobs=True, top_logprobs=20, return_token_ids=True, return_tokens_as_token_ids=True)
        with patch("time.sleep"):
            return self.client.post("/v1/chat/completions", json=body, buffered=True)

    def test_non_logprobs_and_no_logprobs_model_omit_anomaly_fields(self):
        for model, logprobs in (("qwen", False), ("aisbench-smoke-anomaly/no-logprobs", True)):
            for stream in (False, True):
                with self.subTest(model=model, logprobs=logprobs, stream=stream):
                    resp = self._chat_post(model, "hello", max_tokens=4, stream=stream, logprobs=logprobs)
                    self.assertEqual(resp.status_code, 200)
                    choices = [e["choices"][0] for e in _parse_sse(resp.get_data(as_text=True))] if stream else [resp.get_json()["choices"][0]]
                    for choice in choices:
                        self.assertNotIn("logprobs", choice)
                        self.assertNotIn("token_ids", choice)

    def test_mixed_model_emits_distinct_profiles_for_text_and_stream(self):
        cases = (
            ("normal", "What is 1 + 1?", -0.05),
            ("garbled", "[SMOKE_ANOMALY_GARBLED] What is 2 + 2?", -8.0),
            ("repetition", "[SMOKE_ANOMALY_REPETITION] What is 3 + 3?", -0.01),
        )
        for profile, prompt, first_lp in cases:
            for stream in (False, True):
                with self.subTest(profile=profile, stream=stream):
                    resp = self._chat_post("aisbench-smoke-anomaly/mixed", prompt, max_tokens=8, stream=stream)
                    self.assertEqual(resp.status_code, 200)
                    if stream:
                        events = _parse_sse(resp.get_data(as_text=True))
                        tokens = [e["choices"][0]["token_ids"][0] for e in events]
                        first_item = events[0]["choices"][0]["logprobs"]["content"][0]
                    else:
                        choice = resp.get_json()["choices"][0]
                        tokens, first_item = choice["token_ids"], choice["logprobs"]["content"][0]
                    self.assertEqual(len(tokens), 8)
                    self.assertEqual(first_item["logprob"], first_lp)
                    self.assertEqual(len(first_item["top_logprobs"]), 20)
                    self.assertTrue(first_item["token"].startswith("token_id:"))
                    if profile == "repetition":
                        self.assertEqual(tokens, [32, 33, 34, 35, 32, 33, 34, 35])

    def test_stream_mtp_emits_cumulative_snapshots_for_multi_token_chunks(self):
        self.config["general"]["enable_mtp"] = True
        self.config["random_dataset"]["tokens_per_chunk"] = 2
        events = _parse_sse(self._chat_post("aisbench-smoke-anomaly/normal", "hi", max_tokens=5, stream=True).get_data(as_text=True))
        self.assertEqual([len(e["choices"][0]["token_ids"]) for e in events], [2, 4, 1])

    def test_text_token_format_uses_bpe_letter_mapping_when_as_token_ids_disabled(self):
        with patch("time.sleep"):
            resp = self.client.post("/v1/chat/completions", json={
                "model": "aisbench-smoke-anomaly/repetition", "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 4, "ignore_eos": True, "stream": False,
                "logprobs": True, "top_logprobs": 26, "return_token_ids": True, "return_tokens_as_token_ids": False,
            })
        choice = resp.get_json()["choices"][0]
        self.assertEqual(choice["token_ids"], [32, 33, 34, 35])
        self.assertEqual([item["token"] for item in choice["logprobs"]["content"]], ["A", "B", "C", "D"])
        top_tokens = [item["token"] for item in choice["logprobs"]["content"][0]["top_logprobs"]]
        self.assertIn("a", top_tokens)
        self.assertNotIn(" ", top_tokens)
        self.assertNotIn("@", top_tokens)

    @unittest.skipUnless(ILLDetector is not None, "requires mindstudio-probe")
    def test_simulator_profiles_trigger_expected_real_msprobe_classifications(self):
        cfg_yaml = str(Path(_msprobe_pkg.__file__).resolve().parent / "configs" / "config.yaml")
        latin_ids = list(range(32, 58)) + list(range(64, 90))
        with tempfile.TemporaryDirectory() as root:
            tmp = Path(root)
            mtype = tmp / "mtype_config.json"
            mtype.write_text(json.dumps({"qwen2-5-7b-instruct": {"bos": None, "eos": [151645, 151643]}}))
            tk2cat_dir = tmp / "token2category"
            tk2cat_dir.mkdir()
            (tk2cat_dir / "qwen2-5-7b-instruct_151665.json").write_text(json.dumps({str(i): "english_latin" for i in latin_ids}))
            detector = ILLDetector(cfg_yaml, str(mtype), str(tk2cat_dir))
            for prompt, expected in (
                ("What is 1 + 1?", [False, 0]),
                ("[SMOKE_ANOMALY_GARBLED] What is 2 + 2?", [True, 2]),
                ("[SMOKE_ANOMALY_REPETITION] What is 3 + 3?", [True, 3]),
            ):
                with self.subTest(prompt=prompt):
                    choice = self._chat_post("aisbench-smoke-anomaly/mixed", prompt, max_tokens=192).get_json()["choices"][0]
                    topk = [{int(c["token"].removeprefix("token_id:")): c["logprob"] for c in item["top_logprobs"]}
                            for item in choice["logprobs"]["content"]]
                    self.assertEqual(detector.run([topk], [choice["token_ids"]], ["qwen2-5-7b-instruct"])[0], expected)


class CheckAnomalyValidatorTest(unittest.TestCase):
    def setUp(self):
        self.validator = _load_module("_anomaly_smoke_validator", SMOKE_GROUP / "check_anomaly.py")

    def _build_exp_dir(self, root: Path, *, retention: str = "anomalies",
                       leak_origin_logprobs: bool = False, payload_rows: list | None = None) -> Path:
        exp, model_abbr, ds_abbr = root / "20261204_100000", "vllm-api-general-chat", "anomaly_small"
        for rel in (f"logs/infer/{model_abbr}/{ds_abbr}.out", f"logs/eval/{model_abbr}/{ds_abbr}.out",
                    f"logs/response_anomaly/{model_abbr}/{ds_abbr}.out", f"results/{model_abbr}/{ds_abbr}.json"):
            (exp / rel).parent.mkdir(parents=True, exist_ok=True)
            (exp / rel).write_text("{}\n", encoding="utf-8")
        cfg_root = exp / "response_anomaly_config" / model_abbr
        (cfg_root / "configs").mkdir(parents=True)
        (cfg_root / "token2category").mkdir(parents=True)
        (cfg_root / "configs/config.yaml").write_text("window_size: 128\n", encoding="utf-8")
        (cfg_root / "configs/mtype_config.json").write_text('{"qwen": {"eos": [1]}}\n', encoding="utf-8")
        (cfg_root / "token2category/qwen_10.json").write_text('{"32": "english_latin"}\n', encoding="utf-8")
        preds = [{"id": 0, "uuid": "u0", "prediction": "ok", "logprobs_omitted": True},
                 {"id": 1, "uuid": "u1", "prediction": "bad", "logprobs_omitted": True}]
        if leak_origin_logprobs:
            preds[0]["origin_logprobs"] = [{"token": "A", "logprob": -0.1}]
        for path, rows in (
            (exp / f"predictions/{model_abbr}/{ds_abbr}.jsonl", preds),
            (exp / f"response_anomaly/{model_abbr}/{ds_abbr}.jsonl", [
                {"id": 0, "uuid": "u0", "is_anomaly": False, "anomaly_type": 0, "anomaly_type_name": "normal", "detection_status": "completed"},
                {"id": 1, "uuid": "u1", "is_anomaly": True, "anomaly_type": 2, "anomaly_type_name": "garbled", "detection_status": "completed"},
            ]),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        if retention != "none" and zstandard is not None:
            pdir = exp / f"response_anomaly/{model_abbr}/payload/{ds_abbr}"
            pdir.mkdir(parents=True, exist_ok=True)
            rows = payload_rows if payload_rows is not None else [
                {"id": 1, "uuid": "u1", "response_anomaly_payload": {"tokens": [32], "topk_logprobs": [{32: -8.0}]}}
            ]
            shard = pdir / "part-p1-abcd-00000.jsonl.zst"
            shard.write_bytes(zstandard.ZstdCompressor().compress("".join(json.dumps(r) + "\n" for r in rows).encode()))
            (pdir / "payload_manifest.json").write_text(json.dumps({
                "format": "jsonl", "compression": "zstd", "compression_level": 3,
                "payload_retention": retention, "total_rows": len(rows),
                "shards": [{"file": shard.name, "rows": len(rows), "size_bytes": shard.stat().st_size,
                            "sha256": hashlib.sha256(shard.read_bytes()).hexdigest()}],
            }), encoding="utf-8")
        summary = exp / "summary/summary_20261204_100000.csv"
        summary.parent.mkdir(parents=True, exist_ok=True)
        vals = {"total": "2", "normal": "1", "rare_character": "0", "garbled": "1", "repetition": "0",
                "nan_value": "0", "skipped": "0", "failed": "0", "unavailable": "0", "unknown": "0",
                "count": "1", "rate": "50.00"}
        with summary.open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "version", "metric", "mode", model_abbr])
            for k, v in vals.items():
                w.writerow([ds_abbr, "-", f"response_anomaly_{k}", "response_anomaly", v])
        return exp

    def _base_argv(self, exp: Path, retention: str, payload_rows: int) -> list[str]:
        return ["--exp-dir", str(exp), "--model-abbr", "vllm-api-general-chat", "--dataset-abbr", "anomaly_small",
                "--retention", retention, "--expect-total", "2", "--expect-normal", "1", "--expect-garbled", "1",
                "--expect-anomaly-count", "1", "--expect-rate", "50.00", "--expect-payload-rows", str(payload_rows),
                "--expect-logprobs-omitted", "--check-auto-config"]

    def test_validator_passes_none_retention_and_rejects_leaked_origin_logprobs(self):
        with tempfile.TemporaryDirectory() as root:
            exp = self._build_exp_dir(Path(root), retention="none")
            self.assertEqual(self.validator.main(self._base_argv(exp, "none", 0)), 0)
            leaked = self._build_exp_dir(Path(root) / "leaked", retention="none", leak_origin_logprobs=True)
            with self.assertRaisesRegex(AssertionError, "origin_logprobs"):
                self.validator.main(self._base_argv(leaked, "none", 0))

    @unittest.skipUnless(zstandard is not None, "requires zstandard")
    def test_validator_checks_zstd_shards_and_staging_cleanup(self):
        with tempfile.TemporaryDirectory() as root:
            exp = self._build_exp_dir(Path(root), retention="anomalies")
            self.assertEqual(self.validator.main(self._base_argv(exp, "anomalies", 1)), 0)
            (exp / "response_anomaly/vllm-api-general-chat/payload_staging").mkdir(parents=True)
            with self.assertRaisesRegex(AssertionError, "payload_staging"):
                self.validator.main(self._base_argv(exp, "anomalies", 1))
            sample = {"id": 1, "uuid": "u1", "response_anomaly_payload": {"tokens": [32], "topk_logprobs": [{32: -8.0}]}}
            dup = self._build_exp_dir(Path(root) / "dup", retention="all", payload_rows=[sample, sample])
            with self.assertRaisesRegex(AssertionError, "Duplicate archived payload"):
                self.validator.main(self._base_argv(dup, "all", 2))
            stale = {"id": 99, "uuid": "u99", "response_anomaly_payload": {"tokens": [32], "topk_logprobs": [{32: -8.0}]}}
            unknown = self._build_exp_dir(Path(root) / "unk", retention="all", payload_rows=[sample, stale])
            with self.assertRaisesRegex(AssertionError, "not in active anomaly results"):
                self.validator.main(self._base_argv(unknown, "all", 2))


class SmokeManifestIntegrityTest(unittest.TestCase):
    EXPECTED_CASES = (
        "response_anomaly_chat_anomalies",
        "response_anomaly_stream_chat_retention",
        "response_anomaly_skipped_no_logprobs",
        "response_anomaly_reuse",
        "response_anomaly_negative_guard",
    )

    def test_all_response_anomaly_cases_are_registered_and_lf_clean(self):
        for case_name in self.EXPECTED_CASES:
            case_dir = SMOKE_GROUP / case_name
            cfg = yaml.safe_load((case_dir / "case.yml").read_text(encoding="utf-8"))
            self.assertEqual(cfg["case_name"], case_name)
            self.assertEqual(cfg["enable"], "y")
            self.assertEqual(cfg["rank_size"], 3)
            self.assertTrue({"run_server_accuracy", "response_anomaly", "short"} <= set(cfg["case_group"]))
            for script in ("run.sh", "clean.sh"):
                self.assertNotIn(b"\r\n", (case_dir / script).read_bytes())
        self.assertNotIn(b"\r\n", (SMOKE_GROUP / "common.sh").read_bytes())

    def test_smoke_corpora_contain_valid_qa_jsonl_with_markers(self):
        mixed = [json.loads(l) for l in (SMOKE_GROUP / "corpus/anomaly_mixed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        small = [json.loads(l) for l in (SMOKE_GROUP / "corpus/anomaly_small.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual((len(mixed), len(small)), (4, 2))
        self.assertEqual(sum("[SMOKE_ANOMALY_GARBLED]" in r["question"] for r in mixed), 1)
        self.assertEqual(sum("[SMOKE_ANOMALY_REPETITION]" in r["question"] for r in mixed), 1)


if __name__ == "__main__":
    unittest.main()

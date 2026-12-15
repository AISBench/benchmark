import hashlib
import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from ais_bench_prefix_cache.errors import ArtifactValidationError, PrefixCacheError
from ais_bench_prefix_cache.multimodal import (
    MULTI_720P_5,
    SINGLE_1080P,
    _decode,
    _decode_image_data_url,
    _image_metadata,
    build_exact_token_texts,
    expand_prompt_image_refs,
    prepare_multimodal_datasets,
    report_performance,
    run_multimodal_benchmark,
    select_mmmu_images,
    validate_multimodal_manifest,
)
from ais_bench_prefix_cache.multimodal_aisbench_config import create_aisbench_config
from tests.test_multimodal import FakeTokenizer, _png_bytes, _write_mmmu_parquet


def _prepare_valid_mm_fixture(root: Path, scenarios=(SINGLE_1080P, MULTI_720P_5)) -> Path:
    mmmu_dir = root / "MMMU"
    if SINGLE_1080P in scenarios:
        _write_mmmu_parquet(mmmu_dir / "Agriculture" / "test-00000-of-00001.parquet", "test_Agriculture_29", (1920, 1080))
    if MULTI_720P_5 in scenarios:
        _write_mmmu_parquet(mmmu_dir / "Literature" / "test-00000-of-00001.parquet", "test_Literature_48", (1280, 720))
    gsm = root / "gsm.jsonl"
    questions = [
        "alpha arithmetic question with more than thirty bytes",
        "beta arithmetic question with more than thirty bytes",
        "gamma arithmetic question with more than thirty bytes",
    ]
    gsm.write_text("".join(json.dumps({"question": q}) + "\n" for q in questions), encoding="utf-8")
    return prepare_multimodal_datasets(
        tokenizer_path="fake-tok", gsm8k_path=gsm, mmmu_parquet_dir=mmmu_dir, output_dir=root / "out",
        scenarios=scenarios, request_count=3, text_tokens=30, output_tokens=64,
        tokenizer_loader=lambda _: FakeTokenizer(),
    )


def _write_perf_csv(root: Path, dataset_abbr: str, include_metrics: bool = True, with_json: bool = True) -> Path:
    perf = root / "run" / "performances" / "model"
    perf.mkdir(parents=True, exist_ok=True)
    csv_path = perf / f"{dataset_abbr}.csv"
    lines = ["Performance Parameters,Stage,Average,Min,Max,Median,P75,P90,P99,N"]
    if include_metrics:
        lines.extend([
            "TTFT,total,10 ms,1 ms,20 ms,9 ms,11 ms,15 ms,19 ms,3",
            "TPOT,total,2 ms,1 ms,3 ms,2 ms,2 ms,3 ms,3 ms,3",
            "ITL,total,2 ms,1 ms,4 ms,2 ms,2 ms,3 ms,4 ms,90",
            "IgnoredMetric,total,0,0,0,0,0,0,0,0",
        ])
    else:
        lines.append("TTFT,total,10 ms,1 ms,20 ms,9 ms,11 ms,15 ms,19 ms,3")
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if with_json:
        csv_path.with_suffix(".json").write_text(
            json.dumps({"Request Throughput": {"total": "2 req/s"}}), encoding="utf-8"
        )
    return csv_path


class MultimodalConfigFactoryTest(unittest.TestCase):
    def test_create_aisbench_config_wires_defaults_and_overrides(self):
        fake_classes = {
            "ais_bench.benchmark.openicl.icl_evaluator": ("AccEvaluator", type("FakeAccEvaluator", (), {})),
            "ais_bench.benchmark.openicl.icl_inferencer": ("GenInferencer", type("FakeGenInferencer", (), {})),
            "ais_bench.benchmark.openicl.icl_retriever": ("ZeroRetriever", type("FakeZeroRetriever", (), {})),
            "ais_bench.benchmark.partitioners": ("NaivePartitioner", type("FakeNaivePartitioner", (), {})),
            "ais_bench.benchmark.runners.local": ("LocalRunner", type("FakeLocalRunner", (), {})),
            "ais_bench.benchmark.tasks": ("OpenICLApiInferTask", type("FakeOpenICLApiInferTask", (), {})),
            "ais_bench_prefix_cache.datasets": ("MultimodalPrefixCacheDataset", type("FakeMMDataset", (), {})),
            "ais_bench_prefix_cache.models": ("VLLMPrefixCacheChatAPI", type("FakeMMChatAPI", (), {})),
            "ais_bench_prefix_cache.openicl": ("Base64RefMMPromptTemplate", type("FakeMMTemplate", (), {})),
        }
        modules = {}
        for mod_name, (attr, cls) in fake_classes.items():
            mod = ModuleType(mod_name)
            setattr(mod, attr, cls)
            modules[mod_name] = mod

        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, modules):
            root = Path(folder)
            cfg_default = create_aisbench_config(
                dataset_path=root / "ds.jsonl", dataset_abbr=SINGLE_1080P, tokenizer_path="/tok",
                inference_url="http://localhost:8000/v1/chat/completions", model="demo-vl",
                work_dir=root / "work", image_ref=SINGLE_1080P,
                image_data_url="data:image/png;base64,YQ==", output_tokens=128,
            )
            cfg_custom = create_aisbench_config(
                dataset_path=root / "ds.jsonl", dataset_abbr="custom-mm", tokenizer_path="/tok",
                inference_url="http://localhost:8000/v1/chat/completions", model="demo-vl",
                work_dir=root / "work", image_ref="ref-a", image_data_url="data:image/png;base64,YQ==",
                output_tokens=128, batch_size=4, api_key="k", stream=False, retry=5,
                generation_kwargs={"temperature": 0.2}, pred_role="ASSISTANT",
                model_abbr="my-vl", model_attr="local", model_max_out_len=32,
            )

        self.assertEqual(cfg_default["models"][0]["max_out_len"], 128)
        self.assertEqual(cfg_default["models"][0]["generation_kwargs"], {"temperature": 0, "ignore_eos": True})
        self.assertIs(cfg_default["datasets"][0]["type"], fake_classes["ais_bench_prefix_cache.datasets"][1])
        self.assertIs(cfg_default["models"][0]["type"], fake_classes["ais_bench_prefix_cache.models"][1])
        self.assertEqual(
            cfg_default["datasets"][0]["infer_cfg"]["prompt_template"]["media"],
            {SINGLE_1080P: "data:image/png;base64,YQ=="},
        )
        self.assertEqual(cfg_custom["models"][0]["max_out_len"], 32)
        self.assertEqual(cfg_custom["models"][0]["generation_kwargs"], {"temperature": 0.2})
        self.assertEqual((cfg_custom["models"][0]["batch_size"], cfg_custom["models"][0]["abbr"]), (4, "my-vl"))
        self.assertEqual((cfg_custom["models"][0]["attr"], cfg_custom["datasets"][0]["eval_cfg"]["pred_role"]), ("local", "ASSISTANT"))


class MultimodalRunnerAndValidationTest(unittest.TestCase):
    def test_run_multimodal_benchmark_single_multi_and_error_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_path = _prepare_valid_mm_fixture(root)
            work_single = root / "work_single"
            commands = []

            def fake_run_single(command, env, check):
                commands.append(command)
                _write_perf_csv(work_single, SINGLE_1080P)
                return SimpleNamespace(returncode=0)

            with patch("ais_bench_prefix_cache.multimodal.subprocess.run", side_effect=fake_run_single):
                single_res = run_multimodal_benchmark(
                    manifest_path=manifest_path, scenarios=(SINGLE_1080P,),
                    inference_url="http://localhost:8000/v1/chat/completions", model="demo-vl",
                    tokenizer_path="fake-tok", work_dir=work_single, batch_size=2, extra_args=("--debug",),
                )
            self.assertEqual(len(single_res), 1)
            self.assertEqual(single_res[0]["dataset_abbr"], SINGLE_1080P)
            self.assertTrue(single_res[0]["config"].endswith("multimodal_prefix_cache_perf.py"))
            self.assertIn("--debug", commands[0])

            work_multi = root / "work_multi"
            multi_calls = []

            def fake_run_multi(command, env, check):
                multi_calls.append(command)
                suffix = SINGLE_1080P if len(multi_calls) == 1 else MULTI_720P_5
                _write_perf_csv(work_multi, f"bench-{suffix}", with_json=False)
                return SimpleNamespace(returncode=0)

            with patch("ais_bench_prefix_cache.multimodal.subprocess.run", side_effect=fake_run_multi):
                multi_res = run_multimodal_benchmark(
                    manifest_path=manifest_path, scenarios=(SINGLE_1080P, MULTI_720P_5),
                    inference_url="http://localhost:8000/v1/chat/completions", model="demo-vl",
                    tokenizer_path="fake-tok", work_dir=work_multi, batch_size=2, dataset_abbr="bench",
                )
            self.assertEqual([item["dataset_abbr"] for item in multi_res], [f"bench-{SINGLE_1080P}", f"bench-{MULTI_720P_5}"])
            self.assertTrue(multi_res[1]["config"].endswith(f"multimodal_prefix_cache_perf_{MULTI_720P_5}.py"))
            self.assertIsNone(multi_res[0]["json"])
            self.assertEqual(multi_res[0]["common"], {})

            with self.assertRaises(ArtifactValidationError):
                run_multimodal_benchmark(
                    manifest_path=manifest_path, scenarios=("unknown_scene",),
                    inference_url="http://localhost:8000/v1/chat/completions", model="demo-vl",
                    tokenizer_path="fake-tok", work_dir=root / "work_bad", batch_size=1,
                )
            with patch("ais_bench_prefix_cache.multimodal.subprocess.run", return_value=SimpleNamespace(returncode=3)):
                with self.assertRaises(PrefixCacheError) as err:
                    run_multimodal_benchmark(
                        manifest_path=manifest_path, scenarios=(SINGLE_1080P,),
                        inference_url="http://localhost:8000/v1/chat/completions", model="demo-vl",
                        tokenizer_path="fake-tok", work_dir=root / "work_fail", batch_size=1,
                    )
            self.assertIn("exit code 3", str(err.exception))

    def test_expand_prompt_image_refs_and_decode_error_guards(self):
        media = {"img1": "data:image/png;base64,YQ=="}
        prompt = [
            {"role": "system", "content": "plain string"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "img1"}}, {"type": "text", "text": "hello"}]},
        ]
        self.assertEqual(expand_prompt_image_refs(prompt, media)[1]["content"][0]["image_url"]["url"], media["img1"])

        for bad_prompt, bad_media in (
            ([{"role": "user", "content": [{"type": "image_url", "image_url": "bad"}]}], media),
            ([{"role": "user", "content": [{"type": "image_url", "image_url": {"base64_ref": "missing"}}]}], media),
            ([{"role": "user", "content": [{"type": "image_url", "image_url": {"base64_ref": "img1"}}]}], {"img1": "http://example.com/a.png"}),
        ):
            with self.assertRaises(ArtifactValidationError):
                expand_prompt_image_refs(bad_prompt, bad_media)

        with self.assertRaises(ArtifactValidationError):
            _decode_image_data_url("data:image/jpeg;base64,YQ==", "image/png")
        with self.assertRaises(ArtifactValidationError):
            _decode_image_data_url("data:image/png;base64,!!!not-base64!!!", "image/png")

    def test_validate_multimodal_manifest_rejects_corrupt_header_image_and_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest_path = _prepare_valid_mm_fixture(root, scenarios=(SINGLE_1080P,))
            valid_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            dataset_path = Path(valid_manifest["datasets"][SINGLE_1080P]["path"])
            valid_rows = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]

            def check_manifest_mutation(mutator, expected_substr):
                alt_manifest = root / "alt.manifest.json"
                data = deepcopy(valid_manifest)
                mutator(data)
                alt_manifest.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ArtifactValidationError) as ctx:
                    validate_multimodal_manifest(alt_manifest, tokenizer=FakeTokenizer())
                self.assertIn(expected_substr, str(ctx.exception))

            bad_json = root / "bad.manifest.json"
            bad_json.write_text("{broken", encoding="utf-8")
            with self.assertRaises(ArtifactValidationError):
                validate_multimodal_manifest(bad_json)

            manifest_cases = (
                (lambda d: d.__setitem__("content_order", ["text", "image"]), "image then text"),
                (lambda d: d.__setitem__("image_encoding", "url"), "Base64"),
                (lambda d: d.__setitem__("benchmark_mode", "text"), "benchmark_mode"),
                (lambda d: d.__setitem__("datasets", {}), "at least one dataset"),
                (lambda d: d["datasets"].__setitem__("bogus", {}), "unknown scenario"),
                (lambda d: d["datasets"].__setitem__(SINGLE_1080P, "bad"), "missing dataset"),
                (lambda d: d["datasets"][SINGLE_1080P].__setitem__("sha256", "0" * 64), "checksum mismatch"),
                (lambda d: d["datasets"][SINGLE_1080P].__setitem__("rows", 99), "must contain"),
                (lambda d: d["datasets"][SINGLE_1080P]["image"].__setitem__("byte_length", 1), "byte length"),
                (lambda d: d["datasets"][SINGLE_1080P]["image"].__setitem__("sha256", "0" * 64), "decoded image checksum"),
                (lambda d: d["datasets"][SINGLE_1080P]["image"].__setitem__("width", 100), "dimension metadata"),
                (lambda d: d["datasets"][SINGLE_1080P]["image"].__setitem__("format", "JPEG"), "format metadata"),
                (lambda d: d["datasets"][SINGLE_1080P]["image"].__setitem__("parquet_path", str(root / "missing.parquet")), "Parquet file does not exist"),
            )
            for mutator, expected in manifest_cases:
                check_manifest_mutation(mutator, expected)

            def check_row_mutation(mutator, expected_substr):
                alt_ds = root / "alt.requests.jsonl"
                rows = deepcopy(valid_rows)
                mutator(rows)
                alt_ds.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
                data = deepcopy(valid_manifest)
                data["datasets"][SINGLE_1080P]["path"] = str(alt_ds)
                data["datasets"][SINGLE_1080P]["sha256"] = hashlib.sha256(alt_ds.read_bytes()).hexdigest()
                alt_manifest = root / "row_err.manifest.json"
                alt_manifest.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaises(ArtifactValidationError) as ctx:
                    validate_multimodal_manifest(alt_manifest, tokenizer=FakeTokenizer())
                self.assertIn(expected_substr, str(ctx.exception))

            row_cases = (
                (lambda rs: rs[0].__setitem__("request_id", "wrong"), "request order mismatch"),
                (lambda rs: rs[0].__setitem__("image_refs", []), "image count mismatch"),
                (lambda rs: rs[0].__setitem__("image_refs", ["other_ref"]), "image changed"),
                (lambda rs: rs[0].__setitem__("prompt", []), "prompt structure"),
                (lambda rs: rs[0]["prompt"][0].__setitem__("content", []), "prompt content"),
                (lambda rs: rs[0]["prompt"][0]["content"].__setitem__(0, {"type": "text", "text": "x"}), "prompt image order"),
                (lambda rs: rs[0].__setitem__("max_out_len", 999), "output token mismatch"),
                (lambda rs: rs[0].__setitem__("text_tokens", 999), "text token metadata"),
                (lambda rs: rs[0].__setitem__("question", ""), "question is empty"),
                (lambda rs: rs[0]["prompt"][0]["content"].__setitem__(-1, {"type": "text", "text": "diff"}), "prompt text mismatch"),
                (lambda rs: (rs[0].__setitem__("question", "short"), rs[0]["prompt"][0]["content"].__setitem__(-1, {"type": "text", "text": "short"})), "question token mismatch"),
                (lambda rs: (rs[1].__setitem__("question", rs[0]["question"]), rs[1]["prompt"][0]["content"].__setitem__(-1, {"type": "text", "text": rs[0]["question"]})), "distinct"),
            )
            for mutator, expected in row_cases:
                check_row_mutation(mutator, expected)

    def test_helpers_select_mmmu_images_prepare_and_report_error_paths(self):
        class NarrowDecodeTokenizer(FakeTokenizer):
            def decode(self, token_ids, skip_special_tokens=False):
                return bytes(token_ids).decode("utf-8")

        self.assertEqual(_decode(NarrowDecodeTokenizer(), [65, 66]), "AB")
        for fn in (
            lambda: build_exact_token_texts(FakeTokenizer(), ["hello"], 0),
            lambda: build_exact_token_texts(FakeTokenizer(), ["   "], 5),
            lambda: build_exact_token_texts(FakeTokenizer(), ["aaaa", "aaaa"], 4),
            lambda: _image_metadata(b"not-an-image"),
        ):
            with self.assertRaises(ArtifactValidationError):
                fn()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(ArtifactValidationError):
                select_mmmu_images(root / "missing")
            empty_dir = root / "empty"
            empty_dir.mkdir()
            with self.assertRaises(ArtifactValidationError):
                select_mmmu_images(empty_dir)

            mmmu_dir = root / "mmmu"
            mmmu_dir.mkdir()
            pq.write_table(pa.Table.from_pylist([{"id": "0", "text": "no-img"}]), mmmu_dir / "no_img.parquet")
            pq.write_table(
                pa.Table.from_pylist([
                    {"id": "1", "image_1": {"bytes": b"", "path": ""}},
                    {"id": "2", "image_1": {"bytes": b"corrupt", "path": ""}},
                    {"id": "3", "image_1": {"bytes": _png_bytes((64, 64)), "path": "small.png"}},
                ]),
                mmmu_dir / "wrong_res.parquet",
            )
            with self.assertRaises(ArtifactValidationError):
                select_mmmu_images(mmmu_dir, scenarios=("unknown",))
            with self.assertRaises(ArtifactValidationError) as miss_err:
                select_mmmu_images(mmmu_dir, scenarios=(SINGLE_1080P,))
            self.assertIn(SINGLE_1080P, str(miss_err.exception))

            bad_pq = root / "bad_pq"
            bad_pq.mkdir()
            (bad_pq / "broken.parquet").write_bytes(b"not parquet")
            with self.assertRaises(ArtifactValidationError):
                select_mmmu_images(bad_pq, scenarios=(SINGLE_1080P,))

            gsm = root / "gsm.jsonl"
            gsm.write_text(json.dumps({"question": "same question text"}) + "\n" + json.dumps({"question": "same question text"}) + "\n", encoding="utf-8")
            for kwargs in (
                {"gsm8k_path": gsm, "request_count": 0},
                {"gsm8k_path": root / "no.jsonl", "request_count": 1},
                {"gsm8k_path": gsm, "request_count": 5},
                {"gsm8k_path": gsm, "request_count": 2},
            ):
                with self.assertRaises(ArtifactValidationError):
                    prepare_multimodal_datasets(tokenizer_path="t", mmmu_parquet_dir=mmmu_dir, output_dir=root / "o", **kwargs)

            with self.assertRaises(ArtifactValidationError):
                report_performance(root / "no_csv")
            bad_perf = root / "bad_perf"
            _write_perf_csv(bad_perf, SINGLE_1080P, include_metrics=False)
            with self.assertRaises(ArtifactValidationError) as perf_err:
                report_performance(bad_perf, SINGLE_1080P)
            self.assertIn("ITL", str(perf_err.exception))


if __name__ == "__main__":
    unittest.main()

import asyncio
import base64
import json
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from datasets import Dataset
from mmengine.config import ConfigDict
from PIL import Image

from ais_bench.benchmark.configs.datasets.mmmu_pro.mmmu_pro_kvv_gen import mmmu_pro_datasets
from ais_bench.benchmark.configs.models.vllm_api.vllm_api_mmmu_pro_kvv import models
from ais_bench.benchmark.datasets.mmmu_pro_kvv import (
    MMMUProKVVDataset,
    MMMUProKVVEvaluator,
    _KVVOutputHandler,
)
from ais_bench.benchmark.models.output import RequestOutput
from ais_bench.benchmark.registry import ICL_PROMPT_TEMPLATES
from ais_bench.benchmark.tasks.openicl_eval import OpenICLEvalTask
from ais_bench.benchmark.utils.config import build_model_from_cfg


def sample():
    return {
        "id": "test_subject_1",
        "subject": "History",
        "question": "Compare <image 2> to <image 1>.",
        "options": "['red', 'green', 'blue']",
        "answer": " b ",
        **{f"image_{i}": None for i in range(1, 8)},
    }


class TestMMMUProKVVDataset(unittest.TestCase):
    @patch("ais_bench.benchmark.datasets.mmmu_pro_kvv.load_dataset")
    def test_official_split_and_chat_body(self, load):
        # Use real PIL objects and the actual template / client, without any network.
        row = sample()
        row["image_1"] = Image.new("RGBA", (2, 3), "red")
        row["image_7"] = Image.new("RGB", (3, 4), "blue")
        load.return_value = Dataset.from_list([row])
        cfg = mmmu_pro_datasets[0]
        dataset = MMMUProKVVDataset.load(cfg["path"], revision=cfg["revision"])
        load.assert_called_once_with("MMMU/MMMU_Pro", "standard (10 options)", split="test", revision=cfg["revision"])
        item = dataset[0]
        self.assertEqual(
            item["answer"],
            {"id": "test_subject_1", "subject": "History", "options": ["red", "green", "blue"], "answer": "B"},
        )
        self.assertNotIn("pred_postprocessor", cfg["eval_cfg"])
        template = ICL_PROMPT_TEMPLATES.build(cfg["infer_cfg"]["prompt_template"])
        model_cfg = ConfigDict(models[0], model="offline")
        model_cfg.type = f"{model_cfg.type.__module__}.{model_cfg.type.__name__}"
        api = build_model_from_cfg(model_cfg)
        prompt = api.parse_template(template.generate_item(item), mode="gen")
        body = asyncio.run(api.get_request_body(prompt, api.max_out_len, RequestOutput(False)))

        self.assertEqual(body["model"], "offline")
        self.assertTrue(body["stream"])
        self.assertEqual(body["stream_options"], {"include_usage": True})
        self.assertEqual(body["max_tokens"], 98304)
        self.assertEqual(body["temperature"], 1.0)
        self.assertEqual(body["top_p"], 0.95)
        self.assertEqual(body["reasoning_effort"], "max")
        self.assertNotIn("ignore_eos", body)
        self.assertEqual(len(body["messages"]), 1)
        self.assertEqual(body["messages"][0]["role"], "user")
        parts = body["messages"][0]["content"]
        self.assertEqual([p["type"] for p in parts], ["image_url", "image_url", "text"])
        for part, size in zip(parts, [(2, 3), (3, 4)]):
            url = part["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            self.assertEqual(part["image_url"]["detail"], "auto")
            with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
                self.assertEqual(image.format, "JPEG")
                self.assertEqual(image.size, size)
        self.assertEqual(
            parts[-1]["text"],
            (
                "Compare <image 2> to <image 1>.\nA. red\nB. green\nC. blue\n\n"
                "Answer the following multiple-choice question. The last line of your response should be of "
                "the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. "
                "Think step by step before answering."
            ),
        )

    @patch("ais_bench.benchmark.datasets.mmmu_pro_kvv.load_dataset")
    def test_local_snapshot_and_variable_choices(self, load):
        short = sample()
        long = dict(short, id="twelve", options=str(list(range(12))), answer="L")
        load.return_value = Dataset.from_list([short, long])
        data = MMMUProKVVDataset.load("/local/snapshot")
        load.assert_called_once_with("/local/snapshot", "standard (10 options)", split="test", revision=None)
        self.assertIn("L. 11\n\n", data[1]["content"])
        result = MMMUProKVVEvaluator().score(["Answer: B", "Answer: L"], data["answer"])
        self.assertEqual(result["kvv_accuracy"], 1.0)
        self.assertEqual(result["random_fallbacks"], 0)


class TestMMMUProKVVEvaluator(unittest.TestCase):
    def setUp(self):
        self.evaluator = MMMUProKVVEvaluator()
        self.ref = {"id": "demo", "answer": "B", "options": ["red", "green", "blue", "yellow"]}

    @patch("ais_bench.benchmark.tasks.openicl_eval.build_dataset_from_cfg")
    @patch("ais_bench.benchmark.datasets.mmmu_pro_kvv.random.choice", return_value="B")
    def test_dump_eval_details_preserves_sample_ids_and_fallback(self, choose, build_dataset):
        refs = [dict(self.ref, id=name) for name in ("direct", "missing", "guessed")]
        build_dataset.return_value.test = Dataset.from_dict(
            {"answer": refs, "subdivision": ["test"] * 3, "idx": [0, 1, 2]}
        )
        dataset = ConfigDict(mmmu_pro_datasets[0])
        dataset.type = MMMUProKVVDataset.__name__
        with TemporaryDirectory() as root:
            cfg = ConfigDict(
                models=[{"abbr": "offline"}],
                datasets=[[dataset]],
                work_dir=root,
                cli_args={},
                eval={"runner": {"task": {"dump_details": True}}},
            )
            path = Path(root, "predictions", "offline", "mmmu_pro_kvv.jsonl")
            path.parent.mkdir(parents=True)
            with path.open("w", encoding="utf-8") as stream:
                for i, text in [(2, "unknown"), (0, "Answer: B")]:
                    row = {"id": i, "success": True, "origin_prompt": "question", "prediction": text, "content": text}
                    stream.write(json.dumps(row) + "\n")
            OpenICLEvalTask(cfg).run(None)
            result = json.loads(Path(root, "results", "offline", "mmmu_pro_kvv.json").read_text(encoding="utf-8"))
        choose.assert_called_once()
        self.assertEqual((result["scored"], result["failed"], result["random_fallbacks"]), (2, 1, 1))
        details = result["details"]
        for i, ref in enumerate(refs):
            self.assertEqual(details[str(i)]["id"], ref["id"])
            self.assertIs(details[str(i)]["fallback"], i == 2)
        self.assertEqual(details["2"]["correct"], [True])

    def test_kvv_parser_order_and_ties(self):
        cases = [
            ("Answer: A\nAnswer: B", "B"),
            ("(A) earlier, Answer: B", "B"),
            ("Answer: B (High confidence)", "B"),
            ("Only choice (D) is plausible. I concur.", "D"),
            ("Considering (B) and (C), I prefer (B).", "B"),
            ("Choice C or A would work", "A"),
            ("I think B. is right", "B"),
            ("C. then B. looks good", "B"),
            ("the first is red and the second is GREEN", "B"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                result = self.evaluator.score([text], [self.ref])
                self.assertEqual(result["details"][0]["pred"], expected)
                self.assertEqual(result["random_fallbacks"], 0)

    def test_mixed_reasoning_keeps_raw_completion_for_every_row(self):
        handler = _KVVOutputHandler()
        rows = []
        for reasoning, content in [("", "Answer: B\n"), ("Answer: A", "(B)"), ("Answer: D", "")]:
            output = RequestOutput(False)
            output.content = content
            output.reasoning_content = reasoning
            rows.append(handler.get_prediction_result(output))
        self.assertEqual([row["content"] for row in rows], ["Answer: B\n", "(B)", ""])
        self.assertIn("Answer: A", rows[1]["prediction"])

    @patch("ais_bench.benchmark.datasets.mmmu_pro_kvv.random.choice", return_value="B")
    def test_random_fallback_uses_only_actual_options(self, choose):
        result = self.evaluator.score(["Answer: Z"], [self.ref])
        choose.assert_called_once_with(["A", "B", "C", "D"])
        self.assertEqual(result["random_fallbacks"], 1)
        self.assertTrue(result["details"][0]["fallback"])
        self.assertEqual(result["kvv_stderr"], 0.0)

    @patch("ais_bench.benchmark.datasets.mmmu_pro_kvv.random.choice", return_value="A")
    def test_content_failures_and_standard_error(self, choose):
        result = self.evaluator.score(
            ["reasoning says A", "reasoning says B", ""],
            [self.ref] * 3,
            content=["Answer: B", "", None],
            success=[True, True, None],
        )
        choose.assert_called_once()
        self.assertEqual(result["accuracy"], 50.0)
        self.assertEqual(result["kvv_accuracy"], 0.5)
        self.assertAlmostEqual(result["kvv_stderr"], 0.5)
        self.assertEqual((result["scored"], result["failed"]), (2, 1))
        self.assertIsNone(result["details"][2]["pred"])
        self.assertIn("error", self.evaluator.score([""], [self.ref], success=[False]))

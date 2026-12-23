"""MMMU-Pro standard (10 options), aligned with Kimi Vendor Verifier.

Prompt and answer parsing adapted from MoonshotAI/Kimi-Vendor-Verifier
at 28399351e21dfb5ed94d509c7fb1874b1fea7d20, mmmu_pro_vision.py.
Copyright (c) 2026 Moonshot AI. MIT, see Third_Party_Open_Source_Software_Notice.
"""

import ast
import base64
import random
import string
from io import BytesIO
from math import sqrt
from statistics import stdev

from datasets import load_dataset

from ais_bench.benchmark.datasets.base import BaseDataset
from ais_bench.benchmark.datasets.utils.datasets import get_content_str, get_data_path
from ais_bench.benchmark.openicl import BaseEvaluator
from ais_bench.benchmark.openicl.icl_inferencer import GenInferencer
from ais_bench.benchmark.openicl.icl_inferencer.output_handler.gen_inferencer_output_handler import (
    GenInferencerOutputHandler,
)
from ais_bench.benchmark.registry import ICL_EVALUATORS, ICL_INFERENCERS, LOAD_DATASET

_DATASET = "MMMU/MMMU_Pro"
_SUBSET = "standard (10 options)"
_INSTRUCTION = (
    "Answer the following multiple-choice question. The last line of your response should be of "
    "the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. "
    "Think step by step before answering."
)


def _image_url(image):
    if not isinstance(image, (str, bytes)):
        if image.mode in ("RGBA", "P"):
            image = image.convert("RGB")
        buffer = BytesIO()
        image.save(buffer, format="JPEG")
        image = buffer.getvalue()
    if isinstance(image, bytes):
        image = base64.b64encode(image).decode("ascii")
    if not image:
        raise ValueError("Empty MMMU-Pro image")
    return f"data:image/jpeg;base64,{image}"


def _prepare_sample(row, index):
    options = row["options"]
    if isinstance(options, str):
        options = ast.literal_eval(options)
    if not isinstance(options, (list, tuple)) or not 1 <= len(options) <= 26:
        raise ValueError(f"Invalid MMMU-Pro options at row {index}")
    # The official 10c split also contains shorter lists and a 12-option question.
    options = [str(option) for option in options]
    lines = "\n".join(f"{letter}. {text}" for letter, text in zip(string.ascii_uppercase, options))
    prompt = f"{row['question']}\n{lines}\n\n{_INSTRUCTION}"

    # Keep <image N> markers in the question. KVV puts all images before the text.
    parts = []
    for i in range(1, 8):
        image = row[f"image_{i}"]
        if image is not None:
            parts.append({"type": "image_url", "image_url": _image_url(image)})
    parts.append({"type": "text", "text": prompt})
    return {
        "content": get_content_str(parts),
        "answer": {
            "id": str(row.get("id", index)),
            "options": options,
            "answer": row["answer"].strip().upper(),
            "subject": row.get("subject", ""),
        },
    }


@LOAD_DATASET.register_module()
class MMMUProKVVDataset(BaseDataset):
    """Load the official Hugging Face split or a local snapshot of that repo."""

    @staticmethod
    def load(path=_DATASET, revision=None):
        if path != _DATASET:
            path = get_data_path(path)
        data = load_dataset(path, _SUBSET, split="test", revision=revision)
        return data.map(
            _prepare_sample,
            with_indices=True,
            remove_columns=data.column_names,
            writer_batch_size=16,
        )


class _KVVOutputHandler(GenInferencerOutputHandler):
    def get_prediction_result(self, output, *args, **kwargs):
        result = super().get_prediction_result(output, *args, **kwargs)
        # OpenICLEvalTask takes the columns from the first row. Keep the raw
        # completion available even when only later rows include reasoning.
        result["content"] = getattr(output, "content", result["prediction"])
        request = getattr(output, "extra_details_data", {}).get("kvv_request")
        if request:
            result["kvv_request"] = request
        return result


@ICL_INFERENCERS.register_module()
class MMMUProKVVGenInferencer(GenInferencer):
    """Keep the final message separate from reasoning for KVV scoring."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.output_handler = _KVVOutputHandler(
            perf_mode=self.perf_mode,
            save_every=self.save_every,
            response_anomaly_enabled=self.response_anomaly_enabled,
            response_anomaly_payload_storage=self.response_anomaly_payload_storage,
        )


def _parse_choice(response, choices):
    """Return the KVV match, leaving random fallback to the scorer for reporting."""
    _, marker, suffix = response.rpartition("Answer:")
    if marker:
        matches = [key for key in choices if key in suffix]
        if len(matches) == 1:
            return matches[0]

    for char in ",.!?;:'":
        response = response.strip(char)
    response = f" {response} "
    # KVV looks for a trailing space or dot, but ranks both using space-delimited
    # occurrences. max() keeps the first candidate on ties, as in numpy.argmax.
    for pattern, rank in (("({})", "({})"), ("{} ", " {} "), ("{}.", " {} ")):
        matches = [key for key in choices if pattern.format(key) in response]
        if matches:
            return max(matches, key=lambda key: response.rfind(rank.format(key)))

    if len(response.split()) > 5:
        lower = response.lower()
        matches = [key for key, option in choices.items() if option.lower() in lower]
        if matches:
            return max(matches, key=lambda key: lower.rfind(choices[key].lower()))
    return None


@ICL_EVALUATORS.register_module()
class MMMUProKVVEvaluator(BaseEvaluator):
    """Single-epoch KVV accuracy and standard error, plus AISBench percent accuracy."""

    def score(self, predictions, references, content=None, success=None):
        if len(predictions) != len(references):
            raise ValueError("MMMU-Pro prediction and reference counts differ")
        scores = []
        details = []
        fallbacks = 0
        for i, (prediction, ref) in enumerate(zip(predictions, references)):
            detail = {"id": ref["id"], "answer": ref["answer"], "pred": None, "correct": False, "fallback": False}
            details.append(detail)
            # OpenICLEvalTask inserts placeholders for failed requests. An actual
            # empty completion, in contrast, still goes through KVV's parser.
            if success is not None and not success[i]:
                continue
            if content is not None and content[i] is not None:
                prediction = content[i]
            choices = dict(zip(string.ascii_uppercase, ref["options"]))
            selected = _parse_choice(prediction, choices)
            if selected is None:
                selected = random.choice(list(choices))
                detail["fallback"] = True
                fallbacks += 1
            correct = selected == ref["answer"]
            detail.update(pred=selected, correct=correct)
            scores.append(int(correct))

        if not scores:
            return {"error": "No successful MMMU-Pro requests to score"}
        accuracy = sum(scores) / len(scores)
        return {
            "accuracy": 100 * accuracy,
            "kvv_accuracy": accuracy,
            "kvv_stderr": stdev(scores) / sqrt(len(scores)) if len(scores) > 1 else 0.0,
            "scored": len(scores),
            "failed": len(details) - len(scores),
            "random_fallbacks": fallbacks,
            "details": details,
        }

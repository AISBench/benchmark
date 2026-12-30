import csv
import os
import re
from typing import Dict, List, Optional

from datasets import Dataset

from ais_bench.benchmark.datasets.base import BaseDataset
from ais_bench.benchmark.datasets.utils.datasets import get_data_path
from ais_bench.benchmark.datasets.utils.llm_judge import LLMJudgeDataset
from ais_bench.benchmark.openicl.icl_evaluator import BaseEvaluator
from ais_bench.benchmark.registry import ICL_EVALUATORS, LOAD_DATASET


SIMPLEQA_VERIFIED_FIELDS = [
    "original_index",
    "problem",
    "answer",
    "topic",
    "answer_type",
    "multi_step",
    "requires_reasoning",
    "urls",
]

GRADE_TO_LABEL = {
    "A": "correct",
    "B": "incorrect",
    "C": "not_attempted",
    "CORRECT": "correct",
    "INCORRECT": "incorrect",
    "NOT_ATTEMPTED": "not_attempted",
    "NOT ATTEMPTED": "not_attempted",
}

_GRADE_FIELD_PATTERN = re.compile(
    r"^\s*(?:the\s+)?(?:grade|answer|verdict|judg(?:e)?ment|final\s+answer)\s*"
    r"(?:(?:is)\b\s*[:：]?|[:：])\s*"
    r"([ABC]|CORRECT|INCORRECT|NOT[ _]ATTEMPTED)\s*[.。]?\s*$",
    re.IGNORECASE,
)

_GRADE_LETTER_WORD_PATTERN = re.compile(
    r"^\s*([ABC])\s*[:：]\s*"
    r"(CORRECT|INCORRECT|NOT[ _]ATTEMPTED)\s*[.。]?\s*$",
    re.IGNORECASE,
)


def parse_grade(response: str) -> Optional[str]:
    """Parse a SimpleQA Verified judge response into a grade label.

    The official judge prompt asks for one of the letters ``A``, ``B`` or ``C``.
    Some compatible judge models return the full grade words instead, so both
    forms are accepted. If the response contains conflicting grades, the
    response is treated as unparsable rather than guessing.

    Returns:
        ``"correct"``, ``"incorrect"``, ``"not_attempted"`` or ``None``.
    """
    if not isinstance(response, str):
        return None
    text = response.strip()
    if not text:
        return None

    exact = text.strip(" \t\r\n`'\".,:;!?()[]{}").upper().replace("  ", " ")
    if exact in GRADE_TO_LABEL:
        return GRADE_TO_LABEL[exact]

    # Accept single letters and full grade words only as a complete answer or
    # as an explicit grade field. This avoids treating articles such as the
    # "a" in "I need a reference." as a grade, and avoids accepting negated
    # or ambiguous text such as "the answer is not correct".
    field_match = _GRADE_FIELD_PATTERN.match(text)
    if field_match:
        return GRADE_TO_LABEL[field_match.group(1).upper()]

    letter_word_match = _GRADE_LETTER_WORD_PATTERN.match(text)
    if letter_word_match:
        letter_grade = GRADE_TO_LABEL[letter_word_match.group(1).upper()]
        word_grade = GRADE_TO_LABEL[letter_word_match.group(2).upper()]
        if letter_grade == word_grade:
            return letter_grade
    return None


def compute_metrics(grades: List[Optional[str]]) -> Dict[str, float]:
    """Compute the official SimpleQA Verified metrics.

    Unparsable judge responses are counted as ``not_attempted``, matching the
    reference implementation's fallback. ``parse_error_rate`` is reported as a
    separate diagnostic and is not an official benchmark metric.
    """
    total = len(grades)
    normalized = [grade if grade is not None else "not_attempted" for grade in grades]
    correct = normalized.count("correct")
    incorrect = normalized.count("incorrect")
    not_attempted = normalized.count("not_attempted")
    parse_errors = sum(1 for grade in grades if grade is None)

    attempted = correct + incorrect
    accuracy = 100.0 * correct / total if total else 0.0
    accuracy_given_attempted = (
        100.0 * correct / attempted if attempted else 0.0
    )
    f1 = (
        2.0 * accuracy * accuracy_given_attempted
        / (accuracy + accuracy_given_attempted)
        if accuracy + accuracy_given_attempted
        else 0.0
    )

    return {
        "accuracy": accuracy,
        "accuracy_given_attempted": accuracy_given_attempted,
        "f1": f1,
        "incorrect_rate": 100.0 * incorrect / total if total else 0.0,
        "not_attempted_rate": 100.0 * not_attempted / total if total else 0.0,
        "parse_error_rate": 100.0 * parse_errors / total if total else 0.0,
    }


@LOAD_DATASET.register_module()
class SimpleQAVerifiedDataset(BaseDataset):
    """SimpleQA Verified dataset loader."""

    @staticmethod
    def load(path, **kwargs):
        resolved_path = get_data_path(path)
        if not os.path.exists(resolved_path):
            raise FileNotFoundError(
                f"SimpleQA Verified csv file not found: {resolved_path}"
            )

        samples = []
        seen_original_indexes = {}
        with open(resolved_path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames or []
            missing = {"problem", "answer"} - set(fieldnames)
            if missing:
                raise ValueError(
                    "SimpleQA Verified csv is missing required columns: "
                    + ", ".join(sorted(missing))
                )
            for row in reader:
                if None in row:
                    raise ValueError(
                        f"SimpleQA Verified csv row {reader.line_num} "
                        "has extra column(s) beyond the header"
                    )
                missing_fields = [
                    field
                    for field in ("problem", "answer")
                    if row.get(field) is None or not row.get(field).strip()
                ]
                if missing_fields:
                    raise ValueError(
                        f"SimpleQA Verified csv row {reader.line_num} is missing "
                        "required field(s): " + ", ".join(missing_fields)
                    )
                sample = {
                    field: row.get(field) or "" for field in SIMPLEQA_VERIFIED_FIELDS
                }
                original_index = sample["original_index"].strip()
                if original_index:
                    if original_index in seen_original_indexes:
                        raise ValueError(
                            f"SimpleQA Verified csv row {reader.line_num} has "
                            f"duplicate original_index {original_index} "
                            f"(first seen at row "
                            f"{seen_original_indexes[original_index]})"
                        )
                    seen_original_indexes[original_index] = reader.line_num
                samples.append(sample)

        if not samples:
            raise ValueError("SimpleQA Verified csv is empty")
        return Dataset.from_list(samples)


@LOAD_DATASET.register_module()
class SimpleQAVerifiedJDGDataset(LLMJudgeDataset):
    """Judge-stage dataset wrapper for SimpleQA Verified."""

    def _get_dataset_class(self):
        return SimpleQAVerifiedDataset

    def _modify_dataset_item(self, dataset_item, pred_item):
        super()._modify_dataset_item(dataset_item, pred_item)
        # AISBench stores reasoning_content + content in ``prediction`` while
        # keeping the API's final ``content`` separately. The official
        # SimpleQA Verified evaluation grades the final answer only, so prefer
        # ``content`` when it is available.
        final_content = pred_item.get("content")
        if final_content is not None:
            dataset_item["model_answer"] = final_content


@ICL_EVALUATORS.register_module()
class SimpleQAVerifiedJudgeEvaluator(BaseEvaluator):
    """Evaluator for SimpleQA Verified judge-model predictions."""

    def score(self, predictions, references, content=None):
        if len(predictions) != len(references):
            return {"error": "predictions and references have different length"}
        if content is not None and len(content) != len(predictions):
            return {"error": "predictions and content have different length"}

        if content is None:
            judge_outputs = predictions
        else:
            judge_outputs = [
                final if final is not None else prediction
                for prediction, final in zip(predictions, content)
            ]
        grades = [parse_grade(output) for output in judge_outputs]
        results = compute_metrics(grades)
        normalized = [
            grade if grade is not None else "not_attempted" for grade in grades
        ]
        results["details"] = [
            {
                "pred": judge_output,
                "answer": reference,
                "grade": grade,
                "correct": grade == "correct",
                "parsed": parsed is not None,
            }
            for judge_output, reference, grade, parsed in zip(
                judge_outputs, references, normalized, grades
            )
        ]
        return results

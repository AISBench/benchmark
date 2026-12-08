"""Regression tests for OCRBench V2 answer normalization.

The ``normalize_answer_value`` helper lives in the lightweight
``ocrbench_v2_utils`` module (no jieba/nltk/apted/zss deps) so these tests run
in CI. The end-to-end ``vqa_evaluation*`` functions stay behind an availability
guard because they require the heavy dataset deps.
"""

import unittest

try:
    import numpy as np
except ImportError:
    np = None

from ais_bench.benchmark.datasets.ocrbench_v2_utils import normalize_answer_value

try:
    from ais_bench.benchmark.datasets.ocrbench_v2 import (
        cn_vqa_evaluation,
        vqa_evaluation,
        vqa_evaluation_case_sensitive,
    )

    OCRBENCH_AVAILABLE = True
except ImportError:
    OCRBENCH_AVAILABLE = False


class TestNormalizeAnswerValue(unittest.TestCase):
    def test_none_and_nan_become_empty(self):
        self.assertEqual(normalize_answer_value(None), "")
        self.assertEqual(normalize_answer_value(float("nan")), "")
        if np is not None:
            self.assertEqual(normalize_answer_value(np.nan), "")

    def test_bytes_decoded(self):
        self.assertEqual(normalize_answer_value(b"paris"), "paris")

    def test_numeric_to_str(self):
        self.assertEqual(normalize_answer_value(42), "42")
        self.assertEqual(normalize_answer_value(3.14), "3.14")
        if np is not None:
            self.assertEqual(normalize_answer_value(np.int64(7)), "7")

    def test_str_unchanged(self):
        self.assertEqual(normalize_answer_value("hello"), "hello")


@unittest.skipUnless(OCRBENCH_AVAILABLE, "ocrbench_v2 optional deps not installed")
class TestEmptyAnswerScoresZero(unittest.TestCase):
    """None/NaN/empty answers must score 0, not 1 (the `"" in predict` trap)."""

    def test_vqa_evaluation_none_answer(self):
        self.assertEqual(vqa_evaluation("the answer is paris", [None]), 0)

    def test_vqa_evaluation_nan_answer(self):
        self.assertEqual(vqa_evaluation("the answer is paris", [float("nan")]), 0)

    def test_vqa_evaluation_empty_string_answer(self):
        self.assertEqual(vqa_evaluation("the answer is paris", [""]), 0)

    def test_vqa_evaluation_case_sensitive_none_answer(self):
        self.assertEqual(vqa_evaluation_case_sensitive("the answer is Paris", [None]), 0)

    def test_cn_vqa_evaluation_none_answer(self):
        self.assertEqual(cn_vqa_evaluation("答案是巴黎", [None]), 0)

    def test_vqa_evaluation_non_list_empty_answer(self):
        # Non-list branch: empty answers string must return 0, not 1.
        self.assertEqual(vqa_evaluation("the answer is paris", ""), 0)

    def test_cn_vqa_evaluation_non_list_match(self):
        # Non-list branch: a real match must score 1 (also exercises the
        # fixed `len(answers.split(","))` reference, previously `answer`).
        self.assertEqual(cn_vqa_evaluation("巴黎", "巴黎"), 1)

    def test_cn_vqa_evaluation_non_list_four_items_exact_match(self):
        # Per C-k-Y review: a 4-comma-item scalar answer used to score 0
        # because the scalar branch only scored <4 items. After unifying the
        # scalar path onto the single-element-list logic, an exact 4-item
        # match must score 1, matching the list form.
        s = "甲,乙,丙,丁"
        self.assertEqual(cn_vqa_evaluation(s, s), 1)
        self.assertEqual(cn_vqa_evaluation(s, [s]), 1)

    def test_valid_answer_still_scores_one(self):
        # Regression guard: a real match must still score 1 after the empty-skip.
        self.assertEqual(vqa_evaluation("the answer is paris", ["paris"]), 1)


if __name__ == "__main__":
    unittest.main()

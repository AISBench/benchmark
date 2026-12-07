"""Regression tests for _normalize_answer_value and empty-answer scoring.

Covers the chen-meraklis review: None/NaN/bytes answers must not score 1 via
the `"" in predict` always-True path. The dataset module has heavy optional
deps (nltk/zss/apted); skip the whole module if it cannot be imported.
"""

import unittest

try:
    import numpy as np
except ImportError:
    np = None

try:
    from ais_bench.benchmark.datasets.ocrbench_v2 import (
        _normalize_answer_value,
        cn_vqa_evaluation,
        vqa_evaluation,
        vqa_evaluation_case_sensitive,
    )

    OCRBENCH_AVAILABLE = True
except ImportError:
    OCRBENCH_AVAILABLE = False


@unittest.skipUnless(OCRBENCH_AVAILABLE, "ocrbench_v2 optional deps not installed")
class TestNormalizeAnswerValue(unittest.TestCase):
    def test_none_and_nan_become_empty(self):
        self.assertEqual(_normalize_answer_value(None), "")
        self.assertEqual(_normalize_answer_value(float("nan")), "")
        if np is not None:
            self.assertEqual(_normalize_answer_value(np.nan), "")

    def test_bytes_decoded(self):
        self.assertEqual(_normalize_answer_value(b"paris"), "paris")

    def test_numeric_to_str(self):
        self.assertEqual(_normalize_answer_value(42), "42")
        self.assertEqual(_normalize_answer_value(3.14), "3.14")
        if np is not None:
            self.assertEqual(_normalize_answer_value(np.int64(7)), "7")

    def test_str_unchanged(self):
        self.assertEqual(_normalize_answer_value("hello"), "hello")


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

    def test_valid_answer_still_scores_one(self):
        # Regression guard: a real match must still score 1 after the empty-skip.
        self.assertEqual(vqa_evaluation("the answer is paris", ["paris"]), 1)


if __name__ == "__main__":
    unittest.main()

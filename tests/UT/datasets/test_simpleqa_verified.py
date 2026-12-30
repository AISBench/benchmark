import csv
import os
import tempfile
import unittest
from unittest.mock import patch

from ais_bench.benchmark.datasets.simpleqa_verified import (
    SimpleQAVerifiedDataset,
    SimpleQAVerifiedJDGDataset,
    SimpleQAVerifiedJudgeEvaluator,
    compute_metrics,
    parse_grade,
)


class TestParseGrade(unittest.TestCase):
    def test_letter_grades(self):
        self.assertEqual(parse_grade("A"), "correct")
        self.assertEqual(parse_grade("B"), "incorrect")
        self.assertEqual(parse_grade("C"), "not_attempted")

    def test_full_word_grades(self):
        self.assertEqual(parse_grade("CORRECT"), "correct")
        self.assertEqual(parse_grade("INCORRECT"), "incorrect")
        self.assertEqual(parse_grade("NOT_ATTEMPTED"), "not_attempted")
        self.assertEqual(parse_grade("not attempted"), "not_attempted")

    def test_grade_with_surrounding_text(self):
        self.assertEqual(parse_grade("The answer is A."), "correct")
        self.assertEqual(parse_grade("A: CORRECT"), "correct")

    def test_lowercase_article_is_not_a_grade(self):
        self.assertIsNone(parse_grade("I need a reference."))
        self.assertIsNone(parse_grade("I need an A."))

    def test_negated_or_ambiguous_grade_text_is_not_a_grade(self):
        self.assertIsNone(parse_grade("The answer is not correct."))
        self.assertIsNone(parse_grade("The answer is A or B."))
        self.assertIsNone(parse_grade("A: INCORRECT"))

    def test_conflicting_or_empty_grades(self):
        self.assertIsNone(parse_grade("A or B"))
        self.assertIsNone(parse_grade(""))
        self.assertIsNone(parse_grade("no grade"))
        self.assertIsNone(parse_grade(None))


class TestComputeMetrics(unittest.TestCase):
    def test_mixed_grades(self):
        result = compute_metrics(
            ["correct", "incorrect", "not_attempted", "correct"]
        )
        self.assertAlmostEqual(result["accuracy"], 50.0)
        self.assertAlmostEqual(result["accuracy_given_attempted"], 66.6666667)
        self.assertAlmostEqual(result["f1"], 57.1428571)
        self.assertAlmostEqual(result["incorrect_rate"], 25.0)
        self.assertAlmostEqual(result["not_attempted_rate"], 25.0)
        self.assertAlmostEqual(result["parse_error_rate"], 0.0)

    def test_no_attempted_answers(self):
        result = compute_metrics(["not_attempted"])
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["accuracy_given_attempted"], 0.0)
        self.assertEqual(result["f1"], 0.0)
        self.assertEqual(result["not_attempted_rate"], 100.0)

    def test_unparsable_grade_is_not_attempted(self):
        result = compute_metrics([None, "correct"])
        self.assertAlmostEqual(result["accuracy"], 50.0)
        self.assertAlmostEqual(result["accuracy_given_attempted"], 100.0)
        self.assertAlmostEqual(result["f1"], 66.6666667)
        self.assertAlmostEqual(result["parse_error_rate"], 50.0)
        self.assertAlmostEqual(result["not_attempted_rate"], 50.0)

    def test_empty(self):
        result = compute_metrics([])
        for key in (
            "accuracy",
            "accuracy_given_attempted",
            "f1",
            "incorrect_rate",
            "not_attempted_rate",
            "parse_error_rate",
        ):
            self.assertEqual(result[key], 0.0)


class TestSimpleQAVerifiedJudgeEvaluator(unittest.TestCase):
    def test_score(self):
        evaluator = SimpleQAVerifiedJudgeEvaluator()
        result = evaluator.score(
            predictions=["A", "B", "C"],
            references=["u1", "u2", "u3"],
        )
        self.assertAlmostEqual(result["accuracy"], 33.3333333)
        self.assertAlmostEqual(result["accuracy_given_attempted"], 50.0)
        self.assertAlmostEqual(result["f1"], 40.0)
        self.assertEqual(
            [detail["grade"] for detail in result["details"]],
            ["correct", "incorrect", "not_attempted"],
        )

    def test_dump_eval_details_preserves_scored_text_and_references(self):
        from ais_bench.benchmark.tasks.openicl_eval import OpenICLEvalTask

        evaluator = SimpleQAVerifiedJudgeEvaluator()
        predictions = ["A", "A"]
        references = ["Gold-0", "Gold-1"]
        test_set = [{"subdivision": "simpleqa", "idx": i} for i in range(2)]
        result = evaluator.evaluate(
            1, 1, test_set, predictions=predictions, references=references,
            content=["C", None],
        )
        self.assertEqual(result["accuracy"], 50.0)
        pred_dicts = [
            {"origin_prompt": f"Prompt-{i}", "prediction": prediction}
            for i, prediction in enumerate(predictions)
        ]
        details = OpenICLEvalTask.format_details(
            evaluator, predictions, [], references, result["details"],
            None, pred_dicts,
        )
        self.assertEqual(details.pop("type"), "GEN")
        self.assertEqual(len(details), 2)
        for i, (grade_text, correct) in enumerate([("C", False), ("A", True)]):
            detail = details[str(i)]
            self.assertEqual(detail["origin_prediction"], predictions[i])
            self.assertEqual(detail["predictions"], [grade_text])
            self.assertEqual(detail["references"], [references[i]])
            self.assertEqual(detail["correct"], [correct])

    def test_score_with_unparsable_prediction(self):
        evaluator = SimpleQAVerifiedJudgeEvaluator()
        result = evaluator.score(
            predictions=["A", "invalid"],
            references=["u1", "u2"],
        )
        self.assertAlmostEqual(result["parse_error_rate"], 50.0)
        self.assertFalse(result["details"][1]["parsed"])
        self.assertEqual(result["details"][1]["grade"], "not_attempted")

    def test_score_prefers_final_content_over_reasoning_prediction(self):
        evaluator = SimpleQAVerifiedJudgeEvaluator()
        result = evaluator.score(
            predictions=["reasoning mentioning A and B, final C", "reasoning A"],
            references=["u1", "u2"],
            content=["C", "A"],
        )
        self.assertEqual(
            [detail["grade"] for detail in result["details"]],
            ["not_attempted", "correct"],
        )
        self.assertEqual(result["parse_error_rate"], 0.0)
        self.assertEqual(
            [detail["pred"] for detail in result["details"]], ["C", "A"]
        )

    def test_length_mismatch(self):
        evaluator = SimpleQAVerifiedJudgeEvaluator()
        self.assertIn(
            "error",
            evaluator.score(predictions=["A"], references=["u1", "u2"]),
        )

    def test_content_length_mismatch(self):
        evaluator = SimpleQAVerifiedJudgeEvaluator()
        result = evaluator.score(
            predictions=["A", "B"],
            references=["u1", "u2"],
            content=["A"],
        )
        self.assertEqual(
            result, {"error": "predictions and content have different length"}
        )


class TestSimpleQAVerifiedJDGDataset(unittest.TestCase):
    def test_prefer_final_content(self):
        judge_dataset = SimpleQAVerifiedJDGDataset.__new__(
            SimpleQAVerifiedJDGDataset
        )
        item = {}
        pred = {
            "id": 0,
            "uid": "u1",
            "prediction": "reasoning ... A",
            "content": "B",
        }
        judge_dataset._modify_dataset_item(item, pred)
        self.assertEqual(item["model_answer"], "B")

    def test_fallback_to_prediction_without_content(self):
        judge_dataset = SimpleQAVerifiedJDGDataset.__new__(
            SimpleQAVerifiedJDGDataset
        )
        item = {}
        pred = {"id": 0, "prediction": "A"}
        judge_dataset._modify_dataset_item(item, pred)
        self.assertEqual(item["model_answer"], "A")


class TestSimpleQAVerifiedDataset(unittest.TestCase):
    def _write_csv(self, path, fieldnames, rows):
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_load(self, _mock_get_path):
        fieldnames = [
            "original_index",
            "problem",
            "answer",
            "topic",
            "answer_type",
            "multi_step",
            "requires_reasoning",
            "urls",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "simpleqa_verified.csv")
            self._write_csv(
                csv_path,
                fieldnames,
                [
                    {
                        "original_index": "5",
                        "problem": "How much money was ordered?",
                        "answer": "120,000 euros",
                        "topic": "Politics",
                        "answer_type": "Number",
                        "multi_step": "True",
                        "requires_reasoning": "False",
                        "urls": "https://example.com/a,https://example.com/b",
                    },
                    {
                        "original_index": "8",
                        "problem": "Who was the former Prime Minister?",
                        "answer": "Johanna Sigurdardottir",
                        "topic": "Politics",
                        "answer_type": "Person",
                        "multi_step": "True",
                        "requires_reasoning": "False",
                        "urls": "https://example.com/c",
                    },
                ],
            )
            dataset = SimpleQAVerifiedDataset.load(csv_path)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0]["problem"], "How much money was ordered?")
            self.assertEqual(dataset[0]["answer"], "120,000 euros")
            self.assertEqual(dataset[0]["urls"], "https://example.com/a,https://example.com/b")
            self.assertEqual(dataset[1]["original_index"], "8")

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_missing_file(self, _mock_get_path):
        with self.assertRaises(FileNotFoundError):
            SimpleQAVerifiedDataset.load("does-not-exist.csv")

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_missing_required_columns(self, _mock_get_path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "bad.csv")
            self._write_csv(csv_path, ["problem"], [{"problem": "Q"}])
            with self.assertRaises(ValueError):
                SimpleQAVerifiedDataset.load(csv_path)

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_short_row_missing_answer(self, _mock_get_path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "short.csv")
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                f.write("problem,answer\nWhat is the answer?\n")
            with self.assertRaises(ValueError) as ctx:
                SimpleQAVerifiedDataset.load(csv_path)
            self.assertIn("row 2", str(ctx.exception))
            self.assertIn("answer", str(ctx.exception))

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_quoted_comma_vs_surplus_columns(self, _mock_get_path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "commas.csv")
            self._write_csv(
                csv_path, ["problem", "answer"],
                [{"problem": "What is 1,000 plus 1?", "answer": "1001"}],
            )
            dataset = SimpleQAVerifiedDataset.load(csv_path)
            self.assertEqual(dataset[0]["problem"], "What is 1,000 plus 1?")
            self.assertEqual(dataset[0]["answer"], "1001")

            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                f.write("problem,answer\nWhat is 1,000 plus 1?,1001\n")
            with self.assertRaisesRegex(ValueError, r"row 2.*extra column"):
                SimpleQAVerifiedDataset.load(csv_path)

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_blank_required_field(self, _mock_get_path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "blank.csv")
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                f.write("problem,answer\nWhat is the answer?,\n")
            with self.assertRaises(ValueError) as ctx:
                SimpleQAVerifiedDataset.load(csv_path)
            self.assertIn("row 2", str(ctx.exception))
            self.assertIn("answer", str(ctx.exception))

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_empty_csv(self, _mock_get_path):
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "empty.csv")
            with open(csv_path, "w", encoding="utf-8", newline="") as f:
                f.write("problem,answer\n")
            with self.assertRaisesRegex(ValueError, "empty"):
                SimpleQAVerifiedDataset.load(csv_path)

    @patch(
        "ais_bench.benchmark.datasets.simpleqa_verified.get_data_path",
        side_effect=lambda path: path,
    )
    def test_duplicate_original_index(self, _mock_get_path):
        fieldnames = [
            "original_index",
            "problem",
            "answer",
            "topic",
            "answer_type",
            "multi_step",
            "requires_reasoning",
            "urls",
        ]
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "duplicate.csv")
            self._write_csv(
                csv_path,
                fieldnames,
                [
                    {
                        "original_index": "5",
                        "problem": "Q1",
                        "answer": "A1",
                        "topic": "",
                        "answer_type": "",
                        "multi_step": "",
                        "requires_reasoning": "",
                        "urls": "",
                    },
                    {
                        "original_index": "5",
                        "problem": "Q2",
                        "answer": "A2",
                        "topic": "",
                        "answer_type": "",
                        "multi_step": "",
                        "requires_reasoning": "",
                        "urls": "",
                    },
                ],
            )
            with self.assertRaises(ValueError) as ctx:
                SimpleQAVerifiedDataset.load(csv_path)
            self.assertIn("row 3", str(ctx.exception))
            self.assertIn("duplicate original_index", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

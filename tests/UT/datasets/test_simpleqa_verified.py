import csv
import json

import pytest
from mmengine.config import ConfigDict

from ais_bench.benchmark.datasets.simpleqa_verified import (
    SimpleQAVerifiedDataset,
    SimpleQAVerifiedEvaluator,
    SimpleQAVerifiedJudgeDataset,
)
from ais_bench.benchmark.summarizers.default import DefaultSummarizer
from ais_bench.benchmark.tasks.openicl_eval import OpenICLEvalTask


@pytest.fixture
def data_file(tmp_path):
    path = tmp_path / "simpleqa_verified.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["original_index", "problem", "answer"]
        )
        writer.writeheader()
        writer.writerow(
            {"original_index": "5", "problem": "Question?", "answer": "Target"}
        )
    return path


def test_dataset_reader_expect_valid_test_and_empty_train(data_file):
    dataset = SimpleQAVerifiedDataset(
        path=str(data_file),
        judge_infer_cfg={},
        reader_cfg={"input_columns": ["problem"], "output_column": "answer"},
    )
    assert len(dataset.test) == 1
    assert len(dataset.train) == 0
    assert dataset.test[0]["answer"] == "Target"


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{}],
        [{"original_index": "1", "problem": "", "answer": "a"}],
        [{"original_index": "1", "problem": "q", "answer": "a"}] * 2,
    ],
)
def test_invalid_data_expect_value_error(tmp_path, rows):
    path = tmp_path / "data.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        SimpleQAVerifiedDataset.load(str(path))


@pytest.mark.parametrize(
    "text,grade",
    [
        ("A", "A"),
        ("B", "B"),
        ("C", "C"),
        ("CORRECT", "A"),
        ("INCORRECT", "B"),
        ("NOT_ATTEMPTED", "C"),
        ("not attempted", "C"),
        (" B\n", "B"),
        ("A or B", None),
        ("probably correct", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_grade_expect_exact_label(text, grade):
    assert SimpleQAVerifiedEvaluator.parse_grade(text) == grade


def test_metrics_expect_official_f1():
    result = SimpleQAVerifiedEvaluator().score(
        ["A", "B", "C", "A"], ["0", "1", "2", "3"]
    )
    assert result["accuracy"] == 0.5
    assert result["accuracy_given_attempted"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(4 / 7)
    assert result["incorrect"] == 0.25
    assert result["not_attempted"] == 0.25
    assert SimpleQAVerifiedEvaluator().score(["C"], ["0"])["f1"] == 0
    assert "error" in SimpleQAVerifiedEvaluator().score(["invalid"], ["0"])
    assert "error" in SimpleQAVerifiedEvaluator().score([], [])
    assert "error" in SimpleQAVerifiedEvaluator().score(["A"], [])


def test_score_missing_uuid_expect_no_answer_as_uuid():
    evaluator = SimpleQAVerifiedEvaluator()
    result = evaluator.score(["A"], ["Gold"])
    assert result["details"][0]["model_pred_uuid"] is None
    assert "error" in evaluator.score(["A"], ["Gold"], gold=[])


def test_judge_merge_expect_matching_uuid_and_prompt(data_file):
    judge = object.__new__(SimpleQAVerifiedJudgeDataset)
    row = judge._process_single_item(
        [{"problem": "q", "answer": "gold"}],
        {"id": 0, "uuid": "uuid", "prediction": "candidate"},
    )
    assert row["model_pred_uuid"] == "uuid"
    assert "Gold target: gold" in row["judge_prompt"]
    assert "Predicted answer: candidate" in row["judge_prompt"]
    assert judge._get_dataset_class() is SimpleQAVerifiedDataset


def test_public_config_expect_constructible_components(data_file):
    from pathlib import Path

    from mmengine.config import Config

    from ais_bench.benchmark.utils.config.build import build_dataset_from_cfg

    path = (
        Path(__file__).resolve().parents[3]
        / "ais_bench/benchmark/configs/datasets/simpleqa_verified/simpleqa_verified_gen_0_shot_chat.py"
    )
    cfg = Config.fromfile(str(path))["simpleqa_verified_datasets"][0]
    assert cfg["type"] is SimpleQAVerifiedDataset
    assert cfg["path"] == "ais_bench/datasets/simpleqa_verified"
    cfg["path"] = str(data_file)
    dataset = build_dataset_from_cfg(cfg)
    assert dataset.test[0]["problem"] == "Question?"
    assert cfg["reader_cfg"]["input_columns"] == ["problem"]
    assert cfg["reader_cfg"]["output_column"] == "answer"
    for infer in (cfg["infer_cfg"], cfg["judge_infer_cfg"]):
        prompt_cfg = dict(infer["prompt_template"])
        prompt_type = prompt_cfg.pop("type")
        prompt_type(**prompt_cfg)
    evaluator_cfg = dict(cfg["eval_cfg"]["evaluator"])
    evaluator_type = evaluator_cfg.pop("type")
    assert evaluator_type(**evaluator_cfg).score(["A"], ["uuid"])["f1"] == 1
    assert cfg["judge_infer_cfg"]["judge_model"]["model"] == "gpt-4.1"


@pytest.mark.parametrize(
    "row",
    [
        None,
        [],
        3,
        {"original_index": True, "problem": "q", "answer": "a"},
        {"original_index": 1, "problem": 3, "answer": "a"},
        {"original_index": 1, "problem": "q", "answer": False},
    ],
)
def test_malformed_record_expect_value_error(tmp_path, row):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        SimpleQAVerifiedDataset.load(str(path))


def test_jsonl_metadata_expect_preserved(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(
        json.dumps(
            {"original_index": 7, "problem": "q", "answer": "a", "topic": "science"}
        )
        + "\n",
        encoding="utf-8",
    )
    result = SimpleQAVerifiedDataset.load(str(path))["test"][0]
    assert result == {
        "original_index": "7",
        "problem": "q",
        "answer": "a",
        "topic": "science",
    }


def test_jsonl_late_metadata_expect_all_columns(tmp_path):
    path = tmp_path / "data.jsonl"
    rows = [
        {"original_index": 1, "problem": "q1", "answer": "a", "year": 2020},
        {"original_index": 2, "problem": "q2", "answer": "b", "topic": "science"},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    dataset = SimpleQAVerifiedDataset.load(str(path))["test"]
    assert dataset["topic"] == [None, "science"]
    assert dataset["year"] == [2020, None]


def _run_eval(tmp_path, grades, dump_details):
    source = tmp_path / "data.csv"
    source.write_text(
        "original_index,problem,answer\n0,Q0,Gold-0\n1,Q1,Gold-1\n", encoding="utf-8"
    )
    dataset = {
        "type": "SimpleQAVerifiedDataset",
        "abbr": "simpleqa-verified-judge",
        "path": str(source),
        "reader_cfg": {"input_columns": ["problem"], "output_column": "answer"},
        "infer_cfg": {"inferencer": {"type": "GenInferencer"}},
        "eval_cfg": {"evaluator": {"type": "SimpleQAVerifiedEvaluator"}},
    }
    cfg = ConfigDict(
        models=[{"abbr": "model"}],
        datasets=[[dataset]],
        work_dir=str(tmp_path),
        cli_args={},
        eval={"runner": {"task": {"dump_details": dump_details}}},
    )
    # JudgeInfer restores model IDs but may write records in a different order.
    predictions = tmp_path / "predictions/model/simpleqa-verified-judge.jsonl"
    predictions.parent.mkdir(parents=True)
    with predictions.open("w", encoding="utf-8") as handle:
        for i in (1, 0):
            record = {
                "id": i,
                "uuid": f"judge-{i}",
                "gold": f"uuid-{i}",
                "origin_prompt": f"prompt-{i}",
                "prediction": grades[i],
            }
            handle.write(json.dumps(record) + "\n")
    OpenICLEvalTask(cfg).run(None)
    output = tmp_path / "results/model/simpleqa-verified-judge.json"
    summary_cfg = ConfigDict(
        models=cfg.models, datasets=[dataset], work_dir=str(tmp_path)
    )
    _, parsed, _, _ = DefaultSummarizer(summary_cfg)._pick_up_results()
    return json.loads(output.read_text(encoding="utf-8")), parsed["model"]


def test_eval_valid_judge_expect_uuid_and_correctness(tmp_path):
    result, summary = _run_eval(tmp_path, ["A", "C"], dump_details=True)
    assert summary["simpleqa-verified-judge"]["accuracy"] == 0.5
    assert result["accuracy"] == 0.5
    assert result["type"] == "GEN"
    for i, grade in enumerate(["A", "C"]):
        detail = result["details"][str(i)]
        assert detail["model_pred_uuid"] == [f"uuid-{i}"]
        assert detail["references"] == [f"Gold-{i}"]
        assert detail["predictions"] == [grade]
        assert detail["correct"] == [i == 0]


def test_eval_valid_judge_without_dump_expect_metrics_only(tmp_path):
    result, _ = _run_eval(tmp_path, ["B", "A"], dump_details=False)
    assert result["accuracy"] == 0.5
    assert "details" not in result
    assert "diagnostics" not in result


@pytest.mark.parametrize("dump_details", [False, True])
def test_eval_invalid_judge_expect_diagnostics_only(tmp_path, dump_details):
    result, summary = _run_eval(tmp_path, ["A", "?"], dump_details)
    assert summary == {}
    assert result["error"]
    assert set(result) == {"error", "diagnostics"}
    assert result["diagnostics"] == [
        {
            "invalid_judge_count": 1,
            "details": [{"model_pred_uuid": "uuid-1", "judge_output": "?"}],
        }
    ]

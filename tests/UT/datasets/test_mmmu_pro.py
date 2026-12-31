import base64
import hashlib
import json
import unittest
from importlib import import_module
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch, MagicMock

import pandas as pd
import numpy as np
from datasets import Dataset
from PIL import Image, features

from ais_bench.benchmark.datasets.mmmu_pro import (
    cot_postproc,
    MMMUProEvaluator,
    MMMUProCotEvaluator,
    MMMUProOptions10Dataset,
    MMMUProVisionDataset,
    IMAGE_MAP_LEN,
    ANSWER_STR_LEN,
)
from ais_bench.benchmark.registry import ICL_EVALUATORS


IM_END_TAG = "</im_end>"


class TestConstants(unittest.TestCase):
    def test_image_map_len(self):
        self.assertEqual(IMAGE_MAP_LEN, 64)

    def test_answer_str_len(self):
        self.assertEqual(ANSWER_STR_LEN, 7)


class TestCotPostproc(unittest.TestCase):
    def test_single_answer(self):
        response = "Let me think step by step.\nAnswer: B"
        result = cot_postproc(response)
        self.assertEqual(result, " B")

    def test_single_answer_with_extra_text(self):
        response = "Some reasoning here.\nMore reasoning.\nAnswer: C"
        result = cot_postproc(response)
        self.assertEqual(result, " C")

    def test_multiple_answers_returns_raw(self):
        response = "Answer: A\nAnother line\nAnswer: B"
        result = cot_postproc(response)
        self.assertEqual(result, response)

    def test_no_answer_line_returns_raw(self):
        response = "Just some text without answer"
        result = cot_postproc(response)
        self.assertEqual(result, response)

    def test_empty_string(self):
        response = ""
        result = cot_postproc(response)
        self.assertEqual(result, "")

    def test_whitespace_only(self):
        response = "   \n  \n  "
        result = cot_postproc(response)
        self.assertEqual(result, "   \n  \n  ")

    def test_answer_with_leading_trailing_whitespace(self):
        response = "  A\n  \nAnswer: A"
        result = cot_postproc(response)
        self.assertEqual(result, "A")

    def test_answer_with_multiple_uppercase(self):
        response = "Some reasoning\nAnswer: AB"
        result = cot_postproc(response)
        self.assertEqual(result, " AB")

    def test_answer_with_no_uppercase(self):
        response = "Some reasoning\nAnswer: 42"
        result = cot_postproc(response)
        self.assertEqual(result, "A")

    def test_answer_line_at_end(self):
        response = "Step 1\nStep 2\nAnswer: D"
        result = cot_postproc(response)
        self.assertEqual(result, " D")

    def test_answer_with_extra_text_after(self):
        response = "Thinking...\nAnswer: E\nMore text"
        result = cot_postproc(response)
        self.assertEqual(result, " E")

    def test_lowercase_not_detected(self):
        response = "reasoning\nAnswer: a"
        result = cot_postproc(response)
        self.assertEqual(result, "A")

    def test_surrounding_text_with_same_letter(self):
        response = "The answer is clearly A because...\nAnswer: A"
        result = cot_postproc(response)
        self.assertEqual(result, "A")


class TestMMMUProEvaluator(unittest.TestCase):
    def _make_ref(self, choices, answer, category):
        return json.dumps([choices, answer, category])

    def test_length_mismatch(self):
        evaluator = MMMUProEvaluator()
        result = evaluator.score(["A"], [self._make_ref({}, "A", "c"), self._make_ref({}, "B", "c")])
        self.assertIn("error", result)
        self.assertIn("length", result["error"])

    def test_correct_prediction(self):
        evaluator = MMMUProEvaluator()
        choices = {"A": "apple", "B": "banana", "C": "cherry"}
        ref = self._make_ref(choices, "A", "fruit")
        result = evaluator.score(["A"], [ref])
        self.assertAlmostEqual(result["Overall"], 100.0)
        self.assertAlmostEqual(result["fruit"], 100.0)
        self.assertTrue(result["details"][0]["correct"])

    def test_incorrect_prediction(self):
        evaluator = MMMUProEvaluator()
        choices = {"A": "apple", "B": "banana", "C": "cherry"}
        ref = self._make_ref(choices, "A", "fruit")
        result = evaluator.score(["B"], [ref])
        self.assertAlmostEqual(result["Overall"], 0.0)
        self.assertAlmostEqual(result["fruit"], 0.0)
        self.assertFalse(result["details"][0]["correct"])

    def test_multiple_categories(self):
        evaluator = MMMUProEvaluator()
        ref1 = self._make_ref({"A": "cat", "B": "dog"}, "A", "animals")
        ref2 = self._make_ref({"A": "red", "B": "blue"}, "B", "colors")
        ref3 = self._make_ref({"A": "x", "B": "y"}, "B", "animals")
        result = evaluator.score(["A", "B", "B"], [ref1, ref2, ref3])
        self.assertAlmostEqual(result["Overall"], 100.0)
        self.assertAlmostEqual(result["animals"], 100.0)
        self.assertAlmostEqual(result["colors"], 100.0)

    def test_special_character_cleaning(self):
        evaluator = MMMUProEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        pred_with_special = "A<|im_end|>"
        result = evaluator.score([pred_with_special], [ref])
        self.assertAlmostEqual(result["Overall"], 100.0)
        self.assertTrue(result["details"][0]["correct"])

    def test_details_structure(self):
        evaluator = MMMUProEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        result = evaluator.score(["A"], [ref])
        detail = result["details"][0]
        self.assertIn("pred", detail)
        self.assertIn("answer", detail)
        self.assertIn("correct", detail)
        self.assertEqual(detail["pred"], "A")
        self.assertEqual(detail["answer"], ref)
        self.assertTrue(detail["correct"])

    def test_overall_key_present(self):
        evaluator = MMMUProEvaluator()
        choices = {"A": "a", "B": "b"}
        ref = self._make_ref(choices, "A", "cat")
        result = evaluator.score(["A"], [ref])
        self.assertIn("Overall", result)
        self.assertIn("details", result)
        self.assertIn("cat", result)

    def test_result_keys_sorted(self):
        evaluator = MMMUProEvaluator()
        refs = [
            self._make_ref({"A": "z", "B": "y"}, "A", "zebra"),
            self._make_ref({"A": "a", "B": "b"}, "A", "apple"),
        ]
        result = evaluator.score(["A", "A"], refs)
        keys = [k for k in result.keys() if k not in ("Overall", "details")]
        self.assertEqual(keys, sorted(keys))

    def test_mixed_correct_incorrect(self):
        evaluator = MMMUProEvaluator()
        choices = {"A": "x", "B": "y"}
        ref1 = self._make_ref(choices, "A", "cat")
        ref2 = self._make_ref(choices, "B", "cat")
        ref3 = self._make_ref(choices, "A", "dog")
        result = evaluator.score(["A", "A", "B"], [ref1, ref2, ref3])
        self.assertAlmostEqual(result["Overall"], 100 * 1 / 3)
        self.assertAlmostEqual(result["cat"], 50.0)
        self.assertAlmostEqual(result["dog"], 0.0)


class TestMMMUProCotEvaluator(unittest.TestCase):
    def _make_ref(self, choices, answer, category):
        return json.dumps([choices, answer, category])

    def test_length_mismatch(self):
        evaluator = MMMUProCotEvaluator()
        result = evaluator.score(["A"], [self._make_ref({}, "A", "c"), self._make_ref({}, "B", "c")])
        self.assertIn("error", result)

    def test_cot_single_answer_correct(self):
        evaluator = MMMUProCotEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        pred = "Let me think...\nAnswer: A"
        result = evaluator.score([pred], [ref])
        self.assertAlmostEqual(result["Overall"], 100.0)
        self.assertTrue(result["details"][0]["correct"])

    def test_cot_single_answer_incorrect(self):
        evaluator = MMMUProCotEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        pred = "Let me think...\nAnswer: B"
        result = evaluator.score([pred], [ref])
        self.assertAlmostEqual(result["Overall"], 0.0)
        self.assertFalse(result["details"][0]["correct"])

    def test_cot_no_answer_line_falls_back(self):
        evaluator = MMMUProCotEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        pred = "Just apple"
        result = evaluator.score([pred], [ref])
        self.assertIn("details", result)
        self.assertIn("Overall", result)

    def test_cot_special_character_cleaning(self):
        evaluator = MMMUProCotEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        pred = "Reasoning\nAnswer: A" + IM_END_TAG
        result = evaluator.score([pred], [ref])
        self.assertAlmostEqual(result["Overall"], 100.0)

    def test_cot_multiple_categories(self):
        evaluator = MMMUProCotEvaluator()
        ref1 = self._make_ref({"A": "x", "B": "y"}, "A", "cat")
        ref2 = self._make_ref({"A": "x", "B": "y"}, "B", "dog")
        result = evaluator.score(["Think\nAnswer: A", "Think\nAnswer: B"], [ref1, ref2])
        self.assertAlmostEqual(result["Overall"], 100.0)
        self.assertAlmostEqual(result["cat"], 100.0)
        self.assertAlmostEqual(result["dog"], 100.0)

    def test_cot_details_structure(self):
        evaluator = MMMUProCotEvaluator()
        choices = {"A": "apple", "B": "banana"}
        ref = self._make_ref(choices, "A", "fruit")
        result = evaluator.score(["Reasoning\nAnswer: A"], [ref])
        detail = result["details"][0]
        self.assertIn("pred", detail)
        self.assertIn("answer", detail)
        self.assertIn("correct", detail)

    def test_cot_result_keys_sorted(self):
        evaluator = MMMUProCotEvaluator()
        refs = [
            self._make_ref({"A": "z", "B": "y"}, "A", "zebra"),
            self._make_ref({"A": "a", "B": "b"}, "A", "apple"),
        ]
        result = evaluator.score(["Answer: A", "Answer: A"], refs)
        keys = [k for k in result.keys() if k not in ("Overall", "details")]
        self.assertEqual(keys, sorted(keys))


@patch("ais_bench.benchmark.datasets.mmmu_pro.split_MMMU", side_effect=lambda x: x)
@patch("ais_bench.benchmark.datasets.mmmu_pro.build_choices", return_value={"A": "apple", "B": "banana"})
@patch("ais_bench.benchmark.datasets.mmmu_pro.get_content_str", side_effect=lambda x: "mock_content")
@patch("ais_bench.benchmark.datasets.mmmu_pro.dump_image", return_value=["/fake/img.png"])
@patch("ais_bench.benchmark.datasets.mmmu_pro.pd.read_csv")
@patch("ais_bench.benchmark.datasets.mmmu_pro.get_data_path", return_value="/fake/path.tsv")
class TestMMMUProOptions10DatasetLoad(unittest.TestCase):

    def _make_df(self, extra_cols=None):
        data = {
            "index": [1, 2],
            "question": ["What is this?", "What is that?"],
            "A": ["apple", "cat"],
            "B": ["banana", "dog"],
            "answer": ["A", "B"],
            "category": ["fruit", "animal"],
            "image": ["base64data1", "base64data2"],
        }
        if extra_cols:
            data.update(extra_cols)
        return pd.DataFrame(data)

    def test_basic_load(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProOptions10Dataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)
        self.assertIn("content", ds.column_names)
        self.assertIn("answer", ds.column_names)

    def test_load_with_hint(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df(extra_cols={"hint": ["hint1", "hint2"]})
        ds = MMMUProOptions10Dataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_load_with_cot(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProOptions10Dataset.load("/fake/path.tsv", is_cot=True)
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_load_with_image_path_column(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        df = self._make_df(extra_cols={"image_path": ["/path/a.png", "/path/b.png"]})
        mock_csv.return_value = df
        ds = MMMUProOptions10Dataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_answer_json_format(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProOptions10Dataset.load("/fake/path.tsv")
        for item in ds:
            parsed = json.loads(item["answer"])
            self.assertIsInstance(parsed, list)
            self.assertEqual(len(parsed), 3)
            self.assertIsInstance(parsed[0], dict)
            self.assertIsInstance(parsed[1], str)
            self.assertIsInstance(parsed[2], str)

    def test_dump_image_called(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        MMMUProOptions10Dataset.load("/fake/path.tsv")
        self.assertEqual(mock_dump.call_count, 2)

    def test_list_image_path(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_dump.return_value = ["/fake/img1.png", "/fake/img2.png"]
        mock_csv.return_value = self._make_df()
        ds = MMMUProOptions10Dataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_file_not_found(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.side_effect = Exception("file not found")
        with self.assertRaises(FileNotFoundError):
            MMMUProOptions10Dataset.load("/nonexistent/path.tsv")


@patch("ais_bench.benchmark.datasets.mmmu_pro.split_MMMU", side_effect=lambda x: x)
@patch("ais_bench.benchmark.datasets.mmmu_pro.build_choices", return_value={"A": "apple", "B": "banana"})
@patch("ais_bench.benchmark.datasets.mmmu_pro.get_content_str", side_effect=lambda x: "mock_content")
@patch("ais_bench.benchmark.datasets.mmmu_pro.dump_image", return_value=["/fake/img.png"])
@patch("ais_bench.benchmark.datasets.mmmu_pro.pd.read_csv")
@patch("ais_bench.benchmark.datasets.mmmu_pro.get_data_path", return_value="/fake/path.tsv")
class TestMMMUProVisionDatasetLoad(unittest.TestCase):

    def _make_df(self, extra_cols=None):
        data = {
            "index": [1, 2],
            "question": ["What is this?", "What is that?"],
            "A": ["apple", "cat"],
            "B": ["banana", "dog"],
            "answer": ["A", "B"],
            "category": ["fruit", "animal"],
            "image": ["x" * 65, "x" * 65],
        }
        if extra_cols:
            data.update(extra_cols)
        return pd.DataFrame(data)

    def test_basic_load(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProVisionDataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)
        self.assertIn("content", ds.column_names)
        self.assertIn("answer", ds.column_names)

    def test_load_with_cot(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProVisionDataset.load("/fake/path.tsv", is_cot=True)
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_load_with_image_path_column(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        df = self._make_df(extra_cols={"image_path": ["/path/a.png", "/path/b.png"]})
        mock_csv.return_value = df
        ds = MMMUProVisionDataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_answer_json_format(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProVisionDataset.load("/fake/path.tsv")
        for item in ds:
            parsed = json.loads(item["answer"])
            self.assertIsInstance(parsed, list)
            self.assertEqual(len(parsed), 3)

    def test_dump_image_called(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        MMMUProVisionDataset.load("/fake/path.tsv")
        self.assertEqual(mock_dump.call_count, 2)

    def test_list_image_path(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_dump.return_value = ["/fake/img1.png", "/fake/img2.png"]
        mock_csv.return_value = self._make_df()
        ds = MMMUProVisionDataset.load("/fake/path.tsv")
        self.assertIsInstance(ds, Dataset)
        self.assertEqual(len(ds), 2)

    def test_vision_prompt_without_cot(self, mock_path, mock_csv, mock_dump, mock_content, mock_build, mock_split):
        mock_csv.return_value = self._make_df()
        ds = MMMUProVisionDataset.load("/fake/path.tsv", is_cot=False)
        self.assertIsInstance(ds, Dataset)


class TestOfficialMMMUPro(unittest.TestCase):

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.standard = self.root / 'standard (10 options)'
        self.standard.mkdir()
        self.image = self._image()

    @staticmethod
    def _image(fmt='PNG', color='red'):
        buf = BytesIO()
        Image.new('RGB', (2, 2), color=color).save(buf, format=fmt)
        return {'path': 'ignored.png', 'bytes': buf.getvalue()}

    def _write(self, directory, rows, name='test-00000-of-00001.parquet'):
        pd.DataFrame(rows).to_parquet(directory / name, index=False)

    def _row(self, sample_id, count, answer):
        return dict(id=sample_id, subject='Test', options=str([f'opt{i}' for i in range(count)]),
                    answer=answer, question='See <image 1>', image_1=self.image)

    def test_preserve_official_labels_and_variable_choices(self):
        rows = [self._row('validation_Design_15', 10, 'D'),
                self._row('validation_Art_Theory_4', 10, 'H'),
                self._row('short', 4, 'C'), self._row('long', 12, 'L')]
        self._write(self.standard, rows)
        (self.root / 'MMMU_Pro_10c.tsv').write_text('obsolete', encoding='utf-8')
        ds = MMMUProOptions10Dataset.load(str(self.root), is_cot=True)
        self.assertEqual(list(ds['id']), [r['id'] for r in rows])
        self.assertEqual(list(json.loads(ds[2]['answer'])[0]), list('ABCD'))
        self.assertIn('L. opt11', ds[3]['content'])
        scores = MMMUProCotEvaluator().score(['Answer: D', 'Answer: H', 'Answer: C', 'Answer: L'],
                                            list(ds['answer']))
        self.assertEqual(scores['Overall'], 100)
        self.assertEqual(MMMUProEvaluator().score(['C', 'C'], list(ds['answer'])[:2])['Overall'], 0)

    def test_all_configs_extract_only_current_choices(self):
        path = self.root / 'legacy.tsv'
        row = dict(index='0', image=base64.b64encode(self.image['bytes']).decode('ascii'),
                   question='Q', answer='B', category='Test')
        row.update({letter: f'opt{letter}' for letter in 'ABCDEFGHIJ'})
        pd.DataFrame([row]).to_csv(path, sep='\t', index=False)
        rows = [self._row('short', 4, 'C'), self._row('eleven', 11, 'K'),
                self._row('long-k', 12, 'K'), self._row('long-l', 12, 'L'),
                self._row('invalid', 10, 'A')]
        self._write(self.standard, rows)
        vision = self.root / 'vision'
        vision.mkdir()
        self._write(vision, [dict(r, image=self.image) for r in rows])
        for setting in ('options10', 'vision'):
            for suffix in ('gen', 'cot_gen'):
                task = f'mmmu_pro_{setting}_{suffix}'
                with self.subTest(task=task):
                    module = import_module(f'ais_bench.benchmark.configs.datasets.mmmu_pro.{task}')
                    cfg = module.mmmu_pro_datasets[0]
                    self.assertEqual(cfg['path'], 'ais_bench/datasets/mmmu_pro')
                    loader = cfg['type']
                    legacy = loader.load(str(path), is_cot=cfg['is_cot'])
                    official = loader.load(str(self.root), is_cot=cfg['is_cot'])
                    refs = list(legacy['answer']) + list(official['answer'])
                    preds = ['Answer: B\nsee panel K.', 'C (panel J)', 'Answer: K\nsee L.',
                             'Answer: K', 'Answer: L', 'Answer: K']
                    eval_cfg = cfg['eval_cfg']
                    self.assertNotIn('pred_postprocessor', eval_cfg)
                    evaluator = ICL_EVALUATORS.build(eval_cfg['evaluator'])
                    result = evaluator.score(preds, refs)
                    self.assertEqual([d['pred'] for d in result['details']], ['B', 'C', 'K', 'K', 'L', ''])
                    self.assertAlmostEqual(result['Overall'], 100 * 5 / 6)

    def test_vision_uses_embedded_image_only(self):
        vision = self.root / 'vision'
        vision.mkdir()
        self._write(vision, [dict(id='v', subject='Art', image=self.image,
                                  options="['left', 'right']", answer='B')])
        sample = MMMUProVisionDataset.load(str(self.root))[0]
        image = next((vision / 'images').glob('*.png'))
        self.assertEqual(image.read_bytes(), self.image['bytes'])
        self.assertIn(str(image), sample['content'])
        self.assertNotIn('left', sample['content'])
        self.assertEqual(json.loads(sample['answer']), [{'A': 'left', 'B': 'right'}, 'B', 'Art'])

    def test_multi_image_order_and_missing_image(self):
        row = self._row('x', 4, 'A')
        second = self._image(color='blue')
        row.update(question='<image 2> before <image 1>', image_2=second)
        self._write(self.standard, [row])
        content = MMMUProOptions10Dataset.load(str(self.root))[0]['content']
        paths = {p.read_bytes(): str(p) for p in (self.standard / 'images').glob('*')}
        self.assertLess(content.index(paths[second['bytes']]), content.index(paths[self.image['bytes']]))
        row['image_1'] = None
        self._write(self.standard, [row])
        with self.assertRaisesRegex(ValueError, 'image'):
            MMMUProOptions10Dataset.load(str(self.root))

    def test_missing_shard_does_not_fall_back_to_tsv(self):
        self._write(self.standard, [self._row('x', 4, 'A')], 'test-00001-of-00002.parquet')
        (self.root / 'MMMU_Pro_10c.tsv').touch()
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            MMMUProOptions10Dataset.load(str(self.root))

    def test_duplicate_id_and_invalid_answer(self):
        row = self._row('x', 4, 'C')
        self._write(self.standard, [row, row])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            MMMUProOptions10Dataset.load(str(self.root))
        self._write(self.standard, [self._row('x', 4, 'E')])
        with self.assertRaisesRegex(ValueError, 'answer'):
            MMMUProOptions10Dataset.load(str(self.root))

    def _write_tsv(self, path, images):
        rows = [dict(index=key, question='Q', A='a', B='b', answer='B',
                     category='Test', image=image) for key, image in images]
        pd.DataFrame(rows).to_csv(path, sep='\t', index=False)

    def test_shared_tsv_image_with_numeric_index(self):
        encoded = base64.b64encode(self.image['bytes']).decode('ascii')
        path = self.root / 'shared.tsv'
        for loader in (MMMUProOptions10Dataset, MMMUProVisionDataset):
            for key in ('0', '001'):
                with self.subTest(loader=loader, key=key):
                    self._write_tsv(path, [(key, encoded), ('2', key)])
                    ds = loader.load(str(path))
                    self.assertEqual(len(ds), 2)
                    folder = 'options10' if loader == MMMUProOptions10Dataset else 'vision'
                    cache = self.root / f'MMMU_Pro_{folder}_images'
                    self.assertEqual((cache / f'{key}.jpg').read_bytes(), (cache / '2.jpg').read_bytes())
                    (cache / '2.jpg').unlink()

    def test_tsv_conflicting_images_for_same_index(self):
        red = base64.b64encode(self.image['bytes']).decode('ascii')
        blue = base64.b64encode(self._image(color='blue')['bytes']).decode('ascii')
        path = self.root / 'conflict.tsv'
        self._write_tsv(path, [('001', red), ('001', blue)])
        for loader in (MMMUProOptions10Dataset, MMMUProVisionDataset):
            with self.subTest(loader=loader):
                with self.assertRaisesRegex(ValueError, 'Conflicting.*001'):
                    loader.load(str(path))

    def test_tsv_same_image_for_duplicate_index(self):
        encoded = base64.b64encode(self.image['bytes']).decode('ascii')
        path = self.root / 'duplicate.tsv'
        self._write_tsv(path, [('001', encoded), ('001', encoded)])
        for loader in (MMMUProOptions10Dataset, MMMUProVisionDataset):
            with self.subTest(loader=loader):
                self.assertEqual(len(loader.load(str(path))), 2)

    def test_vision_tsv_missing_image_reference(self):
        path = self.root / 'missing.tsv'
        self._write_tsv(path, [('1', '002')])
        with self.assertRaisesRegex(ValueError, 'Missing.*002'):
            MMMUProVisionDataset.load(str(path))

    def test_tsv_image_chain_is_order_independent(self):
        encoded = base64.b64encode(self.image['bytes']).decode('ascii')
        rows = [('1', '2'), ('2', '3'), ('3', encoded)]
        for loader in (MMMUProOptions10Dataset, MMMUProVisionDataset):
            for reverse in (False, True):
                with self.subTest(loader=loader, reverse=reverse):
                    # Separate caches so the first load cannot mask a bad reference.
                    directory = self.root / f'{loader.__name__}-{reverse}'
                    directory.mkdir()
                    path = directory / 'chain.tsv'
                    self._write_tsv(path, rows[::-1] if reverse else rows)
                    self.assertEqual(len(loader.load(str(path))), 3)
                    folder = 'options10' if loader == MMMUProOptions10Dataset else 'vision'
                    cache = directory / f'MMMU_Pro_{folder}_images'
                    for key in ('1', '2'):
                        self.assertEqual((cache / f'{key}.jpg').read_bytes(), (cache / '3.jpg').read_bytes())

    def test_tsv_image_reference_cycles(self):
        path = self.root / 'cycle.tsv'
        for rows in ([('1', '1')], [('1', '2'), ('2', '1')]):
            self._write_tsv(path, rows)
            for loader in (MMMUProOptions10Dataset, MMMUProVisionDataset):
                with self.subTest(loader=loader, rows=rows):
                    with self.assertRaisesRegex(ValueError, 'Cyclic.*1'):
                        loader.load(str(path))

    def test_image_suffix_matches_bytes(self):
        formats = [('JPEG', '.jpg'), ('PNG', '.png'), ('GIF', '.gif'), ('BMP', '.bmp')]
        if features.check('webp'):
            formats.append(('WEBP', '.webp'))
        for fmt, suffix in formats:
            with self.subTest(fmt=fmt):
                row = self._row('x', 4, 'A')
                row['image_1'] = self._image(fmt)
                self._write(self.standard, [row])
                sample = MMMUProOptions10Dataset.load(str(self.root))[0]
                data = row['image_1']['bytes']
                path = self.standard / 'images' / (hashlib.sha256(data).hexdigest() + suffix)
                self.assertIn(str(path), sample['content'])
                self.assertEqual(path.read_bytes(), data)

    def test_rebuild_truncated_cache_and_reuse_intact_image(self):
        self._write(self.standard, [self._row('x', 4, 'A')])
        cache = self.root / 'shared'
        data = self.image['bytes']
        path = cache / (hashlib.sha256(data).hexdigest() + '.png')

        def load_sample():
            return MMMUProOptions10Dataset.load(str(self.root), image_cache_dir=str(cache))[0]

        load_sample()
        for damaged in (b'', data[:-1], data + b'x'):
            with self.subTest(size=len(damaged)):
                path.write_bytes(damaged)
                self.assertIn(str(path), load_sample()['content'])
                self.assertEqual(path.read_bytes(), data)
        with patch('ais_bench.benchmark.datasets.mmmu_pro.NamedTemporaryFile') as tmp:
            self.assertIn(str(path), load_sample()['content'])
            tmp.assert_not_called()

    def test_reject_directory_at_cached_image_path(self):
        vision = self.root / 'vision'
        vision.mkdir()
        self._write(vision, [dict(id='v', subject='Art', image=self.image,
                                  options="['left', 'right']", answer='B')])
        path = vision / 'images' / (hashlib.sha256(self.image['bytes']).hexdigest() + '.png')
        path.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'regular file'):
            MMMUProVisionDataset.load(str(self.root))
        self.assertTrue(path.is_dir())

    def test_vision_preserves_jpeg_compatible_mpo(self):
        vision = self.root / 'vision'
        vision.mkdir()
        buf = BytesIO()
        Image.new('RGB', (3, 3), 'red').save(
            buf, format='MPO', save_all=True, append_images=[Image.new('RGB', (3, 3), 'blue')])
        data = buf.getvalue()
        self._write(vision, [dict(id='v', subject='Test', image={'bytes': data},
                                  options="['a', 'b']", answer='B')])
        sample = MMMUProVisionDataset.load(str(self.root))[0]
        path = vision / 'images' / (hashlib.sha256(data).hexdigest() + '.jpg')
        self.assertIn(str(path), sample['content'])
        self.assertEqual(path.read_bytes(), data)
        with Image.open(path) as image:
            self.assertEqual(image.n_frames, 2)

    def test_unrecognized_image_is_not_written_as_png(self):
        row = self._row('x', 4, 'A')
        row['image_1'] = {'bytes': b'not an image'}
        self._write(self.standard, [row])
        with self.assertRaisesRegex(ValueError, 'image'):
            MMMUProOptions10Dataset.load(str(self.root))
        self.assertFalse(list((self.standard / 'images').glob('*')))

    def test_empty_shard_fails_even_when_all_files_exist(self):
        row = self._row('x', 4, 'A')
        self._write(self.standard, [row], 'test-00000-of-00002.parquet')
        empty = 'test-00001-of-00002.parquet'
        pd.DataFrame([row]).iloc[:0].to_parquet(self.standard / empty, index=False)
        with self.assertRaisesRegex(ValueError, empty):
            MMMUProOptions10Dataset.load(str(self.root))

    def test_read_only_source_with_writable_image_cache(self):
        vision = self.root / 'vision'
        vision.mkdir()
        self._write(self.standard, [self._row('x', 4, 'A')])
        self._write(vision, [dict(id='v', subject='Art', image=self.image,
                                  options="['a', 'b']", answer='B')])
        cache = self.root / 'writable' / 'shared'
        mkdir = Path.mkdir

        def guard(path, *args, **kwargs):
            if self.standard in path.parents or vision in path.parents:
                raise PermissionError('read-only source')
            return mkdir(path, *args, **kwargs)

        with patch.object(Path, 'mkdir', guard):
            for loader in (MMMUProOptions10Dataset, MMMUProVisionDataset):
                ds = loader.load(str(self.root), image_cache_dir=str(cache))
                self.assertIn(str(cache), ds[0]['content'])
        self.assertEqual(len(list(cache.glob('*.png'))), 1)
        self.assertFalse((vision / 'images').exists())
        self.assertFalse((self.standard / 'images').exists())

    def test_legacy_directory_and_explicit_tsv(self):
        self.standard.rmdir()
        path = self.root / 'MMMU_Pro_10c.tsv'
        pd.DataFrame([dict(index=0, question='Q', A='left', B='right', answer='B',
                           category='Test', image_path='legacy.png')]).to_csv(path, sep='\t', index=False)
        legacy = MMMUProOptions10Dataset.load(str(self.root))[0]
        self.assertEqual(json.loads(legacy['answer'])[1], 'B')
        self.standard.mkdir()
        self.assertEqual(MMMUProOptions10Dataset.load(str(path))[0], legacy)


if __name__ == '__main__':
    unittest.main()

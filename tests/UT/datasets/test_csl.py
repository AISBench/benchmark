import json
import os
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset

from ais_bench.benchmark.datasets.csl import CslDataset, CslDatasetV2


MODULE = 'ais_bench.benchmark.datasets.csl'


class TestCslDataset(unittest.TestCase):

    def test_load_joins_keywords_with_chinese_comma(self):
        source = Dataset.from_list([
            {
                'abst': '本文介绍人工智能方法。',
                'keyword': ['人工智能', '机器学习', '算法'],
                'label': '1',
            }
        ])
        with patch(f'{MODULE}.get_data_path', return_value='/resolved/csl.json') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = CslDataset.load(path='json', data_files='csl.json')

        mock_get_path.assert_called_once_with('csl.json', local_mode=True)
        mock_load_dataset.assert_called_once_with(path='json', data_files='/resolved/csl.json')
        self.assertEqual(result[0]['keywords'], '人工智能，机器学习，算法')
        self.assertEqual(result[0]['abst'], '本文介绍人工智能方法。')

    def test_load_without_data_files_passes_kwargs_through(self):
        source = Dataset.from_list([
            {'abst': '摘要', 'keyword': ['甲', '乙'], 'label': '0'}
        ])
        with patch(f'{MODULE}.get_data_path') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = CslDataset.load(path='json', split='validation')

        mock_get_path.assert_not_called()
        mock_load_dataset.assert_called_once_with(path='json', split='validation')
        self.assertEqual(result[0]['keywords'], '甲，乙')


class TestCslDatasetV2(unittest.TestCase):

    def test_load_jsonl_joins_keywords_and_maps_labels(self):
        rows = [
            {'abst': '摘要一', 'keyword': ['人工智能', '算法'], 'label': '0'},
            {'abst': '摘要二', 'keyword': ['医学'], 'label': '1'},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'csl.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')

            result = CslDatasetV2.load(path)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['abst'], '摘要一')
        self.assertEqual(result[0]['keywords'], '人工智能，算法')
        self.assertEqual(result[0]['label'], 'A')
        self.assertEqual(result[1]['keywords'], '医学')
        self.assertEqual(result[1]['label'], 'B')


if __name__ == '__main__':
    unittest.main()

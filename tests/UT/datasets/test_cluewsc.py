import json
import os
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset

from ais_bench.benchmark.datasets.cluewsc import CluewscDataset, CluewscDatasetV2


MODULE = 'ais_bench.benchmark.datasets.cluewsc'


class TestCluewscDataset(unittest.TestCase):

    def test_load_replaces_pronoun_and_maps_labels(self):
        source = Dataset.from_list([
            {
                'text': '张三说他赢了',
                'label': 'true',
                'target': {
                    'span1_text': '张三',
                    'span2_text': '他',
                    'span2_index': 3,
                },
            },
            {
                'text': '李四说她输了',
                'label': 'false',
                'target': {
                    'span1_text': '李四',
                    'span2_text': '她',
                    'span2_index': 3,
                },
            },
        ])
        with patch(f'{MODULE}.get_data_path',
                   return_value='/resolved/cluewsc.json') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = CluewscDataset.load(path='json', data_files='cluewsc.json')

        mock_get_path.assert_called_once_with('cluewsc.json', local_mode=True)
        mock_load_dataset.assert_called_once_with(path='json', data_files='/resolved/cluewsc.json')
        self.assertEqual(result[0]['new_text'], '张三说张三赢了')
        self.assertEqual(result[0]['answer'], 1)
        self.assertEqual(result[0]['span1'], '张三')
        self.assertEqual(result[0]['span2'], '他')
        self.assertNotIn('target', result[0])
        self.assertEqual(result[1]['new_text'], '李四说李四输了')
        self.assertEqual(result[1]['answer'], 0)

    def test_load_without_data_files_passes_kwargs_through(self):
        source = Dataset.from_list([
            {
                'text': '张三说他赢了',
                'label': 'true',
                'target': {'span1_text': '张三', 'span2_text': '他', 'span2_index': 3},
            }
        ])
        with patch(f'{MODULE}.get_data_path') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = CluewscDataset.load(path='json', split='train')

        mock_get_path.assert_not_called()
        mock_load_dataset.assert_called_once_with(path='json', split='train')
        self.assertEqual(result[0]['new_text'], '张三说张三赢了')


class TestCluewscDatasetV2(unittest.TestCase):

    def test_load_jsonl_maps_labels_to_choices(self):
        rows = [
            {
                'text': '张三说他赢了',
                'label': 'true',
                'target': {'span1_text': '张三', 'span2_text': '他', 'span2_index': 3},
            },
            {
                'text': '李四说她输了',
                'label': 'false',
                'target': {'span1_text': '李四', 'span2_text': '她', 'span2_index': 3},
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'cluewsc.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')

            result = CluewscDatasetV2.load(path)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['span1'], '张三')
        self.assertEqual(result[0]['span2'], '他')
        self.assertEqual(result[0]['text'], '张三说他赢了')
        self.assertEqual(result[0]['label'], 'A')
        self.assertEqual(result[1]['span1'], '李四')
        self.assertEqual(result[1]['label'], 'B')


if __name__ == '__main__':
    unittest.main()

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset

from ais_bench.benchmark.datasets.chid import CHIDDataset, CHIDDatasetV2


MODULE = 'ais_bench.benchmark.datasets.chid'


class TestCHIDDataset(unittest.TestCase):

    def test_load_replaces_idiom_with_each_candidate(self):
        source = Dataset.from_list([
            {
                'content': '他说话总是#idiom#，让人信服。',
                'candidates': [
                    '言之凿凿', '天马行空', '循规蹈矩', '水到渠成', '画龙点睛',
                    '掩耳盗铃', '刻舟求剑'
                ],
            }
        ])
        with patch(f'{MODULE}.get_data_path',
                   return_value='/resolved/chid.json') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = CHIDDataset.load(path='json', data_files='chid.json')

        mock_get_path.assert_called_once_with('chid.json', local_mode=True)
        mock_load_dataset.assert_called_once_with(path='json', data_files='/resolved/chid.json')
        row = result[0]
        candidates = [
            '言之凿凿', '天马行空', '循规蹈矩', '水到渠成', '画龙点睛',
            '掩耳盗铃', '刻舟求剑'
        ]
        for i, candidate in enumerate(candidates):
            with self.subTest(candidate_index=i):
                self.assertEqual(row[f'content{i}'], f'他说话总是{candidate}，让人信服。')

    def test_load_without_data_files_passes_kwargs_through(self):
        source = Dataset.from_list([
            {'content': '#idiom#', 'candidates': ['水到渠成']}
        ])
        with patch(f'{MODULE}.get_data_path') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = CHIDDataset.load(path='json', split='train')

        mock_get_path.assert_not_called()
        mock_load_dataset.assert_called_once_with(path='json', split='train')
        self.assertEqual(result[0]['content0'], '水到渠成')


class TestCHIDDatasetV2(unittest.TestCase):

    def test_load_jsonl_expands_candidates_and_answer_letters(self):
        rows = [
            {
                'content': '他总是#idiom#地完成工作。',
                'candidates': ['按部就班', '敷衍了事', '投机取巧'],
                'answer': 0,
            },
            {
                'content': '关键时刻不能#idiom#。',
                'candidates': ['临危不惧', '手忙脚乱', '临阵脱逃'],
                'answer': 2,
            },
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'chid.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')

            result = CHIDDatasetV2.load(path)

        self.assertEqual(len(result), 2)
        first = result[0]
        self.assertEqual(first['content'], '他总是______地完成工作。')
        self.assertEqual(first['A'], '按部就班')
        self.assertEqual(first['B'], '敷衍了事')
        self.assertEqual(first['C'], '投机取巧')
        self.assertEqual(first['answer'], 'A')
        second = result[1]
        self.assertEqual(second['content'], '关键时刻不能______。')
        self.assertEqual(second['answer'], 'C')


if __name__ == '__main__':
    unittest.main()

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from datasets import Dataset

from ais_bench.benchmark.datasets.tnews import TNewsDataset, TNewsDatasetV2


TNEWS_LABELS = [
    ('news_agriculture', '农业新闻', 'A'),
    ('news_travel', '旅游新闻', 'B'),
    ('news_game', '游戏新闻', 'C'),
    ('news_tech', '科技类别公司新闻', 'D'),
    ('news_sports', '体育类别新闻', 'E'),
    ('news_edu', '初升高教育新闻', 'F'),
    ('news_entertainment', '娱乐圈新闻', 'G'),
    ('news_finance', '投资资讯', 'H'),
    ('news_military', '军事类别常识', 'I'),
    ('news_car', '车辆新闻', 'J'),
    ('news_house', '楼市新闻', 'K'),
    ('news_world', '环球不含中国类别新闻', 'L'),
    ('news_culture', '书籍文化历史类别新闻', 'M'),
    ('news_story', '故事类别新闻', 'N'),
    ('news_stock', '股票市场类别新闻', 'O'),
]


MODULE = 'ais_bench.benchmark.datasets.tnews'


class TestTNewsDataset(unittest.TestCase):

    def test_load_maps_all_labels_to_chinese_descriptions(self):
        rows = [
            {'sentence': f'新闻内容{index}', 'label_desc': label}
            for index, (label, _, _) in enumerate(TNEWS_LABELS)
        ]
        source = Dataset.from_list(rows)
        with patch(f'{MODULE}.get_data_path',
                   return_value='/resolved/tnews.json') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = TNewsDataset.load(path='json', data_files='tnews.json')

        mock_get_path.assert_called_once_with('tnews.json', local_mode=True)
        mock_load_dataset.assert_called_once_with(path='json', data_files='/resolved/tnews.json')
        self.assertEqual(len(result), len(TNEWS_LABELS))
        for index, (_, chinese_label, _) in enumerate(TNEWS_LABELS):
            with self.subTest(index=index):
                self.assertEqual(result[index]['label_desc2'], chinese_label)

    def test_load_without_data_files_passes_kwargs_through(self):
        source = Dataset.from_list([
            {'sentence': '新闻内容', 'label_desc': 'news_car'}
        ])
        with patch(f'{MODULE}.get_data_path') as mock_get_path, \
                patch(f'{MODULE}.load_dataset', return_value=source) as mock_load_dataset:
            result = TNewsDataset.load(path='json', split='train')

        mock_get_path.assert_not_called()
        mock_load_dataset.assert_called_once_with(path='json', split='train')
        self.assertEqual(result[0]['label_desc2'], '车辆新闻')


class TestTNewsDatasetV2(unittest.TestCase):

    def test_load_jsonl_maps_all_labels_to_answer_letters(self):
        rows = [
            {'sentence': f'新闻内容{index}', 'label_desc': label}
            for index, (label, _, _) in enumerate(TNEWS_LABELS)
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'tnews.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')

            result = TNewsDatasetV2.load(path)

        self.assertEqual(len(result), len(TNEWS_LABELS))
        for index, (_, _, answer_letter) in enumerate(TNEWS_LABELS):
            with self.subTest(index=index):
                self.assertEqual(result[index]['label_desc2'], answer_letter)
                self.assertEqual(result[index]['sentence'], f'新闻内容{index}')

    def test_load_jsonl_unknown_label_raises_key_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'tnews.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                row = {'sentence': '未知', 'label_desc': 'unknown'}
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

            with self.assertRaises(KeyError):
                TNewsDatasetV2.load(path)


if __name__ == '__main__':
    unittest.main()

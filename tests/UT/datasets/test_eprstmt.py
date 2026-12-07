import json
import os
import tempfile
import unittest

from ais_bench.benchmark.datasets.eprstmt import EprstmtDatasetV2


class TestEprstmtDatasetV2(unittest.TestCase):

    def test_load_jsonl_maps_sentiment_labels_to_choices(self):
        rows = [
            {'sentence': '这个产品非常好用。', 'label': 'Positive'},
            {'sentence': '这次体验很糟糕。', 'label': 'Negative'},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'eprstmt.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')

            result = EprstmtDatasetV2.load(path)

        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]['sentence'], '这个产品非常好用。')
        self.assertEqual(result[0]['label'], 'A')
        self.assertEqual(result[1]['sentence'], '这次体验很糟糕。')
        self.assertEqual(result[1]['label'], 'B')

    def test_load_jsonl_unknown_label_raises_key_error(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, 'eprstmt.jsonl')
            with open(path, 'w', encoding='utf-8') as f:
                row = {'sentence': '未知', 'label': 'Neutral'}
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

            with self.assertRaises(KeyError):
                EprstmtDatasetV2.load(path)


if __name__ == '__main__':
    unittest.main()

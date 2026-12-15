import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, mock_open, MagicMock

import numpy as np

from datasets import Dataset

from ais_bench.benchmark.datasets.custom import (
    OptionSimAccEvaluator,
    CustomDataset,
    stringfy_types,
    make_mcq_gen_config,
    make_qa_gen_config,
    parse_example_dataset,
    normalize_custom_dataset_paths,
    make_custom_dataset_config,
    get_max_token_list_from_meta_json_file,
)


class DummyCls:
    pass


class DummyL:
    @staticmethod
    def distance(a, b):
        # 简化的编辑距离：只考虑长度差
        # 为了让测试可预测，我们返回一个基于字符串内容的固定值
        distances = {
            ('closest', 'A'): 7,
            ('closest', 'alpha'): 5,
            ('closest', 'A. alpha'): 6,
            ('closest', 'B'): 7,
            ('closest', 'beta'): 6,
            ('closest', 'B. beta'): 7,
        }
        return distances.get((a, b), abs(len(a) - len(b)))


class TestOptionSimAccEvaluator(unittest.TestCase):
    def test_init_valid(self):
        evaluator = OptionSimAccEvaluator(['A', 'B'])
        self.assertEqual(evaluator.options, ['A', 'B'])

    def test_init_invalid(self):
        with self.assertRaises(ValueError):
            OptionSimAccEvaluator(['AA'])

    def test_match_any_label_branches(self):
        evaluator = OptionSimAccEvaluator(['A', 'B'])
        item = {'A': 'apple', 'B': 'banana'}
        # direct match
        self.assertEqual(evaluator.match_any_label(' A ', item), 'A')
        # first_option_postprocess branch
        with patch('ais_bench.benchmark.utils.postprocess.text_postprocessors.first_option_postprocess', return_value='B'), \
             patch('rapidfuzz.distance.Levenshtein', DummyL):
            self.assertEqual(evaluator.match_any_label('something', item), 'B')
        # substring branch
        with patch('ais_bench.benchmark.utils.postprocess.text_postprocessors.first_option_postprocess', return_value=''), \
             patch('rapidfuzz.distance.Levenshtein', DummyL):
            self.assertEqual(evaluator.match_any_label('this has banana inside', item), 'B')
        # distance branch
        with patch('ais_bench.benchmark.utils.postprocess.text_postprocessors.first_option_postprocess', return_value=''), \
             patch('rapidfuzz.distance.Levenshtein', DummyL):
            self.assertEqual(evaluator.match_any_label('closest', {'A': 'alpha', 'B': 'beta'}), 'A')

    def test_score_with_patch(self):
        evaluator = OptionSimAccEvaluator(['A'])
        with patch.object(evaluator, 'match_any_label', return_value='A'):
            out = evaluator.score(['pred'], ['A'], [{'A': 'opt'}])
            self.assertEqual(out['accuracy'], 100)


class TestCustomDataset(unittest.TestCase):
    @patch('ais_bench.benchmark.datasets.custom.get_meta_json', return_value={'output_config': {"method": "uniform", "params": {"min_value": 1, "max_value": 1}}, 'sampling_mode': 'default', 'request_count': 0})
    @patch('ais_bench.benchmark.datasets.custom.get_data_path', return_value='/root')
    @patch('builtins.open')
    def test_load_jsonl_with_filename_and_output_config(self, mock_open_file, mock_get_path, mock_meta):
        content = '{"question": "q", "answer": "a"}\n'
        mock_open_file.return_value = mock_open(read_data=content).return_value
        with patch('ais_bench.benchmark.datasets.custom.check_output_config_from_meta_json', return_value=True), \
             patch('ais_bench.benchmark.datasets.custom.check_meta_json_dict', return_value={'output_config': {"method": "uniform", "params": {"min_value": 1, "max_value": 1}}, 'sampling_mode': 'default', 'request_count': 0}), \
             patch('ais_bench.benchmark.datasets.custom.get_max_token_list_from_meta_json_file', return_value=[5]):
            ds = CustomDataset.load('/input', file_name='data.jsonl', meta_path='meta.json')
            self.assertEqual(ds[0]['max_out_len'], 5)

    @patch('ais_bench.benchmark.datasets.custom.get_meta_json', return_value={})
    @patch('ais_bench.benchmark.datasets.custom.get_data_path', return_value='/fake/data.csv')
    @patch('builtins.open')
    def test_load_csv(self, mock_open_file, mock_get_path, mock_meta):
        content = 'question,answer\nq,a\n'
        mock_open_file.return_value = mock_open(read_data=content).return_value
        ds = CustomDataset.load('/input')
        self.assertEqual(ds[0]['answer'], 'a')

    @patch('ais_bench.benchmark.datasets.custom.get_data_path', return_value='/fake/data.txt')
    def test_load_unsupported(self, mock_get_path):
        with self.assertRaises(ValueError):
            CustomDataset.load('/input')

    @patch('ais_bench.benchmark.datasets.custom.check_meta_json_dict', return_value={'sampling_mode': 'default', 'request_count': 1})
    @patch('ais_bench.benchmark.datasets.custom.check_output_config_from_meta_json', return_value=False)
    @patch('ais_bench.benchmark.datasets.custom.get_sample_data', return_value=[{'question': 'q', 'answer': 'a', 'max_out_len': 3}])
    @patch('ais_bench.benchmark.datasets.custom.get_meta_json', return_value={'sampling_mode': 'default', 'request_count': 1})
    @patch('ais_bench.benchmark.datasets.custom.get_data_path', return_value='/fake/data.jsonl')
    @patch('builtins.open')
    def test_load_with_meta_sampling(self, mock_open_file, mock_get_path, mock_meta, mock_sample, mock_check, mock_check_dict):
        content = '{"question": "q", "answer": "a"}\n{"question": "q2", "answer": "a2"}\n'
        mock_open_file.return_value = mock_open(read_data=content).return_value
        ds = CustomDataset.load('/input')
        self.assertEqual(len(ds), 1)


class TestHelpers(unittest.TestCase):
    def test_stringfy_types(self):
        obj = {'type': DummyCls, 'nested': {'type': DummyCls}}
        out = stringfy_types(obj)
        self.assertEqual(out['type'], f'{DummyCls.__module__}.{DummyCls.__name__}')
        self.assertEqual(out['nested']['type'], f'{DummyCls.__module__}.{DummyCls.__name__}')

    def test_make_mcq_gen_config(self):
        logger = MagicMock()
        meta = {
            'options': ['A', 'B'],
            'output_column': 'answer',
            'input_columns': ['question'],
            'abbr': 'abbr',
            'path': 'path',
            'meta_path': 'meta',
            'test_range': '[:10]',
        }
        dataset = make_mcq_gen_config(meta, logger)
        self.assertIn('reader_cfg', dataset)
        self.assertIn('test_range', dataset['reader_cfg'])

    def test_make_qa_gen_config(self):
        logger = MagicMock()
        meta = {
            'output_column': 'answer',
            'input_columns': ['question'],
            'abbr': 'abbr',
            'path': 'path',
            'meta_path': 'meta',
        }
        dataset = make_qa_gen_config(meta, logger)
        self.assertIn('infer_cfg', dataset)

    @patch('builtins.open')
    def test_parse_example_dataset_jsonl(self, mock_open_file):
        mock_open_file.return_value = mock_open(read_data='{"question": "q", "answer": "a"}\n').return_value
        meta = parse_example_dataset({'path': 'sample.jsonl', 'meta_path': None})
        self.assertEqual(meta['data_type'], 'qa')

    @patch('builtins.open')
    def test_parse_example_dataset_csv(self, mock_open_file):
        mock_open_file.return_value = mock_open(read_data='question,answer\nq,a\n').return_value
        meta = parse_example_dataset({'path': 'sample.csv', 'meta_path': None})
        self.assertEqual(meta['data_type'], 'qa')

    def test_parse_example_dataset_invalid(self):
        with self.assertRaises(ValueError):
            parse_example_dataset({'path': 'sample.txt'})

    @patch('ais_bench.benchmark.datasets.custom.parse_example_dataset')
    @patch('ais_bench.benchmark.datasets.custom.AISLogger')
    def test_make_custom_dataset_config(self, mock_ais_logger, mock_parse):
        mock_ais_logger.return_value = MagicMock()
        mock_parse.return_value = {
            'data_type': 'mcq',
            'infer_method': 'gen',
            'options': ['A'],
            'output_column': 'answer',
            'input_columns': ['question'],
            'abbr': 'abbr',
            'path': 'path',
            'meta_path': 'meta',
        }
        dataset = make_custom_dataset_config({'path': 'path'})
        self.assertIn('type', dataset)

    @patch('ais_bench.benchmark.datasets.custom.parse_example_dataset', return_value={'data_type': 'qa', 'infer_method': 'unsupported'})
    @patch('ais_bench.benchmark.datasets.custom.AISLogger')
    def test_make_custom_dataset_config_invalid(self, mock_ais_logger, mock_parse):
        mock_ais_logger.return_value = MagicMock()
        with self.assertRaises(ValueError):
            make_custom_dataset_config({'path': 'path'})

    @patch('ais_bench.benchmark.datasets.custom.AISLogger')
    @patch('numpy.random.randint', return_value=np.array([1, 2, 3]))
    def test_get_max_token_uniform(self, mock_rand, mock_ais_logger):
        mock_ais_logger.return_value = MagicMock()
        cfg = {"method": "uniform", "params": {"min_value": 1, "max_value": 3}}
        result = get_max_token_list_from_meta_json_file(cfg, 3)
        self.assertEqual(result, [1, 2, 3])

    @patch('ais_bench.benchmark.datasets.custom.AISLogger')
    def test_get_max_token_percentage(self, mock_ais_logger):
        mock_ais_logger.return_value = MagicMock()
        cfg = {
            "method": "percentage",
            "params": {
                "percentage_distribute": [(1, 0.25), (2, 0.25)]
            }
        }
        result = get_max_token_list_from_meta_json_file(cfg, 3)
        self.assertEqual(result, [2, 2, 2])

    @patch('ais_bench.benchmark.datasets.custom.AISLogger')
    def test_get_max_token_invalid(self, mock_ais_logger):
        mock_ais_logger.return_value = MagicMock()
        with self.assertRaises(ValueError):
            get_max_token_list_from_meta_json_file({"method": "other", "params": {}}, 2)

    def test_custom_dataset_relative_path_resolved_from_cwd(self):
        """回归测试 Issue #732：在不同于 benchmark 包目录的临时工作目录下解析相对路径自定义数据集"""
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as work_tmpdir, tempfile.TemporaryDirectory() as other_tmpdir:
            try:
                os.chdir(work_tmpdir)
                expected_cwd = os.getcwd()
                # 准备当前目录下的 ./custom_data.jsonl 与子目录下的 data/custom_qa.csv 及 meta 文件
                jsonl_rel = './custom_data.jsonl'
                with open(jsonl_rel, 'w', encoding='utf-8') as f:
                    f.write(json.dumps({'question': '1+1=', 'A': '1', 'B': '2', 'C': '3', 'answer': 'B'}) + '\n')

                os.makedirs('data', exist_ok=True)
                csv_rel = os.path.join('data', 'custom_qa.csv')
                with open(csv_rel, 'w', encoding='utf-8') as f:
                    f.write('question,answer\n2+2=,4\n2+3=,5\n')
                with open(csv_rel + '.meta.json', 'w', encoding='utf-8') as f:
                    json.dump({'sampling_mode': 'default', 'request_count': 1}, f)

                meta_rel = './custom_meta.json'
                with open(meta_rel, 'w', encoding='utf-8') as f:
                    json.dump({'sampling_mode': 'default', 'request_count': 1}, f)

                mcq_cfg = make_custom_dataset_config({'path': jsonl_rel, 'meta_path': meta_rel})
                qa_cfg = make_custom_dataset_config({'path': csv_rel})

                self.assertEqual(mcq_cfg['path'], os.path.join(expected_cwd, 'custom_data.jsonl'))
                self.assertEqual(mcq_cfg['meta_path'], os.path.join(expected_cwd, 'custom_meta.json'))
                self.assertEqual(qa_cfg['path'], os.path.join(expected_cwd, 'data', 'custom_qa.csv'))

                # 切换到无关目录后，模拟任务加载阶段仍能从解析后的绝对路径正确加载，不会跑去 benchmark 目录查找
                os.chdir(other_tmpdir)
                mcq_ds = CustomDataset.load(mcq_cfg['path'], meta_path=mcq_cfg['meta_path'])
                qa_ds = CustomDataset.load(qa_cfg['path'], meta_path=qa_cfg['meta_path'])
                self.assertEqual(len(mcq_ds), 1)
                self.assertEqual(mcq_ds[0]['answer'], 'B')
                self.assertEqual(len(qa_ds), 1)
                self.assertEqual(qa_ds[0]['answer'], '4')
            finally:
                os.chdir(orig_cwd)

    def test_direct_custom_dataset_prefers_working_directory_and_keeps_builtin_cache(self):
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            launch_dir = root / 'launch'
            cache_dir = root / 'cache'
            builtin_path = Path('ais_bench/datasets/custom/qa.csv')
            uppercase_path = Path('AIS_BENCH/DATASETS/custom/qa.csv')
            for parent in (launch_dir, cache_dir):
                sample = 'launch' if parent == launch_dir else 'cache'
                contents = f'question,answer\norigin,{sample}\n'
                for path in (builtin_path, uppercase_path):
                    (parent / path.parent).mkdir(parents=True, exist_ok=True)
                    (parent / path).write_text(contents, encoding='utf-8')
                (parent / 'custom.csv').write_text(contents, encoding='utf-8')

            try:
                os.chdir(launch_dir)
                with patch.dict(os.environ, {'AIS_BENCH_DATASETS_CACHE': str(cache_dir)}):
                    self.assertEqual(CustomDataset.load('custom.csv')[0]['answer'], 'launch')
                    self.assertEqual(CustomDataset.load(str(builtin_path))[0]['answer'], 'cache')
                    self.assertEqual(CustomDataset.load(f'./{builtin_path.as_posix()}')[0]['answer'], 'launch')
                    uppercase_cfg = {'path': str(uppercase_path)}
                    normalize_custom_dataset_paths(uppercase_cfg, allow_cache=True)
                    expected = 'cache' if os.name == 'nt' else 'launch'
                    self.assertEqual(CustomDataset.load(str(uppercase_path))[0]['answer'], expected)
                    self.assertEqual(CustomDataset.load(**uppercase_cfg)[0]['answer'], expected)
                    self.assertEqual(CustomDataset.load(f'./{uppercase_path.as_posix()}')[0]['answer'], 'launch')
                    for path, file_name in (('typo.csv', None), ('data', 'typo.csv')):
                        with self.subTest(path=path, file_name=file_name):
                            (cache_dir / 'data').mkdir(exist_ok=True)
                            config = {'path': path, 'file_name': file_name}
                            normalize_custom_dataset_paths(config, allow_cache=True)
                            self.assertEqual(config['path'], os.path.join(os.getcwd(), path))
                            with self.assertRaises(FileNotFoundError) as error:
                                CustomDataset.load(**config)
                            expected_file = launch_dir / path
                            if file_name is not None:
                                expected_file /= file_name
                            self.assertEqual(error.exception.filename, str(expected_file))
            finally:
                os.chdir(original_cwd)

    def test_custom_dataset_paths_keep_parent_components(self):
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / 'child').mkdir()
            (root / 'qa.csv').write_text('question,answer\nsample,target\n', encoding='utf-8')
            (root / 'selection.json').write_text('{"request_count": 1}', encoding='utf-8')
            data = os.path.join('child', '..', 'qa.csv')
            meta = os.path.join('child', '..', 'selection.json')
            try:
                os.chdir(root)
                for base in ('', str(root)):
                    with self.subTest(base=base):
                        config = make_custom_dataset_config({
                            'path': os.path.join(base, data),
                            'meta_path': os.path.join(base, meta),
                        })
                        self.assertEqual(config['path'], os.path.join(root, data))
                        self.assertEqual(config['meta_path'], os.path.join(root, meta))
            finally:
                os.chdir(original_cwd)

    @unittest.skipUnless(os.name == 'posix', 'POSIX resolves symlinks before parent components')
    def test_custom_dataset_reads_through_symlink_before_parent_component(self):
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            sample_dir = root / 'samples'
            (sample_dir / 'child').mkdir(parents=True)
            (root / 'link').symlink_to(sample_dir / 'child', target_is_directory=True)
            (sample_dir / 'qa.csv').write_text('question,answer\nsample,target\nsample,other\n', encoding='utf-8')
            (root / 'qa.csv').write_text('question,answer\nsample,decoy\n', encoding='utf-8')
            (sample_dir / 'selection.json').write_text('{"request_count": 1}', encoding='utf-8')
            (root / 'selection.json').write_text('{"request_count": 2}', encoding='utf-8')
            try:
                os.chdir(root)
                for base in ('', str(root)):
                    with self.subTest(base=base):
                        config = make_custom_dataset_config({
                            'path': os.path.join(base, 'link', '..', 'qa.csv'),
                            'meta_path': os.path.join(base, 'link', '..', 'selection.json'),
                        })
                        loaded = CustomDataset.load(config['path'], meta_path=config['meta_path'])
                        self.assertEqual([item['answer'] for item in loaded], ['target'])
            finally:
                os.chdir(original_cwd)

    def test_parse_example_dataset_expanduser_and_absolute_paths(self):
        """测试自定义数据集支持 ~/ 路径展开与绝对路径保留"""
        with tempfile.TemporaryDirectory() as fake_home:
            dataset_file = os.path.join(fake_home, 'home_custom.jsonl')
            meta_file = os.path.join(fake_home, 'home_custom.meta.json')
            with open(dataset_file, 'w', encoding='utf-8') as f:
                f.write(json.dumps({'question': 'hello', 'answer': 'world'}) + '\n')
            with open(meta_file, 'w', encoding='utf-8') as f:
                json.dump({'sampling_mode': 'default', 'request_count': 1}, f)

            with patch.dict(os.environ, {'HOME': fake_home, 'USERPROFILE': fake_home}, clear=False):
                tilde_cfg = make_custom_dataset_config({
                    'path': '~/home_custom.jsonl',
                    'meta_path': '~/home_custom.meta.json',
                })
                self.assertEqual(tilde_cfg['path'], os.path.abspath(dataset_file))
                self.assertEqual(tilde_cfg['meta_path'], os.path.abspath(meta_file))
                ds = CustomDataset.load(tilde_cfg['path'], meta_path=tilde_cfg['meta_path'])
                self.assertEqual(ds[0]['question'], 'hello')

            abs_cfg = make_custom_dataset_config({
                'path': os.path.abspath(dataset_file),
                'meta_path': os.path.abspath(meta_file),
            })
            self.assertEqual(abs_cfg['path'], os.path.abspath(dataset_file))
            self.assertEqual(abs_cfg['meta_path'], os.path.abspath(meta_file))


if __name__ == '__main__':
    unittest.main()

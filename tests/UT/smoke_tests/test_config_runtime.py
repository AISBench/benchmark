"""Exercise real mmengine lazy config transforms without model/backend imports."""
import ast
import importlib.util
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location('functional_config_fixtures',
                                             Path(__file__).with_name('test_functional_profile.py'))
fixtures = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixtures)


class ConfigRuntimeTest(unittest.TestCase):
    def test_accuracy_random_sampling_works_when_stdlib_is_outside_venv(self):
        try:
            from mmengine import Config
            from mmengine.config import utils
        except ImportError:
            self.skipTest('optional mmengine-lite is required for config integration')
        cases = (
            ('llm_datasets_main', 'accuracy_ceval', 'ceval', 'ceval_datasets', '[0:10]', 52),
            ('llm_datasets_main', 'accuracy_mmlu', 'mmlu', 'mmlu_datasets', '[0:10]', 57),
            ('llm_datasets_others', 'accuracy_ceval_pass_at_k', 'ceval', 'ceval_datasets', '[0:10]', 52),
            ('llm_datasets_others', 'accuracy_mmlu_pro_pass_at_k', 'mmlu_pro', 'mmlu_pro_datasets', '[0:3]', 14),
            ('llm_merge_datasets', 'accuracy_mmlu_pro_merge_pass_at_k', 'mmlu_pro', 'mmlu_pro_datasets', '[0:3]', 14),
        )
        for group, case, dataset, variable, test_range, count in cases:
            source = (fixtures.CASES / 'run_server_accuracy' / group / case /
                      'ais_bench_configs/datasets' / dataset / (case + '.py'))
            text = source.read_text(encoding='utf-8')
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                copied = root / source.name
                copied.write_text(text, encoding='utf-8')
                base = [dict(name=f'subject-{i}', reader_cfg=dict(sentinel='preserved'))
                        for i in range(count)]
                for node in ast.walk(ast.parse(text)):
                    if isinstance(node, ast.ImportFrom) and node.level == 1:
                        (root / (node.module + '.py')).write_text(
                            variable + ' = ' + repr(base) + '\n', encoding='utf-8')
                # mmengine 0.10.7 recognizes stdlib by install paths. A venv using
                # a /usr/local base Python can miss both of its path heuristics.
                with patch.object(utils, 'PYTHON_ROOT_DIR', str(root / 'venv')), \
                        patch.object(utils, 'SYSTEM_PYTHON_PREFIX', str(root / 'other-stdlib')):
                    self.assertFalse(utils._is_builtin_module('random'))
                    for lazy in (None, True):
                        for fast in ('0', '1'):
                            with self.subTest(case=case, lazy=lazy, fast=fast):
                                def sample(population, k):
                                    self.assertEqual(k, 3)
                                    self.assertEqual(len(population), count)
                                    self.assertTrue(all(item['reader_cfg']['test_range'] == test_range
                                                        for item in population))
                                    # Select from the end/middle too: never replace
                                    # the existing full-population sampling by [:3].
                                    return [population[i] for i in (count - 1, count // 2, 1)]
                                with patch.dict(os.environ, {'AISBENCH_SMOKE_FAST': fast}), \
                                        patch.object(random, 'sample', side_effect=sample) as sampler:
                                    actual = Config.fromfile(str(copied), lazy_import=lazy).to_dict()[variable]
                                sampler.assert_called_once()
                                self.assertEqual([item['name'] for item in actual],
                                                 [f'subject-{i}' for i in (count - 1, count // 2, 1)])
                                self.assertTrue(all(item['reader_cfg'] == {
                                    'sentinel': 'preserved', 'test_range': test_range} for item in actual))

    def test_real_mmengine_models_and_datasets_match_plain_python_configs(self):
        try:
            from mmengine import Config
        except ImportError:
            self.skipTest('optional mmengine-lite is required for config integration')
        cases = [(fixtures.config_path(group, case), 'models', [dict(sentinel='base')])
                 for group, names in fixtures.MODEL_CASES.items() for case in names]
        cases += [(fixtures.config_path(group, case, 'datasets', dataset), variable,
                   [dict(name=f'subject-{i}', reader_cfg={})
                    for i in range(5 if dataset == 'ceval' else 1)])
                  for group, case, dataset, variable in fixtures.DATA_CASES]
        for source, variable, base in cases:
            with tempfile.TemporaryDirectory() as root:
                root = Path(root)
                source_text = source.read_text(encoding='utf-8')
                copied = root / source.name
                copied.write_text(source_text, encoding='utf-8')
                for node in ast.walk(ast.parse(source_text)):
                    if isinstance(node, ast.ImportFrom) and node.level == 1:
                        (root / (node.module + '.py')).write_text(
                            variable + ' = ' + repr(base) + '\n', encoding='utf-8')
                for fast in (None, '0', '1'):
                    environment = dict(os.environ)
                    environment.pop('AISBENCH_SMOKE_FAST', None)
                    if fast is not None:
                        environment['AISBENCH_SMOKE_FAST'] = fast
                    expected = fixtures.execute_config(source, fast, **{variable: base})[variable]
                    for lazy in (None, True):
                        with self.subTest(case=source.stem, fast=fast, lazy=lazy), \
                                patch.dict(os.environ, environment, clear=True):
                            actual = Config.fromfile(str(copied), lazy_import=lazy).to_dict()[variable]
                            self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()

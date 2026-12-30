import os
import json
import types
import unittest
from unittest import mock
import tempfile
import shutil
import sys
from pathlib import Path
from types import ModuleType

from mmengine.config import Config, ConfigDict

from ais_bench.benchmark.cli.config_manager import (
    CustomConfigChecker,
    ConfigManager,
)
from ais_bench.benchmark.cli.utils import drop_non_config_objects
from ais_bench.benchmark.cli.sweep import (
    expand_sweep_combinations,
    validate_pairing,
    _normalize_sweep_arg,
)
from ais_bench.benchmark.models import VLLMCustomAPI, VLLMCustomAPIChat
from ais_bench.benchmark.models import TritonCustomAPI, MindieStreamApi, TGICustomAPI
from ais_bench.benchmark.utils.logging.exceptions import CommandError, AISBenchConfigError
from ais_bench.benchmark.utils.logging.error_codes import TMAN_CODES

class TestCustomConfigChecker(unittest.TestCase):
    def setUp(self):
        self.file_path = 'test_config.py'

    def test_check_valid_config(self):
        """测试有效配置的检查"""
        valid_config = {
            'models': [{'type': 'test_model', 'abbr': 'test', 'attr': {}}],
            'datasets': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}, 'eval_cfg': {}}],
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(valid_config, self.file_path)
        # 不抛出异常即为通过
        checker.check()

    def test_check_missing_models(self):
        """测试缺少models配置"""
        invalid_config = {
            'datasets': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}, 'eval_cfg': {}}],
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM.full_code)

    def test_check_models_not_list(self):
        """测试models不是列表类型"""
        invalid_config = {
            'models': {'type': 'test_model'},  # 应该是列表
            'datasets': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}, 'eval_cfg': {}}],
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM.full_code)

    def test_check_model_not_dict(self):
        """测试models中的元素不是字典类型"""
        invalid_config = {
            'models': ['test_model'],  # 应该是字典列表
            'datasets': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}, 'eval_cfg': {}}],
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM.full_code)

    def test_check_model_missing_required_field(self):
        """测试model缺少必需字段"""
        invalid_config = {
            'models': [{'type': 'test_model'}],  # 缺少abbr字段
            'datasets': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}, 'eval_cfg': {}}],
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM.full_code)

    def test_check_missing_datasets(self):
        """测试缺少datasets配置"""
        invalid_config = {
            'models': [{'type': 'test_model', 'abbr': 'test', 'attr': {}}],
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM.full_code)

    def test_check_datasets_not_list(self):
        """测试datasets不是列表类型"""
        invalid_config = {
            'models': [{'type': 'test_model', 'abbr': 'test', 'attr': {}}],
            'datasets': {'type': 'test_dataset'},  # 应该是列表
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM.full_code)

    def test_check_dataset_not_dict(self):
        """测试datasets中的元素不是字典类型"""
        invalid_config = {
            'models': [{'type': 'test_model', 'abbr': 'test', 'attr': {}}],
            'datasets': ['test_dataset'],  # 应该是字典列表
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        with self.assertRaises(AISBenchConfigError) as cm:
            checker.check()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM.full_code)

    def test_check_dataset_missing_required_field(self):
        """测试dataset缺少非必需字段（不应报错）"""
        invalid_config = {
            'models': [{'type': 'test_model', 'abbr': 'test', 'attr': {}}],
            'datasets': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}}],  # 缺少eval_cfg
            'summarizer': {'attr': {}}
        }
        checker = CustomConfigChecker(invalid_config, self.file_path)
        # 当前实现仅要求datasets中包含type和abbr，缺少eval_cfg不应抛错
        checker.check()


class TestConfigManager(unittest.TestCase):
    def setUp(self):
        # 创建临时目录作为工作目录
        self.temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.temp_dir)

        # 创建模拟参数
        self.args = mock.MagicMock()
        self.args.debug = False
        self.args.config_dir = os.path.join(self.temp_dir, 'configs')
        self.args.work_dir = os.path.join(self.temp_dir, 'outputs')
        self.args.dir_time_str = '20230101_000000'
        self.args.reuse = None
        self.args.num_prompts = 10
        self.args.merge_ds = False
        self.args.config = None
        self.args.models = None
        self.args.datasets = None
        self.args.summarizer = None
        self.args.custom_dataset_path = None
        self.args.custom_dataset_infer_method = None
        self.args.custom_dataset_data_type = None
        self.args.custom_dataset_meta_path = None
        self.args.response_anomaly_payload_retention = None

        # api_model_args 覆盖参数默认 None（未显式指定则不覆盖）
        self.args.path = None
        self.args.model_name = None
        self.args.request_rate = None
        self.args.prefill_concurrency = None
        self.args.retry = None
        self.args.api_key = None
        self.args.host_ip = None
        self.args.host_port = None
        self.args.url = None
        self.args.max_out_len = None
        self.args.batch_size = None
        self.args.trust_remote_code = None
        self.args.generation_kwargs = None

        # Local tokenizer directory consumed by response anomaly model-path
        # fallback tests.
        self.tokenizer_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tokenizer_dir)

        # 创建配置目录结构
        os.makedirs(os.path.join(self.args.config_dir, 'models'), exist_ok=True)
        os.makedirs(os.path.join(self.args.config_dir, 'datasets'), exist_ok=True)
        os.makedirs(os.path.join(self.args.config_dir, 'summarizers'), exist_ok=True)

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('tabulate.tabulate')
    def test_search_configs_location(self, mock_tabulate, mock_match_cfg_file):
        """测试搜索配置文件位置"""
        # 配置模拟返回值
        mock_match_cfg_file.side_effect = [
            [('test_model', os.path.join(self.args.config_dir, 'models', 'test_model.py'))],
            [('test_dataset', os.path.join(self.args.config_dir, 'datasets', 'test_dataset.py'))],
            [('test_summarizer', os.path.join(self.args.config_dir, 'summarizers', 'test_summarizer.py'))]
        ]
        mock_tabulate.return_value = "Mocked table output"

        # 设置参数
        self.args.models = ['test_model']
        self.args.datasets = ['test_dataset']
        self.args.summarizer = 'test_summarizer'

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)

        # 测试输出捕获
        with mock.patch('builtins.print') as mock_print:
            config_manager.search_configs_location()

        # 验证结果
        self.assertEqual(len(config_manager.table), 4)  # 1 header + 3 entries
        mock_tabulate.assert_called_once()
        mock_print.assert_called_once_with("Mocked table output")

    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    @mock.patch('ais_bench.benchmark.cli.config_manager.try_fill_in_custom_cfgs')
    @mock.patch('ais_bench.benchmark.cli.config_manager.CustomConfigChecker')
    def test_get_config_from_arg_with_config_file(self, mock_checker, mock_fill_in, mock_fromfile):
        """测试从配置文件获取配置"""
        # 配置模拟返回值
        mock_config = mock.MagicMock()
        mock_config.get.return_value = None  # 无 models，跳过 CLI 覆盖逻辑
        mock_fromfile.return_value = mock_config
        mock_fill_in.return_value = mock_config

        # 设置参数
        self.args.config = os.path.join(self.args.config_dir, 'test_config.py')

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._get_config_from_arg()

        # 验证结果
        mock_fromfile.assert_called_once_with(self.args.config, format_python_code=False)
        mock_fill_in.assert_called_once_with(mock_config)
        mock_checker.assert_called_once_with(mock_config, self.args.config)
        mock_checker.return_value.check.assert_called_once()
        mock_config.merge_from_dict.assert_called_once()
        self.assertEqual(result, mock_config)

    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_get_config_from_arg_with_config_file_error(self, mock_fromfile):
        """测试从配置文件获取配置时出现错误"""
        # 配置模拟抛出异常
        mock_fromfile.side_effect = Exception("Invalid syntax")

        # 设置参数
        self.args.config = os.path.join(self.args.config_dir, 'invalid_config.py')

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)

        # 验证异常
        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._get_config_from_arg()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT.full_code)

    def test_drop_non_config_objects_removes_module_and_function(self):
        """配置顶层的模块/函数对象应被剔除，普通配置项保持不变"""

        def _leaked_function():
            pass

        config = {
            'copy': types,
            'leaked_func': _leaked_function,
            'models': [{'abbr': 'm'}],
        }

        result = drop_non_config_objects(config)

        self.assertIs(result, config)
        self.assertEqual(config, {'models': [{'abbr': 'm'}]})

    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.merge_from_dict')
    @mock.patch('ais_bench.benchmark.cli.config_manager.CustomConfigChecker')
    @mock.patch('ais_bench.benchmark.cli.config_manager.try_fill_in_custom_cfgs',
                side_effect=lambda config: config)
    def test_get_config_from_arg_drops_module_leaked_by_lazy_import(
            self, mock_fill_in, mock_checker, mock_merge_from_dict):
        """惰性导入泄漏的 `import copy` 不应写入 dump 结果，否则 dump 后无法重新解析"""
        config_path = os.path.join(self.args.config_dir, 'lazy_import_copy.py')
        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(
                'import copy\n'
                'from ais_bench.benchmark.models import VLLMCustomAPI\n'
                "models = [{'abbr': 'm'}]\n"
                "datasets = [{'abbr': 'd'}]\n"
            )
        self.args.config = config_path

        config_manager = ConfigManager(self.args)
        config = config_manager._get_config_from_arg()

        self.assertEqual(config['models'], [{'abbr': 'm'}])

        # 端到端断言：泄漏是否发生取决于 mmengine 是否把 `import copy` 判定为内置
        # 模块（取决于解释器安装路径），因此不能断言配置里没有 'copy' 键；用户可见
        # 的失败模式是 module/function 的 repr 被写进 dump 结果导致重载失败。
        dumped_path = os.path.join(self.temp_dir, 'lazy_import_copy_dumped.py')
        config.dump(dumped_path)
        with open(dumped_path, encoding='utf-8') as f:
            dumped_text = f.read()
        self.assertNotIn('<module', dumped_text)
        self.assertNotIn('<function', dumped_text)
        reloaded = Config.fromfile(dumped_path, format_python_code=False)
        self.assertEqual(reloaded['models'], [{'abbr': 'm'}])
        self.assertNotIn('copy', reloaded)

    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._load_models_config')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._load_datasets_config')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._load_summarizers_config')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config')
    def test_get_config_from_arg_with_components(self, mock_config_class, mock_load_summarizers,
                                              mock_load_datasets, mock_load_models):
        """测试从组件获取配置"""
        # 配置模拟返回值
        mock_models = [{'type': 'test_model'}]
        mock_datasets = [{'type': 'test_dataset'}]
        mock_summarizer = {'type': 'test_summarizer'}
        mock_config = mock.MagicMock()

        mock_load_models.return_value = mock_models
        mock_load_datasets.return_value = mock_datasets
        mock_load_summarizers.return_value = mock_summarizer
        mock_config_class.return_value = mock_config

        # 设置参数
        self.args.config = None

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._get_config_from_arg()

        # 验证结果
        mock_load_models.assert_called_once()
        mock_load_datasets.assert_called_once()
        mock_load_summarizers.assert_called_once()
        mock_config_class.assert_called_once()
        self.assertEqual(result, mock_config)

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_models_config(self, mock_fromfile, mock_match_cfg_file):
        """测试加载模型配置"""
        # 配置模拟返回值
        mock_model_file = ('test_model', os.path.join(self.args.config_dir, 'models', 'test_model.py'))
        mock_match_cfg_file.return_value = [mock_model_file]
        mock_cfg = {'models': [{'type': 'test_model', 'abbr': 'test', 'attr': {}}]}
        mock_fromfile.return_value = mock_cfg

        # 设置参数
        self.args.models = ['test_model']

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._load_models_config()

        # 验证结果
        mock_match_cfg_file.assert_called_once()
        mock_fromfile.assert_called_once_with(mock_model_file[1])
        self.assertEqual(result, mock_cfg['models'])

    def test_load_models_config_no_models(self):
        """测试未指定模型时的错误处理"""
        # 设置参数
        self.args.models = None

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)

        # 验证异常
        with self.assertRaises(CommandError) as cm:
            config_manager._load_models_config()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CMD_MISS_REQUIRED_ARG.full_code)

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_models_config_missing_models_param(self, mock_fromfile, mock_match_cfg_file):
        """测试模型配置文件缺少models参数"""
        # 配置模拟返回值
        mock_model_file = ('test_model', os.path.join(self.args.config_dir, 'models', 'test_model.py'))
        mock_match_cfg_file.return_value = [mock_model_file]
        mock_cfg = {'other_param': 'value'}  # 缺少models参数
        mock_fromfile.return_value = mock_cfg

        # 设置参数
        self.args.models = ['test_model']

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)

        # 验证异常
        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._load_models_config()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM.full_code)

    def test_resolve_model_field_name_vllm(self):
        """VLLMCustomAPI 系列应写入 model 字段"""
        config_manager = ConfigManager(self.args)
        self.assertEqual(
            config_manager._resolve_model_field_name({'type': VLLMCustomAPI}),
            'model',
        )
        self.assertEqual(
            config_manager._resolve_model_field_name({'type': VLLMCustomAPIChat}),
            'model',
        )

    def test_resolve_model_field_name_triton(self):
        """TritonCustomAPI 应写入 model_name 字段"""
        config_manager = ConfigManager(self.args)
        self.assertEqual(
            config_manager._resolve_model_field_name({'type': TritonCustomAPI}),
            'model_name',
        )

    def test_resolve_model_field_name_accepts_neither(self):
        """MindieStreamApi/TGICustomAPI 不接收 model/model_name"""
        config_manager = ConfigManager(self.args)
        self.assertIsNone(
            config_manager._resolve_model_field_name({'type': MindieStreamApi})
        )
        self.assertIsNone(
            config_manager._resolve_model_field_name({'type': TGICustomAPI})
        )

    def test_resolve_model_field_name_unresolvable_type(self):
        """type 无法解析签名时返回 None"""
        config_manager = ConfigManager(self.args)
        self.assertIsNone(
            config_manager._resolve_model_field_name({'type': 'NotAClass'})
        )

    def test_apply_cli_api_model_overrides_vllm_model(self):
        """--model-name 作用于 vllm 类型时写入 model 字段"""
        self.args.model_name = 'Qwen'
        self.args.host_port = 8000
        self.args.max_out_len = 256
        config_manager = ConfigManager(self.args)
        model = {
            'type': VLLMCustomAPI,
            'model': '',
            'host_port': 8080,
            'max_out_len': 512,
        }
        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['model'], 'Qwen')
        self.assertEqual(model['host_port'], 8000)
        self.assertEqual(model['max_out_len'], 256)
        self.assertNotIn('model_name', model)

    def test_apply_cli_api_model_overrides_triton_model_name(self):
        """--model-name 作用于 triton 类型时写入 model_name 字段"""
        self.args.model_name = 'Qwen'
        config_manager = ConfigManager(self.args)
        model = {'type': TritonCustomAPI, 'model_name': ''}
        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['model_name'], 'Qwen')
        self.assertNotIn('model', model)

    def test_apply_cli_api_model_overrides_ignores_unsupported_type(self):
        """类型不接收 model/model_name 时告警且不新增字段"""
        self.args.model_name = 'Qwen'
        config_manager = ConfigManager(self.args)
        config_manager.logger = mock.MagicMock()
        model = {'type': MindieStreamApi, 'path': ''}
        config_manager._apply_cli_api_model_overrides([model])

        config_manager.logger.warning.assert_called_once()
        self.assertNotIn('model', model)
        self.assertNotIn('model_name', model)

    def test_apply_cli_api_model_overrides_no_cli_values(self):
        """CLI 未显式指定时不修改模型配置"""
        config_manager = ConfigManager(self.args)
        model = {
            'type': VLLMCustomAPI,
            'model': 'default',
            'host_port': 8080,
        }
        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['model'], 'default')
        self.assertEqual(model['host_port'], 8080)

    def test_apply_cli_api_model_overrides_ignores_local_model_with_warning(self):
        """API CLI 参数不应覆盖本地模型，并应提示用户参数不受支持"""
        self.args.path = '/cli/model'
        self.args.max_out_len = 256
        self.args.batch_size = 2
        self.args.generation_kwargs = {'temperature': 0.5}
        config_manager = ConfigManager(self.args)
        config_manager.logger = mock.MagicMock()
        model = {
            'attr': 'local',
            'abbr': 'hf-base-model',
            'path': '/config/model',
            'max_out_len': 512,
            'batch_size': 1,
            'generation_kwargs': {'temperature': 0.01},
        }

        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['path'], '/config/model')
        self.assertEqual(model['max_out_len'], 512)
        self.assertEqual(model['batch_size'], 1)
        self.assertEqual(model['generation_kwargs'], {'temperature': 0.01})
        config_manager.logger.warning.assert_called_once()
        warning_args = config_manager.logger.warning.call_args.args
        self.assertIn('--path', warning_args[1])
        self.assertIn('--max-out-len', warning_args[1])
        self.assertIn('--batch-size', warning_args[1])
        self.assertIn('--generation-kwargs', warning_args[1])
        self.assertEqual(warning_args[2], 'hf-base-model')

    def test_apply_cli_api_model_overrides_local_model_without_cli_values_no_warning(self):
        """未传 API CLI 参数时，本地模型不需要打印告警"""
        config_manager = ConfigManager(self.args)
        config_manager.logger = mock.MagicMock()
        model = {'attr': 'local', 'abbr': 'hf-base-model', 'batch_size': 1}

        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['batch_size'], 1)
        config_manager.logger.warning.assert_not_called()

    def test_apply_cli_api_model_overrides_skips_missing_fields(self):
        """只覆盖配置中已存在的字段，缺失字段不新增"""
        self.args.api_key = 'sk-test'
        self.args.url = 'http://example.com/v1'
        config_manager = ConfigManager(self.args)
        model = {'type': VLLMCustomAPI, 'url': ''}  # 无 api_key 字段
        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['url'], 'http://example.com/v1')
        self.assertNotIn('api_key', model)

    def test_apply_cli_api_model_overrides_adds_prefill_concurrency(self):
        """prefill_concurrency 默认关闭，CLI 可将其加入已有模型配置"""
        self.args.prefill_concurrency = 8
        config_manager = ConfigManager(self.args)
        model = {'type': VLLMCustomAPI, 'stream': True}

        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['prefill_concurrency'], 8)

    def test_apply_cli_api_model_overrides_generation_kwargs(self):
        """--generation-kwargs 整体替换配置中的 generation_kwargs"""
        self.args.generation_kwargs = {'temperature': 0.5}
        config_manager = ConfigManager(self.args)
        model = {
            'type': VLLMCustomAPI,
            'generation_kwargs': {'temperature': 0.01, 'ignore_eos': False},
        }
        config_manager._apply_cli_api_model_overrides([model])

        self.assertEqual(model['generation_kwargs'], {'temperature': 0.5})

    def test_apply_cli_api_model_overrides_trust_remote_code_false(self):
        """--no-trust-remote-code（False）也应覆盖 True 的配置值"""
        self.args.trust_remote_code = False
        config_manager = ConfigManager(self.args)
        model = {'type': VLLMCustomAPI, 'trust_remote_code': True}
        config_manager._apply_cli_api_model_overrides([model])

        self.assertFalse(model['trust_remote_code'])

    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._apply_cli_api_model_overrides')
    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_models_config_applies_cli_overrides(self, mock_fromfile, mock_match_cfg_file, mock_apply):
        """--models 入口加载模型后应调用 CLI 覆盖逻辑"""
        mock_model_file = ('test_model', os.path.join(self.args.config_dir, 'models', 'test_model.py'))
        mock_match_cfg_file.return_value = [mock_model_file]
        mock_fromfile.return_value = {
            'models': [{'type': VLLMCustomAPI, 'model': ''}],
        }
        self.args.models = ['test_model']

        config_manager = ConfigManager(self.args)
        result = config_manager._load_models_config()

        mock_apply.assert_called_once_with(result)

    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._apply_cli_api_model_overrides')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    @mock.patch('ais_bench.benchmark.cli.config_manager.try_fill_in_custom_cfgs')
    @mock.patch('ais_bench.benchmark.cli.config_manager.CustomConfigChecker')
    def test_get_config_from_arg_config_file_applies_cli_overrides(self, mock_checker, mock_fill_in, mock_fromfile, mock_apply):
        """--config 入口的 models 也应被 CLI 覆盖逻辑处理"""
        models = [{'type': VLLMCustomAPI, 'model': ''}]
        mock_config = mock.MagicMock()
        mock_config.get.return_value = models
        mock_config.__getitem__.return_value = models
        mock_fromfile.return_value = mock_config
        mock_fill_in.return_value = mock_config
        self.args.config = os.path.join(self.args.config_dir, 'test_config.py')

        config_manager = ConfigManager(self.args)
        result = config_manager._get_config_from_arg()

        mock_apply.assert_called_once_with(models)
        self.assertEqual(result, mock_config)

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.datasets.custom.make_custom_dataset_config')
    def test_load_datasets_config_custom_dataset(self, mock_make_config, mock_match_cfg_file):
        """测试加载自定义数据集配置"""
        # 设置参数
        self.args.datasets = None
        self.args.custom_dataset_path = '/path/to/custom/dataset.jsonl'
        self.args.custom_dataset_infer_method = 'test_method'
        self.args.custom_dataset_data_type = 'text'
        self.args.custom_dataset_meta_path = '/path/to/meta'

        # 模拟make_custom_dataset_config的返回值
        expected_result = {
            'path': self.args.custom_dataset_path,
            'infer_method': self.args.custom_dataset_infer_method,
            'data_type': self.args.custom_dataset_data_type,
            'meta_path': self.args.custom_dataset_meta_path
        }
        mock_make_config.return_value = expected_result

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._load_datasets_config()

        # 验证结果
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['path'], self.args.custom_dataset_path)
        self.assertEqual(result[0]['infer_method'], self.args.custom_dataset_infer_method)
        self.assertEqual(result[0]['data_type'], self.args.custom_dataset_data_type)
        self.assertEqual(result[0]['meta_path'], self.args.custom_dataset_meta_path)

    def test_load_datasets_config_custom_dataset_relative_and_expanduser(self):
        """回归测试 Issue #732：CLI 传入相对路径或 ~/ 路径时应基于当前工作目录解析并正常构建数据集"""
        from ais_bench.benchmark.utils.config.build import build_dataset_from_cfg

        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as work_tmpdir, tempfile.TemporaryDirectory() as run_tmpdir:
            try:
                os.chdir(work_tmpdir)
                expected_cwd = os.getcwd()
                with open('custom_data.jsonl', 'w', encoding='utf-8') as f:
                    f.write(json.dumps({'question': '1+1=', 'A': '1', 'B': '2', 'C': '3', 'answer': 'B'}) + '\n')
                with open('custom_data.meta.json', 'w', encoding='utf-8') as f:
                    json.dump({'sampling_mode': 'default', 'request_count': 1}, f)

                self.args.datasets = None
                self.args.custom_dataset_path = './custom_data.jsonl'
                self.args.custom_dataset_infer_method = None
                self.args.custom_dataset_data_type = None
                self.args.custom_dataset_meta_path = './custom_data.meta.json'

                config_manager = ConfigManager(self.args)
                datasets = config_manager._load_datasets_config()

                self.assertEqual(len(datasets), 1)
                self.assertEqual(datasets[0]['path'], os.path.join(expected_cwd, 'custom_data.jsonl'))
                self.assertEqual(datasets[0]['meta_path'], os.path.join(expected_cwd, 'custom_data.meta.json'))

                # 验证构建出的自定义数据集配置不会再去 benchmark 目录查找相对路径文件
                os.chdir(run_tmpdir)
                built_ds = build_dataset_from_cfg(datasets[0])
                self.assertEqual(len(built_ds.test), 1)
                self.assertEqual(built_ds.test[0]['answer'], 'B')

                # 验证 ~/ 路径展开以及空字符串 meta_path 分支保持兼容
                with mock.patch.dict(
                    os.environ, {'HOME': expected_cwd, 'USERPROFILE': expected_cwd}, clear=False
                ):
                    self.args.custom_dataset_path = '~/custom_data.jsonl'
                    self.args.custom_dataset_meta_path = ''
                    tilde_datasets = config_manager._load_datasets_config()
                    self.assertEqual(tilde_datasets[0]['path'], os.path.join(expected_cwd, 'custom_data.jsonl'))
                    self.assertEqual(tilde_datasets[0]['meta_path'], '')
            finally:
                os.chdir(orig_cwd)

    def test_load_datasets_config_no_datasets_no_custom(self):
        """测试未指定数据集且未指定自定义数据集路径时的错误处理"""
        self.args.datasets = None
        config_manager = ConfigManager(self.args)

        for path in (None, ''):
            with self.subTest(path=path):
                self.args.custom_dataset_path = path
                with self.assertRaises(CommandError) as cm:
                    config_manager._load_datasets_config()
                self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CMD_MISS_REQUIRED_ARG.full_code)

    def test_direct_custom_dataset_paths_survive_config_dump_and_cwd_change(self):
        from mmengine.config import Config
        from ais_bench.benchmark.utils.config.build import build_dataset_from_cfg

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            launch_dir = root / 'launch'
            launch_dir.mkdir()
            worker_dir = root / 'worker'
            worker_dir.mkdir()
            (worker_dir / 'configs').mkdir()
            cache_dir = root / 'cache'
            cache_dir.mkdir()

            data_file = launch_dir / 'direct.csv'
            data_file.write_text('question,answer\n2+2=,4\n2+3=,5\n', encoding='utf-8')
            cached_file = cache_dir / 'fallback.csv'
            cached_file.write_text('question,answer\norigin,cache\n', encoding='utf-8')
            (cache_dir / 'root.csv').write_text('question,answer\norigin,root-cache\norigin,extra\n', encoding='utf-8')
            (worker_dir / 'fallback.csv').write_text('question,answer\norigin,worker\n', encoding='utf-8')
            builtin_file = Path('ais_bench/datasets/custom/qa.csv')
            (cache_dir / builtin_file.parent).mkdir(parents=True)
            (cache_dir / builtin_file).write_text('question,answer\norigin,builtin\n', encoding='utf-8')
            meta_file = launch_dir / 'selection.json'
            meta_file.write_text('{"request_count": 1}', encoding='utf-8')
            (worker_dir / 'selection.json').write_text('{"request_count": 2}', encoding='utf-8')
            config_file = root / 'input.py'
            cases = (
                ('ais_bench.benchmark.datasets.custom.CustomDataset', data_file.name, None, data_file, '4'),
                ('ais_bench.CustomDataset', data_file.name, None, data_file, '4'),
                ('CustomDataset', cached_file.name, None, cached_file, 'cache'),
                ('CustomDataset', builtin_file.as_posix(), None, None, 'builtin'),
                ('CustomDataset', '', 'root.csv', None, 'root-cache'),
            )

            try:
                self.args.mode = 'perf'
                self.args.num_prompts = None
                with mock.patch.dict(os.environ, {'AIS_BENCH_DATASETS_CACHE': os.path.join('..', 'cache')}):
                    for dataset_type, path, file_name, expected_file, answer in cases:
                        with self.subTest(dataset_type=dataset_type, path=path):
                            os.chdir(launch_dir)
                            config_file.write_text(
                                f"datasets = [dict(type={dataset_type!r}, path={path!r}, "
                                f"file_name={file_name!r}, meta_path='selection.json', "
                                "reader_cfg=dict(input_columns=['question'], output_column='answer'))]\n",
                                encoding='utf-8',
                            )
                            manager = ConfigManager(self.args)
                            manager.cfg = Config.fromfile(str(config_file), format_python_code=False)
                            manager.cfg.work_dir = str(worker_dir)
                            manager.cfg_time_str = 'test'
                            manager._fill_dataset_configs()
                            manager._dump_and_reload_config()

                            dataset_cfg = manager.cfg.datasets[0]
                            os.chdir(worker_dir)
                            loaded = build_dataset_from_cfg(dataset_cfg)
                            self.assertEqual(len(loaded.test), 1)
                            self.assertEqual(loaded.test[0]['answer'], answer)
                            self.assertEqual(dataset_cfg.meta_path, str(meta_file))
                            if expected_file is not None:
                                self.assertTrue(os.path.isabs(dataset_cfg.path))
                                self.assertTrue(os.path.samefile(dataset_cfg.path, expected_file))
                            else:
                                self.assertEqual(dataset_cfg.path, path)
            finally:
                os.chdir(original_cwd)

    def test_direct_custom_dataset_paths_use_resolved_dataset_class(self):
        from mmengine.config import Config

        from ais_bench.benchmark.datasets.custom import CustomDataset
        from ais_bench.benchmark.registry import LOAD_DATASET, Registry
        from ais_bench.benchmark.utils.config.build import build_dataset_from_cfg

        class ProjectDataset(CustomDataset):
            pass

        class OverrideDataset(CustomDataset):
            @staticmethod
            def load(path):
                return path

        module = ModuleType('pr743_custom_dataset_extension')
        module.ProjectDataset = ProjectDataset
        ProjectDataset.__module__ = module.__name__
        registered_name = 'test_custom_paths.CustomDataset'
        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(LOAD_DATASET.children):
            root = Path(tmp).resolve()
            launch = root / 'launch'
            worker = root / 'worker'
            launch.mkdir()
            worker.mkdir()
            (worker / 'configs').mkdir()
            for directory in (launch, worker):
                (directory / 'qa.csv').write_text(f'question,answer\norigin,{directory.name}\n', encoding='utf-8')
            registry = Registry('test_custom_paths', parent=LOAD_DATASET, scope='test_custom_paths')
            registry.register_module(name='CustomDataset', module=CustomDataset)
            self.args.mode = 'perf'
            self.args.num_prompts = None
            sys.modules[module.__name__] = module
            try:
                for dataset_type in (ProjectDataset, f'{module.__name__}.ProjectDataset', registered_name):
                    with self.subTest(dataset_type=dataset_type):
                        os.chdir(launch)
                        manager = ConfigManager(self.args)
                        manager.cfg = Config(dict(
                            datasets=[dict(
                                type=dataset_type, path='qa.csv',
                                reader_cfg=dict(input_columns=['question'], output_column='answer'),
                            )],
                            work_dir=str(worker),
                        ), format_python_code=False)
                        manager.cfg_time_str = 'test'
                        manager._fill_dataset_configs()
                        manager._dump_and_reload_config()
                        saved = manager.cfg.datasets[0]
                        os.chdir(worker)
                        self.assertEqual(build_dataset_from_cfg(saved).test[0]['answer'], 'launch')
                        self.assertEqual(saved.path, str(launch / 'qa.csv'))
                config = {'type': OverrideDataset, 'path': 'qa.csv'}
                manager.cfg = {'datasets': [config]}
                manager._fill_dataset_configs()
                self.assertEqual(config['path'], 'qa.csv')
            finally:
                os.chdir(original_cwd)
                sys.modules.pop(module.__name__, None)

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_datasets_config_with_suffix(self, mock_fromfile, mock_match_cfg_file):
        """测试加载带后缀的数据集配置"""
        # 配置模拟返回值
        mock_dataset_file = ('test_dataset', os.path.join(self.args.config_dir, 'datasets', 'test_dataset.py'))
        mock_match_cfg_file.return_value = [mock_dataset_file]
        mock_cfg = {'custom_suffix': [{'type': 'test_dataset', 'abbr': 'test', 'reader_cfg': {}, 'infer_cfg': {}, 'eval_cfg': {}}]}
        mock_fromfile.return_value = mock_cfg

        # 设置参数
        self.args.datasets = ['test_dataset/custom_suffix']

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._load_datasets_config()

        # 验证结果
        self.assertEqual(result, mock_cfg['custom_suffix'])

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_datasets_config_missing_suffix_param(self, mock_fromfile, mock_match_cfg_file):
        """测试数据集配置文件缺少指定后缀参数"""
        # 配置模拟返回值
        mock_dataset_file = ('test_dataset', os.path.join(self.args.config_dir, 'datasets', 'test_dataset.py'))
        mock_match_cfg_file.return_value = [mock_dataset_file]
        mock_cfg = {'other_param': 'value'}  # 缺少_datasets后缀参数
        mock_fromfile.return_value = mock_cfg

        # 设置参数
        self.args.datasets = ['test_dataset']

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)

        # 验证异常
        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._load_datasets_config()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM.full_code)

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_summarizers_config_with_key(self, mock_fromfile, mock_match_cfg_file):
        """测试加载带键的摘要器配置"""
        # 配置模拟返回值
        mock_summarizer_file = ('test_summarizer', os.path.join(self.args.config_dir, 'summarizers', 'test_summarizer.py'))
        mock_match_cfg_file.return_value = [mock_summarizer_file]
        mock_cfg = {'custom_summarizer': {'attr': {}}}
        mock_fromfile.return_value = mock_cfg

        # 设置参数
        self.args.summarizer = 'test_summarizer/custom_summarizer'

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._load_summarizers_config()

        # 验证结果
        self.assertEqual(result, mock_cfg['custom_summarizer'])

    @mock.patch('ais_bench.benchmark.cli.config_manager.match_cfg_file')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_load_summarizers_config_default(self, mock_fromfile, mock_match_cfg_file):
        """测试加载默认摘要器配置"""
        # 配置模拟返回值
        mock_summarizer_file = ('example', os.path.join(self.args.config_dir, 'summarizers', 'example.py'))
        mock_match_cfg_file.return_value = [mock_summarizer_file]
        mock_cfg = {'summarizer': {'attr': {}}}
        mock_fromfile.return_value = mock_cfg

        # 设置参数
        self.args.summarizer = None

        # 创建ConfigManager实例并调用方法
        config_manager = ConfigManager(self.args)
        result = config_manager._load_summarizers_config()

        # 验证结果
        self.assertEqual(result, mock_cfg['summarizer'])

    @mock.patch('os.makedirs')
    def test_update_and_init_work_dir_with_work_dir(self, mock_makedirs):
        """测试使用指定工作目录"""
        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        # 使用模拟对象而不是字典，因为代码中使用了属性访问
        mock_cfg = mock.MagicMock()
        mock_cfg.work_dir = self.args.work_dir
        config_manager.cfg = mock_cfg

        # 调用方法
        config_manager._update_and_init_work_dir()

        # 验证结果
        expected_work_dir = os.path.join(self.args.work_dir, self.args.dir_time_str)
        mock_cfg.__setitem__.assert_called_with('work_dir', expected_work_dir)
        # 修正断言：实际使用的是基础工作目录而不是带时间戳的目录
        mock_makedirs.assert_called_with(os.path.join(self.args.work_dir, 'configs'), exist_ok=True)

    @mock.patch('os.makedirs')
    def test_update_and_init_work_dir_default_work_dir(self, mock_makedirs):
        """测试使用默认工作目录"""
        # 设置参数
        self.args.work_dir = None

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        # 使用模拟对象而不是字典
        mock_cfg = mock.MagicMock()
        # 模拟setdefault方法
        default_work_dir = 'outputs/default'
        mock_cfg.setdefault.return_value = default_work_dir
        # 确保属性访问也返回相同的值
        mock_cfg.work_dir = default_work_dir
        config_manager.cfg = mock_cfg

        # 调用方法
        config_manager._update_and_init_work_dir()

        # 验证结果
        mock_cfg.setdefault.assert_called_with('work_dir', os.path.join('outputs', 'default'))
        expected_work_dir = os.path.join(default_work_dir, self.args.dir_time_str)
        mock_cfg.__setitem__.assert_called_with('work_dir', expected_work_dir)
        # 修正断言：实际使用的是基础工作目录而不是带时间戳的目录
        mock_makedirs.assert_called_with(os.path.join(default_work_dir, 'configs'), exist_ok=True)

    @mock.patch('os.makedirs')
    @mock.patch('os.path.exists')
    @mock.patch('os.listdir')
    def test_update_and_init_work_dir_reuse_latest(self, mock_listdir, mock_exists, mock_makedirs):
        """测试重用最新实验结果"""
        # 配置模拟返回值
        mock_exists.return_value = True
        mock_listdir.return_value = ['20230101_000000', '20230102_000000']

        # 设置参数
        self.args.reuse = 'latest'

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        # 使用模拟对象而不是字典
        mock_cfg = mock.MagicMock()
        mock_cfg.work_dir = self.args.work_dir
        config_manager.cfg = mock_cfg

        # 调用方法
        config_manager._update_and_init_work_dir()

        # 验证结果
        expected_work_dir = os.path.join(self.args.work_dir, '20230102_000000')
        mock_cfg.__setitem__.assert_called_with('work_dir', expected_work_dir)
        mock_exists.assert_called_with(self.args.work_dir)
        mock_listdir.assert_called_with(self.args.work_dir)
        # 修正断言：实际使用的是基础工作目录而不是带时间戳的目录
        mock_makedirs.assert_called_with(os.path.join(self.args.work_dir, 'configs'), exist_ok=True)

    @mock.patch('os.makedirs')
    @mock.patch('os.path.exists')
    def test_update_and_init_work_dir_reuse_no_results(self, mock_exists, mock_makedirs):
        """测试重用不存在的实验结果"""
        # 配置模拟返回值
        mock_exists.return_value = False

        # 设置参数
        self.args.reuse = 'latest'
        work_dir_value = self.args.work_dir

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        # 使用模拟对象而不是字典
        mock_cfg = mock.MagicMock()
        mock_cfg.work_dir = work_dir_value
        config_manager.cfg = mock_cfg

        # 调用方法
        config_manager._update_and_init_work_dir()

        # 验证结果
        expected_work_dir = os.path.join(work_dir_value, self.args.dir_time_str)
        mock_cfg.__setitem__.assert_called_with('work_dir', expected_work_dir)
        mock_exists.assert_called_with(work_dir_value)
        # 修正断言：实际使用的是基础工作目录而不是带时间戳的目录
        mock_makedirs.assert_called_with(os.path.join(work_dir_value, 'configs'), exist_ok=True)

    def test_update_cfg_of_workflow(self):
        """测试更新工作流配置"""
        # 创建模拟工作流
        mock_work1 = mock.MagicMock()
        mock_work1.update_cfg.return_value = {'updated': True}
        mock_work2 = mock.MagicMock()
        mock_work2.update_cfg.return_value = {'final': 'config'}
        workflow = [mock_work1, mock_work2]

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {'initial': 'config'}

        # 调用方法
        config_manager._update_cfg_of_workflow(workflow)

        # 验证结果
        mock_work1.update_cfg.assert_called_once_with({'initial': 'config'})
        mock_work2.update_cfg.assert_called_once_with({'updated': True})
        self.assertEqual(config_manager.cfg, {'final': 'config'})

    @mock.patch('os.makedirs')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_dump_and_reload_config(self, mock_fromfile, mock_makedirs):
        """测试转储和重新加载配置"""
        # 创建模拟配置
        mock_cfg = mock.MagicMock()
        mock_cfg.work_dir = self.args.work_dir
        mock_loaded_cfg = mock.MagicMock()
        mock_fromfile.return_value = mock_loaded_cfg

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        config_manager.cfg = mock_cfg
        config_manager.cfg_time_str = self.args.dir_time_str

        # 调用方法
        config_manager._dump_and_reload_config()

        # 验证结果
        mock_cfg.dump.assert_called_once()
        # 顶层 num_prompts 无消费方，不再写入落盘配置
        mock_cfg.__setitem__.assert_not_called()
        mock_fromfile.assert_called_once()

    @mock.patch('os.makedirs')
    def test_dump_and_reload_config_invalid_num_prompts(self, mock_makedirs):
        """测试无效的提示数量"""
        # 设置无效的提示数量
        self.args.num_prompts = 0

        # 创建模拟配置
        mock_cfg = mock.MagicMock()
        mock_cfg.work_dir = self.args.work_dir

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        config_manager.cfg = mock_cfg
        config_manager.cfg_time_str = self.args.dir_time_str

        # 验证异常
        with self.assertRaises(CommandError) as cm:
            config_manager._dump_and_reload_config()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.INVALID_ARG_VALUE_IN_CMD.full_code)

    @mock.patch('os.makedirs')
    @mock.patch('ais_bench.benchmark.cli.config_manager.Config.fromfile')
    def test_dump_and_reload_config_load_error(self, mock_fromfile, mock_makedirs):
        """测试重新加载配置时出错"""
        # 配置模拟抛出异常
        mock_fromfile.side_effect = Exception("Invalid syntax")

        # 创建模拟配置
        mock_cfg = mock.MagicMock()
        mock_cfg.work_dir = self.args.work_dir

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)
        config_manager.cfg = mock_cfg
        config_manager.cfg_time_str = self.args.dir_time_str

        # 验证异常
        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._dump_and_reload_config()
        self.assertEqual(cm.exception.error_code_str, TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT.full_code)

    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._get_config_from_arg')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._update_and_init_work_dir')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._update_cfg_of_workflow')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._dump_and_reload_config')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._fill_dataset_configs')
    def test_load_config(self, mock_fill_dataset_configs, mock_dump_reload, mock_update_workflow, mock_update_work_dir, mock_get_config):
        """测试加载配置"""
        # 配置模拟返回值 - 需要包含datasets键
        mock_cfg = {
            'test': 'config',
            'datasets': [{'reader_cfg': {}, 'infer_cfg': {'retriever': {}}}],
            'models': [{'path': '/path/to/model'}],
            'cli_args': {'num_prompts': None}
        }
        mock_get_config.return_value = mock_cfg

        # 创建模拟工作流
        mock_workflow = [mock.MagicMock()]

        # 创建ConfigManager实例
        config_manager = ConfigManager(self.args)

        # 调用方法
        result = config_manager.load_config(mock_workflow)

        # 验证结果
        mock_get_config.assert_called_once()
        mock_update_work_dir.assert_called_once()
        mock_fill_dataset_configs.assert_called_once()
        mock_update_workflow.assert_called_once_with(mock_workflow)
        mock_dump_reload.assert_called_once()
        self.assertEqual(result, config_manager.cfg)

    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._update_and_init_work_dir')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._get_config_from_arg')
    def test_load_config_rejects_schedule_conflict_before_task_setup(
        self, mock_get_config, mock_update_work_dir
    ):
        mock_get_config.return_value = {
            'models': [{
                'abbr': 'vllm-api-stream-chat',
                'stream': True,
                'prefill_concurrency': 4,
                'request_rate': 4,
            }],
            'datasets': [],
        }
        config_manager = ConfigManager(self.args)

        with self.assertRaisesRegex(
            AISBenchConfigError,
            'prefill_concurrency=4 conflicts with request_rate/traffic_cfg',
        ):
            config_manager.load_config([])

        mock_update_work_dir.assert_not_called()

    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._init_response_anomaly_config')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._update_and_init_work_dir')
    @mock.patch('ais_bench.benchmark.cli.config_manager.ConfigManager._get_config_from_arg')
    def test_load_config_revalidates_schedule_after_sweep_overrides(
        self, mock_get_config, mock_update_work_dir, mock_init_anomaly
    ):
        mock_get_config.return_value = {
            'models': [{
                'abbr': 'vllm-api-stream-chat',
                'stream': True,
                'use_timestamp': False,
                'prefill_concurrency': 4,
                'request_rate': 0,
            }],
            'datasets': [],
        }
        config_manager = ConfigManager(self.args)

        def enable_timestamp_override():
            config_manager.cfg['models'][0]['use_timestamp'] = True

        with mock.patch.object(
            config_manager,
            '_expand_sweep_configs',
            side_effect=enable_timestamp_override,
        ):
            with self.assertRaisesRegex(
                AISBenchConfigError,
                'use_timestamp=True conflicts with prefill_concurrency=4',
            ):
                config_manager.load_config([])

        mock_update_work_dir.assert_called_once()
        mock_init_anomaly.assert_called_once()

    def _service_model(self, **overrides):
        """A service model that passes the response anomaly whitelist and
        model-resource checks (chat backend + tokenizer path fallback)."""
        model = {
            'abbr': 'model',
            'attr': 'service',
            'type': VLLMCustomAPIChat,
            'generation_kwargs': {},
            'path': self.tokenizer_dir,
        }
        model.update(overrides)
        return model

    def test_response_anomaly_rejected_in_perf_mode(self):
        """响应异常检测不支持性能模式。"""
        self.args.mode = 'perf'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [{'abbr': 'model', 'attr': 'service'}],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError):
            config_manager._init_response_anomaly_config()

    def test_response_anomaly_rejected_for_agent_model(self):
        """响应异常检测不支持 Agent 模型。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [{'abbr': 'agent-model', 'agent_name': 'x', 'attr': 'service'}],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError):
            config_manager._init_response_anomaly_config()

    def test_response_anomaly_config_enabled_key_is_ignored(self):
        """配置文件中的 response_anomaly.enabled 不再生效：开关仅支持命令行。"""
        self.args.mode = 'all'
        self.args.response_anomaly = False  # 命令行未传 --response-anomaly
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'response_anomaly': {'enabled': True},  # 配置文件写 enabled=True
            'models': [self._service_model()],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        # 配置文件的 enabled 被忽略，最终以命令行为准：未启用
        self.assertFalse(config_manager.cfg['response_anomaly']['enabled'])
        # 未启用时不注入 logprobs 请求参数
        generation_kwargs = config_manager.cfg['models'][0]['generation_kwargs']
        self.assertNotIn('response_anomaly_enabled', generation_kwargs)

    def test_response_anomaly_cli_switch_enables_detection(self):
        """仅命令行 --response-anomaly 能开启检测（无 --no- 关闭形态）。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [self._service_model()],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        self.assertTrue(config_manager.cfg['response_anomaly']['enabled'])
        generation_kwargs = config_manager.cfg['models'][0]['generation_kwargs']
        self.assertTrue(generation_kwargs['response_anomaly_enabled'])

    def test_response_anomaly_injects_request_kwargs(self):
        """启用响应异常检测时为 service 模型注入 logprobs 与内部开关。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [self._service_model()],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        generation_kwargs = config_manager.cfg['models'][0]['generation_kwargs']
        self.assertTrue(generation_kwargs['logprobs'])
        self.assertEqual(generation_kwargs['top_logprobs'], 20)
        self.assertTrue(generation_kwargs['response_anomaly_enabled'])
        self.assertTrue(config_manager.cfg['response_anomaly']['enabled'])
        self.assertEqual(
            config_manager.cfg['response_anomaly']['payload_retention'],
            'anomalies',
        )
        self.assertEqual(
            config_manager.cfg['response_anomaly']['payload_storage'],
            {
                'format': 'jsonl',
                'compression': 'zstd',
                'compression_level': 3,
                'rows_per_shard': 2000,
            },
        )

    def test_response_anomaly_injects_request_kwargs_without_generation_kwargs(self):
        """模型配置省略 generation_kwargs 时，注入仍需写回模型配置。

        mmengine 的 ConfigDict.setdefault 返回传入的裸 dict，而写入的是另一个
        转换后的对象，因此必须从 model_cfg 重新取值（issue #763）。
        """
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        model = ConfigDict(self._service_model())
        model.pop('generation_kwargs')
        config_manager.cfg = {
            'models': [model],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        generation_kwargs = config_manager.cfg['models'][0]['generation_kwargs']
        self.assertIsInstance(generation_kwargs, dict)
        self.assertTrue(generation_kwargs['logprobs'])
        self.assertEqual(generation_kwargs['top_logprobs'], 20)
        self.assertTrue(generation_kwargs['response_anomaly_enabled'])

    def test_response_anomaly_accepts_full_path_model_type(self):
        """配置快照中的 type 为完整类路径时仍识别为受支持模型（issue #763）。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    type='ais_bench.benchmark.models.api_models.'
                    'vllm_custom_api_chat.VLLMCustomAPIChat'
                )
            ],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        generation_kwargs = config_manager.cfg['models'][0]['generation_kwargs']
        self.assertTrue(generation_kwargs['response_anomaly_enabled'])

    def test_response_anomaly_rejects_unsupported_full_path_model_type(self):
        """非受支持模型的完整类路径仍需被拒绝，避免短名归一化放宽校验。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    type='ais_bench.benchmark.models.api_models.'
                    'triton_api.TritonCustomAPI'
                )
            ],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError) as ctx:
            config_manager._init_response_anomaly_config()
        self.assertIn('not supported for model', str(ctx.exception))

    def test_response_anomaly_injects_payload_storage_into_service_models(self):
        """work_dir 初始化后，为 service 模型注入 payload 运行时配置。"""
        config_manager = ConfigManager(self.args)
        service_model = self._service_model(abbr='service-model')
        local_model = {'abbr': 'local-model', 'attr': 'local'}
        config_manager.cfg = {
            'work_dir': '/test/workdir',
            'response_anomaly': {
                'enabled': True,
                'payload_storage': {
                    'format': 'jsonl',
                    'compression': 'zstd',
                },
            },
            'models': [service_model, local_model],
        }

        config_manager._inject_response_anomaly_payload_storage()

        self.assertEqual(
            service_model['response_anomaly_payload_storage'],
            {
                'work_dir': '/test/workdir',
                'model_abbr': 'service-model',
                'format': 'jsonl',
                'compression': 'zstd',
            },
        )
        self.assertNotIn('response_anomaly_payload_storage', local_model)

    def test_response_anomaly_skips_payload_storage_when_disabled(self):
        """异常检测关闭时不向模型配置添加运行时字段。"""
        config_manager = ConfigManager(self.args)
        model_cfg = self._service_model()
        config_manager.cfg = {
            'work_dir': '/test/workdir',
            'response_anomaly': {'enabled': False},
            'models': [model_cfg],
        }

        config_manager._inject_response_anomaly_payload_storage()

        self.assertNotIn('response_anomaly_payload_storage', model_cfg)

    def test_response_anomaly_rejects_invalid_payload_retention(self):
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'response_anomaly': {'payload_retention': 'sometimes'},
            'models': [self._service_model()],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError):
            config_manager._init_response_anomaly_config()

    def test_response_anomaly_cli_payload_retention_overrides_config(self):
        self.args.mode = 'all'
        self.args.response_anomaly = True
        self.args.response_anomaly_payload_retention = 'none'
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'response_anomaly': {'payload_retention': 'all'},
            'models': [self._service_model()],
            'datasets': [],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        self.assertEqual(
            config_manager.cfg['response_anomaly']['payload_retention'],
            'none',
        )

    def test_response_anomaly_rejects_invalid_payload_storage(self):
        self.args.mode = 'all'
        self.args.response_anomaly = True
        for payload_storage in (
            {'format': 'parquet'},
            {'compression': 'gzip'},
            {'compression_level': 0},
            {'compression_level': True},
            {'rows_per_shard': 0},
            {'rows_per_shard': True},
        ):
            config_manager = ConfigManager(self.args)
            config_manager.cfg = {
                'response_anomaly': {
                    'payload_storage': payload_storage,
                },
                'models': [self._service_model()],
                'datasets': [],
                'cli_args': {},
            }

            with self.subTest(payload_storage=payload_storage):
                with self.assertRaises(AISBenchConfigError):
                    config_manager._init_response_anomaly_config()

    def test_response_anomaly_overrides_explicit_logprobs_config(self):
        """启用异常检测时强制覆盖模型里显式的 logprobs/top_logprobs。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    generation_kwargs={
                        'logprobs': False,
                        'top_logprobs': 5,
                    },
                )
            ],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        generation_kwargs = config_manager.cfg['models'][0]['generation_kwargs']
        self.assertIs(generation_kwargs['logprobs'], True)
        self.assertEqual(generation_kwargs['top_logprobs'], 20)
        self.assertTrue(generation_kwargs['response_anomaly_enabled'])

    def test_response_anomaly_rejects_configurable_top_logprobs(self):
        """异常检测使用固定 top_logprobs，不允许外部修改。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'response_anomaly': {'top_logprobs': 30},
            'models': [self._service_model()],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError):
            config_manager._init_response_anomaly_config()

    def test_response_anomaly_merges_model_level_config(self):
        """模型级 response_anomaly 配置覆盖全局配置。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    response_anomaly={
                        'model_name': 'Custom-Name',
                        'model_path': self.tokenizer_dir,
                        'top_logprobs': 20,
                    },
                )
            ],
            'datasets': [{'abbr': 'dataset'}],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        model_anomaly_cfg = config_manager.cfg['models'][0]['response_anomaly']
        self.assertEqual(model_anomaly_cfg['model_name'], 'Custom-Name')
        self.assertEqual(model_anomaly_cfg['model_path'], self.tokenizer_dir)
        self.assertNotIn('top_logprobs', model_anomaly_cfg)
        self.assertEqual(
            config_manager.cfg['models'][0]['generation_kwargs']['top_logprobs'],
            20,
        )

    def test_response_anomaly_rejected_in_eval_viz_judge_modes(self):
        """单开 eval/viz/judge 模式不支持响应异常检测。"""
        for mode in ('eval', 'viz', 'judge'):
            self.args.mode = mode
            self.args.response_anomaly = True
            config_manager = ConfigManager(self.args)
            config_manager.cfg = {
                'models': [self._service_model()],
                'datasets': [],
                'cli_args': {},
            }
            with self.subTest(mode=mode):
                with self.assertRaises(AISBenchConfigError) as cm:
                    config_manager._init_response_anomaly_config()
                self.assertIn('not supported in mode', str(cm.exception))

    def test_response_anomaly_rejected_for_unsupported_model_class(self):
        """completions 后端（VLLMCustomAPI）无法返回 token id，应被拦截。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(type=VLLMCustomAPI),
            ],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._init_response_anomaly_config()
        self.assertIn('VLLMCustomAPIChat', str(cm.exception))

    def test_response_anomaly_rejected_for_local_models(self):
        """本地模型不在检测范围，白名单检查应跳过（由 service 校验兜底）。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                {
                    'abbr': 'local-model',
                    'attr': 'local',
                    'path': self.tokenizer_dir,
                }
            ],
            'datasets': [],
            'cli_args': {},
        }

        # 无 service 模型时报错（白名单不应先对 local 模型误报）。
        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._init_response_anomaly_config()
        self.assertIn('no service model', str(cm.exception))

    def test_response_anomaly_model_path_falls_back_to_model_path_field(self):
        """response_anomaly.model_path 未配置时回退模型 path 字段（tokenizer 目录）。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [self._service_model()],
            'datasets': [],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        model_anomaly_cfg = config_manager.cfg['models'][0]['response_anomaly']
        self.assertEqual(model_anomaly_cfg['model_path'], self.tokenizer_dir)

    def test_response_anomaly_rejects_invalid_model_path_field(self):
        """模型 path 指向不存在目录时应报错并说明原因。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [self._service_model(path='/nonexistent/tokenizer-dir')],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._init_response_anomaly_config()
        self.assertIn('non-existent directory', str(cm.exception))

    def test_response_anomaly_rejects_missing_model_resources(self):
        """无 model_path 也无 msprobe 三件套时直接报错，不回退 msProbe 默认。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [self._service_model(path='')],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._init_response_anomaly_config()
        message = str(cm.exception)
        self.assertIn('msprobe_mtype_path', message)
        self.assertIn('msprobe_token2category_dir', message)
        self.assertIn('ais_bench-gen-response-anomaly-config', message)

    def test_response_anomaly_accepts_explicit_msprobe_paths(self):
        """显式配置 mtype + token2category（真实存在）+ model_name 时无需 model_path。"""
        import os as _os

        mtype_path = _os.path.join(self.tokenizer_dir, 'mtype_config.json')
        tk2cat_dir = _os.path.join(self.tokenizer_dir, 'token2category')
        open(mtype_path, 'w').close()
        _os.makedirs(tk2cat_dir, exist_ok=True)

        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    path='',
                    response_anomaly={
                        'model_name': 'Qwen3-30B-A3B',
                        'msprobe_mtype_path': mtype_path,
                        'msprobe_token2category_dir': tk2cat_dir,
                    },
                )
            ],
            'datasets': [],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        model_anomaly_cfg = config_manager.cfg['models'][0]['response_anomaly']
        self.assertEqual(model_anomaly_cfg['msprobe_mtype_path'], mtype_path)
        self.assertEqual(model_anomaly_cfg['model_name'], 'Qwen3-30B-A3B')
        self.assertIsNone(model_anomaly_cfg['model_path'])

    def test_response_anomaly_model_name_falls_back_to_path_basename(self):
        """未配置 model_name 时回退 model_path 目录名，而不是模型 abbr。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    abbr='vllm-api-general-chat',
                    response_anomaly={},
                )
            ],
            'datasets': [],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        model_anomaly_cfg = config_manager.cfg['models'][0]['response_anomaly']
        self.assertEqual(
            model_anomaly_cfg['model_name'],
            os.path.basename(os.path.normpath(self.tokenizer_dir)),
        )
        self.assertNotEqual(model_anomaly_cfg['model_name'], 'vllm-api-general-chat')

    def test_response_anomaly_model_name_falls_back_to_global_model_path(self):
        """顶层全局块 model_path（未填 model_name）也参与 model_name 推导。"""
        import os as _os

        global_model_dir = _os.path.join(self.tokenizer_dir, 'Qwen3-30B-A3B')
        _os.makedirs(global_model_dir, exist_ok=True)

        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'response_anomaly': {'model_path': global_model_dir},
            'models': [
                self._service_model(path='', response_anomaly={}),
            ],
            'datasets': [],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        model_anomaly_cfg = config_manager.cfg['models'][0]['response_anomaly']
        self.assertEqual(model_anomaly_cfg['model_name'], 'Qwen3-30B-A3B')

    def test_response_anomaly_model_level_model_path_beats_global(self):
        """模型级 model_path 优先于全局块 model_path 推导 model_name。"""
        import os as _os

        global_dir = _os.path.join(self.tokenizer_dir, 'GlobalModel')
        model_dir = _os.path.join(self.tokenizer_dir, 'ModelLevelModel')
        _os.makedirs(global_dir, exist_ok=True)
        _os.makedirs(model_dir, exist_ok=True)

        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'response_anomaly': {'model_path': global_dir},
            'models': [
                self._service_model(
                    path='',
                    response_anomaly={'model_path': model_dir},
                ),
            ],
            'datasets': [],
            'cli_args': {},
        }

        config_manager._init_response_anomaly_config()

        model_anomaly_cfg = config_manager.cfg['models'][0]['response_anomaly']
        self.assertEqual(model_anomaly_cfg['model_name'], 'ModelLevelModel')

    def test_response_anomaly_explicit_paths_require_model_name(self):
        """显式 msprobe 路径但缺 model_name 时应启动报错，而非静默用 abbr 匹配失败。"""
        import os as _os

        mtype_path = _os.path.join(self.tokenizer_dir, 'mtype_config.json')
        tk2cat_dir = _os.path.join(self.tokenizer_dir, 'token2category')
        open(mtype_path, 'w').close()
        _os.makedirs(tk2cat_dir, exist_ok=True)

        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    path='',
                    response_anomaly={
                        'msprobe_mtype_path': mtype_path,
                        'msprobe_token2category_dir': tk2cat_dir,
                    },
                )
            ],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._init_response_anomaly_config()
        self.assertIn('model_name', str(cm.exception))

    def test_response_anomaly_rejects_nonexistent_msprobe_paths(self):
        """显式配置的 msProbe 路径不存在时启动即报错，而不是运行期全 failed。"""
        self.args.mode = 'all'
        self.args.response_anomaly = True
        config_manager = ConfigManager(self.args)
        config_manager.cfg = {
            'models': [
                self._service_model(
                    path='',
                    response_anomaly={
                        'model_name': 'Qwen3-30B-A3B',
                        'msprobe_mtype_path': '/workspace/missing/mtype_config.json',
                        'msprobe_token2category_dir': '/workspace/missing/token2category',
                    },
                )
            ],
            'datasets': [],
            'cli_args': {},
        }

        with self.assertRaises(AISBenchConfigError) as cm:
            config_manager._init_response_anomaly_config()
        message = str(cm.exception)
        self.assertIn('do not exist', message)
        self.assertIn('/workspace/missing/mtype_config.json', message)
        self.assertIn('/workspace/missing/token2category', message)

class TestSweepPairing(unittest.TestCase):
    """--batch-size ↔ --num-prompts 一一对应与并发窗口校验。"""

    def test_normalize_sweep_arg(self):
        self.assertIsNone(_normalize_sweep_arg(None))
        self.assertEqual(_normalize_sweep_arg([8]), 8)
        self.assertEqual(_normalize_sweep_arg([8, 16]), [8, 16])
        self.assertEqual(_normalize_sweep_arg("8"), 8)

    def test_normalize_empty_list_raises(self):
        with self.assertRaises(AISBenchConfigError):
            _normalize_sweep_arg([])

    def test_paired_strategy(self):
        pairs, warnings = validate_pairing([1, 8], [1, 8])
        self.assertEqual(pairs, [(1, 1), (8, 8)])
        self.assertEqual(warnings, [])

    def test_one_side_list_raises(self):
        """一侧列表一侧标量：不支持广播，必须一一对应"""
        with self.assertRaises(AISBenchConfigError) as cm:
            validate_pairing([1, 8, 16], 16)
        self.assertEqual(
            cm.exception.error_code_str,
            TMAN_CODES.INVALID_ARG_VALUE_IN_CMD.full_code,
        )
        with self.assertRaises(AISBenchConfigError):
            validate_pairing(16, [1, 8, 16])

    def test_unequal_list_raises(self):
        with self.assertRaises(AISBenchConfigError) as cm:
            validate_pairing([1, 8], [1, 8, 16])
        self.assertEqual(
            cm.exception.error_code_str,
            TMAN_CODES.INVALID_ARG_VALUE_IN_CMD.full_code,
        )

    def test_duplicate_batch_size_raises(self):
        """重复并发档会拼出相同的 -bs{N} 后缀，需前置报错而非输出路径冲突"""
        with self.assertRaises(AISBenchConfigError) as cm:
            validate_pairing([8, 8], [4, 8])
        self.assertEqual(
            cm.exception.error_code_str,
            TMAN_CODES.INVALID_ARG_VALUE_IN_CMD.full_code,
        )
        self.assertIn("duplicate", str(cm.exception))
        with self.assertRaises(AISBenchConfigError):
            validate_pairing([8, 16, 8], None)

    def test_window_not_saturated_warning(self):
        """batch_size 大于生效请求数时，并发窗口跑不满 → WARNING"""
        _, warnings = validate_pairing(16, 8, request_count=8)
        self.assertTrue(any("concurrency window" in warning for warning in warnings))

    def test_scalar_pairing_warns_window_not_filled(self):
        """双标量（单档归一后的形态）同样要做并发窗口检查，不能跳过"""
        pairs, warnings = validate_pairing(64, 16, request_count=64)
        self.assertEqual(pairs, [(64, 16)])
        self.assertTrue(any("concurrency window" in warning for warning in warnings))

    def test_scalar_pairing_window_saturated_no_warning(self):
        """双标量且窗口能被填满时不告警"""
        _, warnings = validate_pairing(8, 16, request_count=16)
        self.assertEqual(warnings, [])

    def test_window_saturated_no_warning(self):
        """并发窗口能被请求数填满时不告警（含 num_prompts 大于 batch_size 的常见组合）"""
        _, warnings = validate_pairing(8, 10, request_count=10)
        self.assertEqual(warnings, [])

    def test_request_count_limits_effective_requests(self):
        """生效请求数取 min(num_prompts, request_count)"""
        _, warnings = validate_pairing(8, 16, request_count=4)
        self.assertTrue(any("concurrency window" in warning for warning in warnings))

    def test_test_range_set_skips_window_check(self):
        pairs, warnings = validate_pairing(16, 8, test_range_set=True)
        self.assertEqual(pairs, [(16, 8)])
        self.assertEqual(warnings, [])

    def test_missing_num_prompts_falls_back_to_full_dataset(self):
        """未配置 --num-prompts 时默认全量评测，按数据集全部样本判断并发窗口"""
        pairs, warnings = validate_pairing([64], None, request_count=16)
        self.assertEqual(pairs, [(64, None)])
        self.assertTrue(any("dataset samples" in warning for warning in warnings))

    def test_missing_num_prompts_and_request_count_skips_check(self):
        """两者都未配置时无法确定请求数，不告警"""
        pairs, warnings = validate_pairing([64], None)
        self.assertEqual(pairs, [(64, None)])
        self.assertEqual(warnings, [])


class TestExpandSweepCombinations(unittest.TestCase):
    """expand_sweep_combinations 的组合展开、校验与 manifest。"""

    SYNTHETIC_TYPE = "ais_bench.benchmark.datasets.synthetic.SyntheticDataset"

    def setUp(self):
        self.model_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.model_dir)

    def _model(self, abbr="qwen", stream=True, **overrides):
        model = {
            "type": "ais_bench.benchmark.models.VLLMCustomAPIChat",
            "abbr": abbr,
            "attr": "service",
            "path": self.model_dir,
            "stream": stream,
            "batch_size": 1,
            "max_out_len": 128,
            "generation_kwargs": {},
        }
        model.update(overrides)
        return model

    def _dataset(self, abbr="synthetic", request_count=64, test_range=None,
                 config_type="tokenid", request_size=1024, prefix_len=0):
        reader_cfg = {}
        if test_range is not None:
            reader_cfg["test_range"] = test_range
        return {
            "type": self.SYNTHETIC_TYPE,
            "abbr": abbr,
            "reader_cfg": reader_cfg,
            "infer_cfg": {"retriever": {}},
            "config": {
                "Type": config_type,
                "RequestCount": request_count,
                "TokenIdConfig": {
                    "RequestSize": request_size,
                    "PrefixLen": prefix_len,
                },
            },
        }

    def _args(self, **overrides):
        args = {
            "mode": "perf",
            "batch_size": None,
            "num_prompts": None,
            "request_count": None,
            "tokenid_config_request_size": None,
            "tokenid_config_prefix_len": None,
            "string_config_input": None,
            "string_config_output": None,
            "model_abbr": None,
            "dataset_abbr": None,
            "stream": None,
            "use_timestamp": None,
            "generation_kwargs": None,
            "max_num_workers": 1,
            "num_warmups": 1,
            "max_out_len": None,
            "cooldown": None,
        }
        args.update(overrides)
        return args

    def test_multi_combinations(self):
        result = expand_sweep_combinations(
            [self._model()], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        )

        self.assertEqual(len(result.models), 2)
        self.assertEqual([m["abbr"] for m in result.models], ["qwen-bs1", "qwen-bs8"])
        self.assertEqual([m["batch_size"] for m in result.models], [1, 8])
        self.assertEqual(
            [d["reader_cfg"]["test_range"] for d in result.datasets],
            ["[:1]", "[:8]"],
        )
        self.assertEqual(len(result.combinations), 2)
        for combo in result.combinations:
            self.assertIn(combo["models"][0], result.models)
            self.assertIn(combo["datasets"][0], result.datasets)
        self.assertEqual(result.sweep_cooldown_s, 5)
        self.assertIsNotNone(result.manifest)
        manifest_batch_sizes = [
            combo["batch_size"] for combo in result.manifest["combos"]
        ]
        self.assertEqual(manifest_batch_sizes, [1, 8])

    def test_cooldown_comes_from_cli(self):
        result = expand_sweep_combinations(
            [self._model()], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8], cooldown=2.5),
        )
        self.assertEqual(result.sweep_cooldown_s, 2.5)

    def test_duplicate_dataset_abbr_allowed_without_multi_sweep(self):
        """单档/非 sweep 路径沿用既有多数据集同名 abbr 合并行为，不受 V03 拦截"""
        datasets = [self._dataset(abbr="aime2024"), self._dataset(abbr="aime2024")]

        result = expand_sweep_combinations([self._model()], datasets, self._args())

        self.assertEqual([d["abbr"] for d in result.datasets], ["aime2024", "aime2024"])
        self.assertIsNone(result.manifest)

    def test_single_sweep_preserves_duplicate_dataset_abbr_with_combinations(self):
        """单档 + 显式配对：同名 abbr 的多条数据集（LLM-judge 的 SC/PQ）不得被覆盖丢失"""
        dataset_sc = self._dataset(abbr="gedit")
        dataset_sc["judge_metric"] = "SC"
        dataset_pq = self._dataset(abbr="gedit")
        dataset_pq["judge_metric"] = "PQ"
        model = self._model(abbr="edit")

        result = expand_sweep_combinations(
            [model], [dataset_sc, dataset_pq],
            self._args(batch_size=8),
            combinations=[
                dict(models=[model], datasets=[dataset_sc, dataset_pq]),
            ],
        )

        self.assertEqual(
            [dataset["judge_metric"] for dataset in result.datasets], ["SC", "PQ"]
        )
        # 单值 `--batch-size` 仍需覆盖到模型
        self.assertEqual(result.models[0]["batch_size"], 8)
        # 单档 + 显式配对：组合仍需保留并按位置重建，覆盖才能写回 cfg
        self.assertEqual(len(result.combinations), 2)
        self.assertEqual(
            [combo["datasets"][0]["judge_metric"] for combo in result.combinations],
            ["SC", "PQ"],
        )
        self.assertIs(result.combinations[0]["datasets"][0], result.datasets[0])
        self.assertIs(result.combinations[1]["datasets"][0], result.datasets[1])
        self.assertIsNone(result.manifest)

    def test_single_sweep_multi_model_sets_model_path_per_model(self):
        """单档 + 多模型 + tokenid 数据集：每个组合必须使用自己的 model_path"""
        # V04 会校验 path 是否存在，必须用真实目录
        path_a = os.path.join(self.model_dir, "a")
        path_b = os.path.join(self.model_dir, "b")
        os.makedirs(path_a, exist_ok=True)
        os.makedirs(path_b, exist_ok=True)
        model_a = self._model(abbr="qwen-a", path=path_a)
        model_b = self._model(abbr="qwen-b", path=path_b)
        dataset = self._dataset()

        result = expand_sweep_combinations(
            [model_a, model_b], [dataset], self._args(batch_size=8),
        )

        self.assertEqual(len(result.combinations), 2)
        self.assertEqual(
            [combo["datasets"][0]["model_path"] for combo in result.combinations],
            [path_a, path_b],
        )
        self.assertEqual([m["abbr"] for m in result.models], ["qwen-a", "qwen-b"])
        self.assertTrue(all(m["batch_size"] == 8 for m in result.models))
        self.assertIsNone(result.manifest)

    def test_single_sweep_combinations_carry_overrides(self):
        """单档 + 显式配对：组合里的模型与数据集需携带单值覆盖"""
        model = self._model(abbr="edit")
        dataset_sc = self._dataset(abbr="gedit")
        dataset_sc["judge_metric"] = "SC"
        dataset_pq = self._dataset(abbr="gedit")
        dataset_pq["judge_metric"] = "PQ"

        result = expand_sweep_combinations(
            [model], [dataset_sc, dataset_pq],
            self._args(batch_size=8),
            combinations=[
                dict(models=[model], datasets=[dataset_sc, dataset_pq]),
            ],
        )

        self.assertEqual(len(result.combinations), 2)
        self.assertEqual(
            [combo["models"][0]["batch_size"] for combo in result.combinations], [8, 8]
        )
        self.assertEqual(
            [combo["datasets"][0]["judge_metric"] for combo in result.combinations],
            ["SC", "PQ"],
        )

    def test_single_sweep_combinations_receive_fill_overrides(self):
        """单档 + 显式配对：`--num-prompts` 需作用到组合内的数据集对象"""
        model = self._model(abbr="edit")
        dataset_sc = self._dataset(abbr="gedit")
        dataset_sc["judge_metric"] = "SC"
        dataset_pq = self._dataset(abbr="gedit")
        dataset_pq["judge_metric"] = "PQ"
        args = self._args(batch_size=8, num_prompts=10)

        result = expand_sweep_combinations(
            [model], [dataset_sc, dataset_pq], args,
            combinations=[
                dict(models=[model], datasets=[dataset_sc, dataset_pq]),
            ],
        )

        manager = ConfigManager.__new__(ConfigManager)
        manager.cfg = {
            "models": result.models,
            "datasets": result.datasets,
            "model_dataset_combinations": result.combinations,
            "cli_args": args,
        }
        manager._fill_dataset_configs()

        for combo in manager.cfg["model_dataset_combinations"]:
            self.assertEqual(
                combo["datasets"][0]["reader_cfg"]["test_range"], "[:10]"
            )

    def test_duplicate_dataset_abbr_rejected_in_multi_sweep(self):
        """多组合展开时同名 abbr 会导致输出路径冲突，V03 必须拦截"""
        datasets = [self._dataset(abbr="aime2024"), self._dataset(abbr="aime2024")]

        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()], datasets,
                self._args(batch_size=[1, 8], num_prompts=[1, 8]),
            )

        self.assertIn("Duplicate dataset abbr", str(cm.exception))

    def test_missing_num_prompts_uses_full_dataset(self):
        """未指定 --num-prompts 时按数据集全部样本请求，且不写 test_range"""
        result = expand_sweep_combinations(
            [self._model()], [self._dataset(request_count=32)],
            self._args(batch_size=[1, 8]),
        )

        self.assertEqual(len(result.combinations), 2)
        self.assertEqual(
            [combo["num_prompts"] for combo in result.manifest["combos"]],
            [32, 32],
        )
        self.assertTrue(
            all("test_range" not in d["reader_cfg"] for d in result.datasets)
        )

    def test_single_value_equivalent_path(self):
        result = expand_sweep_combinations(
            [self._model()], [self._dataset()],
            self._args(num_prompts=10),
        )

        self.assertEqual(result.combinations, [])
        self.assertIsNone(result.manifest)
        # 未显式给 --cooldown 时单档不产生冷却字段，避免默认值扩散到所有模式
        self.assertIsNone(result.sweep_cooldown_s)
        explicit = expand_sweep_combinations(
            [self._model()], [self._dataset()],
            self._args(num_prompts=10, cooldown=2.5),
        )
        self.assertEqual(explicit.sweep_cooldown_s, 2.5)
        self.assertEqual(result.models[0]["abbr"], "qwen")
        # 单值时 test_range 仍由 _fill_dataset_configs 写入
        self.assertNotIn("test_range", result.datasets[0]["reader_cfg"])

    def test_existing_test_range_is_kept(self):
        result = expand_sweep_combinations(
            [self._model()], [self._dataset(test_range="[:5]")],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        )

        for dataset in result.datasets:
            self.assertEqual(dataset["reader_cfg"]["test_range"], "[:5]")
        combos = result.manifest["combos"]
        self.assertTrue(all(combo["num_prompts"] is None for combo in combos))

    def test_abbr_suffix_is_idempotent(self):
        result = expand_sweep_combinations(
            [self._model(abbr="qwen-bs8")], [self._dataset()],
            self._args(batch_size=[8, 16], num_prompts=[8, 16]),
        )
        self.assertEqual([m["abbr"] for m in result.models], ["qwen-bs8", "qwen-bs8-bs16"])

    def test_multi_model_combinations_do_not_falsely_conflict(self):
        """多模型 × 多并发档下同一数据集 abbr 会重复出现，不应误判为冲突"""
        result = expand_sweep_combinations(
            [self._model(abbr="qwen"), self._model(abbr="qwen2")],
            [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        )

        self.assertEqual(len(result.models), 4)
        self.assertEqual(len(result.combinations), 4)
        self.assertEqual(
            [m["abbr"] for m in result.models],
            ["qwen-bs1", "qwen2-bs1", "qwen-bs8", "qwen2-bs8"],
        )
        output_pairs = {
            (m["abbr"], d["abbr"])
            for m, d in zip(result.models, result.datasets)
        }
        self.assertEqual(len(output_pairs), 4)

    def test_multi_model_model_path_not_overwritten_by_fill(self):
        """多模型 + 多档：_fill_dataset_configs 不得用 models[0] 覆盖各组合的 model_path"""
        other_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, other_dir)
        args = self._args(batch_size=[1, 8], num_prompts=[1, 8])
        result = expand_sweep_combinations(
            [
                self._model(abbr="qwen", path=self.model_dir),
                self._model(abbr="qwen2", path=other_dir),
            ],
            [self._dataset()],
            args,
        )

        manager = ConfigManager.__new__(ConfigManager)
        manager.cfg = {
            "models": result.models,
            "datasets": result.datasets,
            "cli_args": args,
        }
        manager._fill_dataset_configs()

        self.assertEqual(
            [dataset["model_path"] for dataset in result.datasets],
            [model["path"] for model in result.models],
        )
        self.assertEqual(
            {dataset["model_path"] for dataset in result.datasets},
            {self.model_dir, other_dir},
        )

    def test_combination_count_scales_with_batches_models_datasets(self):
        """档位数 × 模型数 × 数据集数 全量相乘：2×2×2=8，model abbr 按模型×档位唯一"""
        gsm8k = self._dataset(abbr="gsm8k")
        gsm8k["type"] = "ais_bench.benchmark.datasets.gsm8k.GSM8KDataset"

        result = expand_sweep_combinations(
            [self._model(abbr="qwen"), self._model(abbr="qwen2")],
            [self._dataset(), gsm8k],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        )

        # 每个组合各持一份模型/数据集副本，故长度均为 档位数 × 模型数 × 数据集数
        self.assertEqual(len(result.models), 2 * 2 * 2)
        self.assertEqual(len(result.datasets), 2 * 2 * 2)
        self.assertEqual(len(result.combinations), 2 * 2 * 2)
        self.assertEqual(len(result.manifest["combos"]), 8)
        # model abbr 按「模型 × 档位」唯一，同一模型在多数据集下重复出现
        model_abbrs = [model["abbr"] for model in result.models]
        self.assertEqual(len(set(model_abbrs)), 2 * 2)
        pairs = {
            (combo["models"][0]["abbr"], combo["datasets"][0]["abbr"])
            for combo in result.combinations
        }
        self.assertEqual(len(pairs), 8)

    def test_generation_kwargs_stream_rejected(self):
        """`--generation-kwargs` 携带 stream 会覆盖请求体 stream，启动前报错"""
        with self.assertRaises(AISBenchConfigError) as ctx:
            expand_sweep_combinations(
                [self._model()], [self._dataset()],
                self._args(generation_kwargs={"stream": True, "temperature": 0.1}),
            )
        message = str(ctx.exception)
        self.assertIn("generation-kwargs", message)
        self.assertIn("--stream", message)

    def test_manifest_is_desensitized(self):
        manifest = expand_sweep_combinations(
            [self._model(api_key="sk-secret")], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        ).manifest

        dumped = json.dumps(manifest, ensure_ascii=False)
        self.assertNotIn("sk-secret", dumped)
        self.assertNotIn(self.model_dir, dumped)
        self.assertEqual(manifest["schema_version"], 1)
        self.assertIn("ais_bench_version", manifest)
        self.assertEqual(len(manifest["combos"]), 2)

    def test_manifest_records_model_name(self):
        """manifest 记录服务端模型名（`--model-name` 覆盖后的 `model` 字段），供 HTML 报告展示"""
        manifest = expand_sweep_combinations(
            [self._model(model="Qwen3.8-27B-w8a8")], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        ).manifest

        self.assertEqual(
            [combo["model_config"]["model_name"] for combo in manifest["combos"]],
            ["Qwen3.8-27B-w8a8", "Qwen3.8-27B-w8a8"],
        )

    def test_existing_combinations_preserved(self):
        """配置已有 model_dataset_combinations 时按配对逐档展开，不改写成全笛卡尔"""
        models = [self._model(abbr="qwen"), self._model(abbr="qwen2")]
        datasets = [self._dataset(abbr="synthetic")]
        gsm8k = self._dataset(abbr="gsm8k")
        gsm8k["type"] = "ais_bench.benchmark.datasets.gsm8k.GSM8KDataset"
        datasets.append(gsm8k)

        result = expand_sweep_combinations(
            models, datasets,
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
            combinations=[
                dict(models=[models[0]], datasets=[datasets[0]]),
                dict(models=[models[1]], datasets=[datasets[0], datasets[1]]),
            ],
        )

        pairs = [
            (combo["models"][0]["abbr"], combo["datasets"][0]["abbr"])
            for combo in result.combinations
        ]
        self.assertEqual(
            pairs,
            [
                ("qwen-bs1", "synthetic"),
                ("qwen2-bs1", "synthetic"),
                ("qwen2-bs1", "gsm8k"),
                ("qwen-bs8", "synthetic"),
                ("qwen2-bs8", "synthetic"),
                ("qwen2-bs8", "gsm8k"),
            ],
        )
        self.assertEqual(len(result.manifest["combos"]), 6)

    def test_stream_override_skipped_for_local_model(self):
        """--stream 不对本地模型注入配置，也不触发非流式告警"""
        result = expand_sweep_combinations(
            [self._model(attr="local", stream=False)], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8], stream=True),
        )

        self.assertTrue(all(model["stream"] is False for model in result.models))
        self.assertFalse(any(
            "non-streaming" in warning
            for warning in result.manifest["warnings"]
        ))

    def test_stream_override_requires_existing_key(self):
        """仅覆盖已存在的字段，避免向不接受该参数的模型注入多余 kwarg"""
        model = self._model()
        model.pop("stream")
        result = expand_sweep_combinations(
            [model], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8], stream=True),
        )

        self.assertTrue(all("stream" not in item for item in result.models))

    def test_request_count_warns_on_non_synthetic_dataset(self):
        """--request-count 对非合成数据集不生效，需显式告警"""
        dataset = {
            "type": "Gsm8kDataset",
            "abbr": "gsm8k",
            "path": "dummy",
            "reader_cfg": {"test_range": ":5"},
        }
        result = expand_sweep_combinations(
            [self._model()], [dataset],
            self._args(batch_size=[1, 8], num_prompts=[1, 8], request_count=10),
        )

        self.assertTrue(any(
            "ignored for non-synthetic" in warning
            for warning in result.manifest["warnings"]
        ))

    def test_dataset_abbr_requires_single_dataset(self):
        """--dataset-abbr 配多个数据集会撞 abbr，需前置报错"""
        with self.assertRaises(AISBenchConfigError) as ctx:
            expand_sweep_combinations(
                [self._model()],
                [self._dataset(), self._dataset(abbr="synthetic_2")],
                self._args(dataset_abbr="shared"),
            )

        self.assertIn("requires exactly one dataset", str(ctx.exception))

    def test_v04_accepts_existing_file_path(self):
        """V04 与运行时一致使用 os.path.exists，文件路径也应通过"""
        result = expand_sweep_combinations(
            [self._model(path=os.path.abspath(__file__))],
            [self._dataset()],
            self._args(),
        )

        self.assertEqual(len(result.models), 1)

    def test_v04_reports_all_models(self):
        """多个模型路径非法时应全部报告，而不是只报第一条"""
        with self.assertRaises(AISBenchConfigError) as ctx:
            expand_sweep_combinations(
                [self._model(abbr="m1", path="/no/such/path_a"),
                 self._model(abbr="m2", path="/no/such/path_b")],
                [self._dataset()],
                self._args(batch_size=[1, 8], num_prompts=[1, 8]),
            )

        message = str(ctx.exception)
        self.assertIn("m1", message)
        self.assertIn("m2", message)

    def test_sweep_combo_count_limit(self):
        """多档展开超过上限时前置报错，提示拆批执行"""
        gsm8k = {
            "type": "Gsm8kDataset",
            "abbr": "gsm8k",
            "path": "dummy",
            "reader_cfg": {"test_range": ":5"},
        }
        batch_sizes = list(range(1, 102))
        with self.assertRaises(AISBenchConfigError) as ctx:
            expand_sweep_combinations(
                [self._model()], [self._dataset(), gsm8k],
                self._args(batch_size=batch_sizes, num_prompts=[1] * len(batch_sizes)),
            )

        self.assertIn("exceeding the limit", str(ctx.exception))

    def test_multi_sweep_requires_perf_mode(self):
        """多档 sweep 会把副本写回 cfg，非 perf 模式无统一去重，需前置报错"""
        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()], [self._dataset()],
                self._args(mode="all", batch_size=[1, 8]),
            )
        self.assertIn("only supported in", str(cm.exception))

    def test_multiple_synthetic_datasets_allowed_without_sweep(self):
        """配置文件路径/单档运行沿用既有行为，多合成数据集不被 V07 拦截"""
        result = expand_sweep_combinations(
            [self._model()], [self._dataset(), self._dataset(abbr="synthetic2")],
            self._args(),
        )

        self.assertEqual(result.combinations, [])
        self.assertEqual(
            [dataset["abbr"] for dataset in result.datasets],
            ["synthetic", "synthetic2"],
        )

    def test_multiple_synthetic_datasets_rejected(self):
        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()], [self._dataset(), self._dataset(abbr="synthetic2")],
                self._args(batch_size=[1, 8]),
            )
        self.assertIn("Only one random synthetic dataset", str(cm.exception))

    def test_invalid_batch_size_reported(self):
        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()], [self._dataset()],
                self._args(batch_size=[1, 0]),
            )
        self.assertIn("value #2", str(cm.exception))

    def test_prefix_len_exceeds_request_size_rejected(self):
        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()],
                [self._dataset(request_size=1024, prefix_len=2048)],
                self._args(batch_size=[1, 8]),
            )
        self.assertIn("PrefixLen", str(cm.exception))

    def test_tokenid_arg_with_string_dataset_rejected(self):
        dataset = self._dataset(config_type="string")
        dataset["config"]["StringConfig"] = {
            "Input": {"Method": "uniform", "Params": {"MinValue": 1, "MaxValue": 8}},
            "Output": {"Method": "uniform", "Params": {"MinValue": 1, "MaxValue": 8}},
        }
        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()], [dataset],
                self._args(batch_size=[1, 8], tokenid_config_request_size=512),
            )
        self.assertIn("tokenid", str(cm.exception))

    def test_use_timestamp_with_synthetic_rejected(self):
        with self.assertRaises(AISBenchConfigError) as cm:
            expand_sweep_combinations(
                [self._model()], [self._dataset()],
                self._args(batch_size=[1, 8], use_timestamp=True),
            )
        self.assertIn("use-timestamp", str(cm.exception))

    def test_non_stream_warning_keeps_ttft_invalid(self):
        result = expand_sweep_combinations(
            [self._model(stream=False)], [self._dataset()],
            self._args(batch_size=[1, 8], num_prompts=[1, 8]),
        )
        for combo in result.manifest["combos"]:
            self.assertFalse(combo["model_config"]["ttft_valid"])

    def test_max_num_workers_parallel_warning(self):
        with mock.patch(
            "ais_bench.benchmark.cli.sweep.logger"
        ) as mock_logger:
            expand_sweep_combinations(
                [self._model()], [self._dataset()],
                self._args(batch_size=[1, 8], num_prompts=[1, 8],
                           max_num_workers=4),
            )
        messages = [str(call) for call in mock_logger.warning.call_args_list]
        self.assertTrue(any("max-num-workers" in message for message in messages))


class TestExpandSweepConfigsWritesManifest(unittest.TestCase):
    """_expand_sweep_configs 落盘 combos_manifest.json。"""

    def test_manifest_written(self):
        temp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, temp_dir)
        model_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, model_dir)

        args = mock.MagicMock()
        config_manager = ConfigManager(args)
        config_manager.cfg = {
            "work_dir": temp_dir,
            "models": [{
                "type": "ais_bench.benchmark.models.VLLMCustomAPIChat",
                "abbr": "qwen",
                "attr": "service",
                "path": model_dir,
                "stream": True,
                "batch_size": 1,
            }],
            "datasets": [{
                "type": TestExpandSweepCombinations.SYNTHETIC_TYPE,
                "abbr": "synthetic",
                "reader_cfg": {},
                "config": {"Type": "tokenid", "RequestCount": 64},
            }],
            "cli_args": {
                "mode": "perf",
                "batch_size": [1, 8],
                "num_prompts": [1, 8],
                "max_num_workers": 1,
            },
        }

        config_manager._expand_sweep_configs()

        manifest_path = os.path.join(temp_dir, "combos_manifest.json")
        self.assertTrue(os.path.exists(manifest_path))
        with open(manifest_path, "r", encoding="utf-8") as file:
            manifest = json.load(file)
        self.assertEqual(len(manifest["combos"]), 2)
        self.assertEqual(len(config_manager.cfg["model_dataset_combinations"]), 2)
        self.assertEqual(config_manager.cfg["sweep_cooldown_s"], 5)


if __name__ == '__main__':
    unittest.main()

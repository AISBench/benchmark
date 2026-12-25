import sys
import os
import json
from pathlib import Path
import pytest
from unittest.mock import patch, MagicMock, call

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../../')))

from ais_bench.benchmark.cli.task_manager import TaskManager


class TestTaskManager:
    def test_perf_reuse_summarizes_after_cached_custom_dataset_is_removed(self, tmp_path, monkeypatch):
        from ais_bench.benchmark.summarizers.default_perf import DefaultPerfSummarizer

        cache_dir = tmp_path / 'cache'
        cache_dir.mkdir()
        source = cache_dir / 'qa.csv'
        source.write_text('question,answer\nsample,data\n', encoding='utf-8')
        config_file = tmp_path / 'benchmark_config.py'
        config_file.write_text(
            "models = [dict(type='VLLMCustomAPIChat', abbr='model', attr='service')]\n"
            "datasets = [dict(type='CustomDataset', abbr='qa', path='qa.csv')]\n",
            encoding='utf-8',
        )
        work_dir = tmp_path / 'outputs'
        run_id = '20261207_123456'
        result_dir = work_dir / run_id / 'performances' / 'model'
        result_dir.mkdir(parents=True)
        details = {
            'id': 0, 'success': True, 'start_time': 1.0, 'end_time': 2.0, 'latency': 1.0,
            'ttft': 0.2, 'tpot': 0.1, 'itl': [0.1], 'input_tokens': 4, 'output_tokens': 2,
            'generate_tokens_speed': 2.0,
        }
        (result_dir / 'qa_details.jsonl').write_text(json.dumps(details) + '\n', encoding='utf-8')
        source.rename(tmp_path / 'archived.csv')

        def load_saved_details(summarizer, model_cfg, datasets):
            path = Path(summarizer.work_dir) / 'performances' / model_cfg['abbr'] / f"{datasets[0]['abbr']}_details.jsonl"
            saved_request = json.loads(path.read_text(encoding='utf-8'))
            return {key: [value] for key, value in saved_request.items()}

        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv('AIS_BENCH_DATASETS_CACHE', str(cache_dir))
        monkeypatch.setattr(sys, 'argv', [
            'ais_bench', str(config_file), '--mode', 'perf', '--reuse', run_id, '--work-dir', str(work_dir),
        ])
        with patch.object(DefaultPerfSummarizer, '_load_details_perf_data', autospec=True,
                          side_effect=load_saved_details) as load_details:
            manager = TaskManager()
            manager.run()

        load_details.assert_called_once()
        assert manager.config_manager.cfg.datasets[0].path == str(tmp_path.resolve() / 'qa.csv')
        assert 'E2EL' in (result_dir / 'qa.csv').read_text(encoding='utf-8')
        summary = json.loads((result_dir / 'qa.json').read_text(encoding='utf-8'))
        assert summary['Success Requests']['total'] == 1


    @pytest.fixture
    def setup_mocks(self):
        """设置所有需要的mock对象"""
        # Mock ArgumentParser
        with patch('ais_bench.benchmark.cli.task_manager.ArgumentParser') as mock_arg_parser:
            # Mock ConfigManager (注意：这是在__init__方法内部导入的)
            with patch('ais_bench.benchmark.cli.config_manager.ConfigManager') as mock_config_manager:
                # Mock WORK_FLOW and WorkFlowExecutor (这些是在run方法内部导入的)
                with patch('ais_bench.benchmark.cli.workers.WORK_FLOW') as mock_work_flow:
                    with patch('ais_bench.benchmark.cli.workers.WorkFlowExecutor') as mock_workflow_executor:
                        # 设置基本的mock行为
                        mock_args = MagicMock()
                        mock_args.dry_run = False
                        mock_args_parser_instance = mock_arg_parser.return_value
                        mock_args_parser_instance.parse_args.return_value = mock_args

                        mock_config_manager_instance = mock_config_manager.return_value

                        mock_worker_class = MagicMock()
                        mock_worker_instance = MagicMock()
                        mock_worker_class.return_value = mock_worker_instance
                        mock_work_flow.get.return_value = [mock_worker_class]

                        mock_workflow_executor_instance = mock_workflow_executor.return_value

                        yield {
                            'mock_arg_parser': mock_arg_parser,
                            'mock_config_manager': mock_config_manager,
                            'mock_work_flow': mock_work_flow,
                            'mock_workflow_executor': mock_workflow_executor,
                            'mock_args': mock_args,
                            'mock_config_manager_instance': mock_config_manager_instance,
                            'mock_worker_class': mock_worker_class,
                            'mock_worker_instance': mock_worker_instance,
                            'mock_workflow_executor_instance': mock_workflow_executor_instance
                        }

    def test_init(self, setup_mocks):
        """测试TaskManager初始化方法"""
        mocks = setup_mocks

        # 创建TaskManager实例
        task_manager = TaskManager()

        # 验证ArgumentParser被正确初始化和调用
        mocks['mock_arg_parser'].assert_called_once()
        mocks['mock_arg_parser'].return_value.parse_args.assert_called_once()

        # 验证ConfigManager被正确初始化
        mocks['mock_config_manager'].assert_called_once_with(mocks['mock_args'])

        # 验证属性被正确设置
        assert task_manager.args_parser == mocks['mock_arg_parser'].return_value
        assert task_manager.args == mocks['mock_args']
        assert task_manager.config_manager == mocks['mock_config_manager_instance']

    def test_run_search_mode(self, setup_mocks):
        """测试run方法的搜索模式分支"""
        mocks = setup_mocks

        # 设置search参数为True
        mocks['mock_args'].search = True

        # 创建TaskManager实例
        task_manager = TaskManager()

        # 调用run方法
        task_manager.run()

        # 验证config_manager.search_configs_location被调用
        mocks['mock_config_manager_instance'].search_configs_location.assert_called_once()

        # 验证搜索模式下不执行后续操作
        mocks['mock_work_flow'].get.assert_not_called()
        mocks['mock_workflow_executor'].assert_not_called()

    def test_run_normal_mode(self, setup_mocks):
        """测试run方法的正常执行模式分支"""
        mocks = setup_mocks

        # 设置search参数为False，并设置mode参数
        mocks['mock_args'].search = False
        mocks['mock_args'].mode = 'test_mode'

        # 设置config_manager.load_config的返回值
        mock_cfg = MagicMock()
        mocks['mock_config_manager_instance'].load_config.return_value = mock_cfg

        # 创建TaskManager实例
        task_manager = TaskManager()

        # 调用run方法
        task_manager.run()

        # 验证搜索方法未被调用
        mocks['mock_config_manager_instance'].search_configs_location.assert_not_called()

        # 验证WORK_FLOW.get被正确调用
        mocks['mock_work_flow'].get.assert_called_once_with('test_mode')

        # 验证worker类被正确实例化
        mocks['mock_worker_class'].assert_called_once_with(mocks['mock_args'])

        # 验证config_manager.load_config被正确调用
        mocks['mock_config_manager_instance'].load_config.assert_called_once_with([mocks['mock_worker_instance']])

        # 验证WorkFlowExecutor被正确初始化和执行
        mocks['mock_workflow_executor'].assert_called_once_with(mock_cfg, [mocks['mock_worker_instance']])
        mocks['mock_workflow_executor_instance'].execute.assert_called_once()

    def test_run_dry_run_skips_workflow_execution(self, setup_mocks):
        """dry-run 只生成配置，不启动任何工作流任务"""
        mocks = setup_mocks
        mocks['mock_args'].search = False
        mocks['mock_args'].mode = 'perf'
        mocks['mock_args'].dry_run = True
        mock_cfg = MagicMock()
        mock_cfg.work_dir = '/tmp/dry-run'
        mocks['mock_config_manager_instance'].load_config.return_value = mock_cfg

        task_manager = TaskManager()
        task_manager.run()

        mocks['mock_config_manager_instance'].load_config.assert_called_once_with(
            [mocks['mock_worker_instance']]
        )
        mocks['mock_workflow_executor'].assert_not_called()
        mocks['mock_workflow_executor_instance'].execute.assert_not_called()

    def test_run_with_empty_workflow(self, setup_mocks):
        """测试run方法在WORK_FLOW返回空列表的情况"""
        mocks = setup_mocks

        # 设置search参数为False
        mocks['mock_args'].search = False
        mocks['mock_args'].mode = 'empty_mode'

        # 设置WORK_FLOW.get返回空列表
        mocks['mock_work_flow'].get.return_value = []

        # 设置config_manager.load_config的返回值
        mock_cfg = MagicMock()
        mocks['mock_config_manager_instance'].load_config.return_value = mock_cfg

        # 创建TaskManager实例
        task_manager = TaskManager()

        # 调用run方法
        task_manager.run()

        # 验证WORK_FLOW.get被正确调用
        mocks['mock_work_flow'].get.assert_called_once_with('empty_mode')

        # 验证config_manager.load_config被调用时传入空列表
        mocks['mock_config_manager_instance'].load_config.assert_called_once_with([])

        # 验证WorkFlowExecutor被正确初始化，传入空的workflow列表
        mocks['mock_workflow_executor'].assert_called_once_with(mock_cfg, [])
        mocks['mock_workflow_executor_instance'].execute.assert_called_once()

    def test_run_with_multiple_workers(self, setup_mocks):
        """测试run方法在有多个worker的情况"""
        mocks = setup_mocks

        # 设置search参数为False
        mocks['mock_args'].search = False
        mocks['mock_args'].mode = 'multi_mode'

        # 创建多个mock worker类
        mock_worker_class1 = MagicMock()
        mock_worker_instance1 = MagicMock()
        mock_worker_class1.return_value = mock_worker_instance1

        mock_worker_class2 = MagicMock()
        mock_worker_instance2 = MagicMock()
        mock_worker_class2.return_value = mock_worker_instance2

        # 设置WORK_FLOW.get返回多个worker类
        mocks['mock_work_flow'].get.return_value = [mock_worker_class1, mock_worker_class2]

        # 设置config_manager.load_config的返回值
        mock_cfg = MagicMock()
        mocks['mock_config_manager_instance'].load_config.return_value = mock_cfg

        # 创建TaskManager实例
        task_manager = TaskManager()

        # 调用run方法
        task_manager.run()

        # 验证所有worker类被正确实例化
        mock_worker_class1.assert_called_once_with(mocks['mock_args'])
        mock_worker_class2.assert_called_once_with(mocks['mock_args'])

        # 验证config_manager.load_config被调用时传入所有worker实例
        expected_workers = [mock_worker_instance1, mock_worker_instance2]
        mocks['mock_config_manager_instance'].load_config.assert_called_once_with(expected_workers)

        # 验证WorkFlowExecutor被正确初始化，传入所有worker实例
        mocks['mock_workflow_executor'].assert_called_once_with(mock_cfg, expected_workers)
        mocks['mock_workflow_executor_instance'].execute.assert_called_once()

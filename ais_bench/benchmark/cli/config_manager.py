import copy
import os
import os.path as osp
import re
import inspect
import json
import sys
import tabulate
from mmengine.config import Config

from ais_bench.benchmark.utils.logging.logger import AISLogger
from ais_bench.benchmark.utils.logging.error_codes import TMAN_CODES
from ais_bench.benchmark.utils.file import match_cfg_file
from ais_bench.benchmark.utils.config.run import try_fill_in_custom_cfgs
from ais_bench.benchmark.utils.logging.exceptions import CommandError, AISBenchConfigError
from ais_bench.benchmark.cli.utils import (
    drop_non_config_objects,
    fill_model_path_if_datasets_need,
    fill_test_range_use_num_prompts,
    recur_convert_config_type,
)
from ais_bench.benchmark.utils.response_anomaly import ResponseAnomalyCoordinator
from ais_bench.benchmark.utils.perf_manifest import MANIFEST_FILENAME
from ais_bench.benchmark.cli.sweep import (
    _normalize_sweep_arg,
    expand_sweep_combinations,
)
from ais_bench.benchmark.tasks.custom_tasks.agentx_result import redact_text
from ais_bench.benchmark.tasks.custom_tasks.agentx_spec import extra_arg_value, validate_agentx_args

RESPONSE_ANOMALY_TOP_LOGPROBS = 20

# Backends allowed to enable response anomaly detection. New backends that can
# return token ids + top-k logprobs should subclass VLLMCustomAPIChat (then
# this check passes automatically) or be added to the name tuple below when
# configured by class-name string.
RESPONSE_ANOMALY_SUPPORTED_MODEL_NAMES = (
    'VLLMCustomAPIChat',
    'VLLMCustomAPIChatStream',
    'VllmMultiturnAPIChatStream',
)


class CustomConfigChecker:
    MODEL_REQUIRED_FIELDS = ['abbr']
    DATASET_REQUIRED_FIELDS = ['abbr']
    SUMMARIZER_REQUIRED_FIELDS = ['attr']

    def __init__(self, config, file_path):
        self.config = config
        self.file_path = file_path

    def check(self):
        self._check_models_config()
        self._check_datasets_config()

    def _check_models_config(self):
        models = self.config.get('models', [])
        if not models:
            raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"Config file {self.file_path} does not contain 'models' param!")
        if not isinstance(models, list):
            raise AISBenchConfigError(TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM, f"In config file {self.file_path}, 'models' param must be a list!")
        for model in models:
            if not isinstance(model, dict):
                raise AISBenchConfigError(TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM, f"In config file {self.file_path}, " +
                                 "member of 'models' param must be a dict!")
            for param in self.MODEL_REQUIRED_FIELDS:
                if param not in model:
                    raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"In config file {self.file_path}, " +
                                     f"member of 'models' param must contain '{param}' param!")

    def _check_datasets_config(self):
        datasets = self.config.get('datasets', [])
        if not datasets:
            raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"Config file {self.file_path} does not contain 'datasets' param!")
        if not isinstance(datasets, list):
            raise AISBenchConfigError(TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM, f"In config file {self.file_path}, 'datasets' param must be a list!")
        for dataset in datasets:
            if not isinstance(dataset, dict):
                raise AISBenchConfigError(TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM, f"In config file {self.file_path}, " +
                                 "member of 'datasets' param must be a dict!")
            for param in self.DATASET_REQUIRED_FIELDS:
                if param not in dataset:
                    raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"In config file {self.file_path}, " +
                                     f"member of 'datasets' param must contain '{param}' param!")

    def _check_summarizer_config(self):
        summarizer = self.config.get('summarizer', None)
        if not summarizer:
            raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"Config file {self.file_path} does not contain 'summarizer' param!")
        if not isinstance(summarizer, dict):
            raise AISBenchConfigError(TMAN_CODES.TYPE_ERROR_IN_CFG_PARAM, f"In config file {self.file_path}, " +
                             "'summarizer' param must be a dict!")
        for param in self.SUMMARIZER_REQUIRED_FIELDS:
            if param not in summarizer:
                raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"In config file {self.file_path}, " +
                                 f"member of 'summarizer' param must contain '{param}' param!")

class ConfigManager:
    def __init__(self, args):
        self.args = args
        self.logger = AISLogger()

    def search_configs_location(self):
        """Get the config object given args.
        """
        self.logger.info('Searching configs...')
        self.table = [["Task Type", "Task Name", "Config File Path"]]
        if self.args.models:
           self._search_models_config()

        if self.args.datasets:
            self._search_datasets_config()

        if self.args.summarizer:
            self._search_summarizers_config()

        print( # origin print
            tabulate.tabulate(
                self.table,
                headers='firstrow',
                tablefmt="fancy_grid",
                stralign="left",
                missingval="N/A",
            )
        )

    def load_config(self, workflow):
        self.cfg = self._get_config_from_arg()
        self._init_response_anomaly_config()
        self._update_and_init_work_dir()
        self._expand_sweep_configs()
        self._inject_response_anomaly_payload_storage()
        self._fill_dataset_configs()
        self._update_cfg_of_workflow(workflow)
        self._dump_and_reload_config()
        return self.cfg

    def _expand_sweep_configs(self):
        """按 `--batch-size`/`--num-prompts` 展开多组合配置并落盘 manifest。"""
        if self.args.mode in ('agentx', 'agentx_raw'):
            # AgentX 不参与普通 perf 组合展开；多档并发由 AgentXTask 逐档串行执行。
            return
        cli_args = self.cfg.get('cli_args') or {}
        result = expand_sweep_combinations(
            self.cfg.get('models') or [],
            self.cfg.get('datasets') or [],
            cli_args,
            combinations=self.cfg.get('model_dataset_combinations') or None,
        )
        self.cfg['models'] = result.models
        self.cfg['datasets'] = result.datasets
        if result.combinations:
            self.cfg['model_dataset_combinations'] = result.combinations
        if result.sweep_cooldown_s is not None:
            self.cfg['sweep_cooldown_s'] = result.sweep_cooldown_s
        if result.manifest is not None:
            self._write_manifest(result.manifest)

    def _write_manifest(self, manifest):
        """原子写入 `<work_dir>/combos_manifest.json`；失败仅告警不阻断。"""
        work_dir = self.cfg.get('work_dir')
        if not work_dir:
            return
        path = osp.join(work_dir, MANIFEST_FILENAME)
        tmp_path = f'{path}.tmp{os.getpid()}'
        try:
            os.makedirs(work_dir, exist_ok=True)
            with open(tmp_path, 'w', encoding='utf-8') as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)
        except (OSError, TypeError) as exc:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            self.logger.warning(f'Failed to write sweep manifest {path}: {exc}')
            return
        self.logger.info(f'Sweep manifest written to {path}')

    def _init_response_anomaly_config(self):
        """Normalize the optional response anomaly detection configuration."""
        global_cfg, configured_top_logprobs = (
            self._normalize_response_anomaly_global_config()
        )
        self.cfg['response_anomaly'] = global_cfg
        if not global_cfg['enabled']:
            return

        self._validate_response_anomaly_top_logprobs(configured_top_logprobs)
        self._validate_response_anomaly_support()
        self._validate_response_anomaly_payload_config(global_cfg)

        service_models = self._get_response_anomaly_service_models()
        if service_models is None:
            return
        self._warn_shared_response_anomaly_model_name(global_cfg, service_models)
        for model_cfg in service_models:
            self._init_response_anomaly_model(model_cfg, global_cfg)

    def _inject_response_anomaly_payload_storage(self):
        """Add runtime payload storage settings to supported model configs."""
        anomaly_cfg = self.cfg.get('response_anomaly') or {}
        if not anomaly_cfg.get('enabled', False):
            return
        models = self.cfg.get('models')
        if not isinstance(models, list):
            return
        storage_cfg = dict(anomaly_cfg.get('payload_storage') or {})
        for model_cfg in models:
            if model_cfg.get('attr', 'service') != 'service':
                continue
            model_cfg['response_anomaly_payload_storage'] = {
                'work_dir': self.cfg['work_dir'],
                'model_abbr': model_cfg['abbr'],
                **storage_cfg,
            }

    def _normalize_response_anomaly_global_config(self):
        """Apply CLI overrides and defaults to the global anomaly config."""
        raw_anomaly_cfg = self.cfg.get('response_anomaly') or {}
        global_cfg = dict(raw_anomaly_cfg) if isinstance(raw_anomaly_cfg, dict) else {}
        # The enabled switch is command-line only (--response-anomaly); an
        # 'enabled' key in the config file is not a supported enable path.
        # Warn and drop it so it can never silently enable detection.
        if 'enabled' in global_cfg:
            self.logger.warning(
                "response_anomaly.enabled in the config file is not "
                "supported; use the --response-anomaly command-line switch "
                "to enable response anomaly detection. The configured "
                "value is ignored."
            )
            global_cfg.pop('enabled')
        # Strictly a real boolean from the CLI; anything else (missing
        # attribute, mocks) means the switch was not passed -> disabled.
        cli_enabled = getattr(self.args, 'response_anomaly', False)
        global_cfg['enabled'] = cli_enabled if isinstance(cli_enabled, bool) else False
        configured_top_logprobs = global_cfg.pop('top_logprobs', None)
        global_cfg.setdefault('msprobe_config_path', None)
        cli_payload_retention = getattr(
            self.args, 'response_anomaly_payload_retention', None
        )
        if isinstance(cli_payload_retention, str):
            global_cfg['payload_retention'] = cli_payload_retention
        global_cfg.setdefault('payload_retention', 'anomalies')
        payload_storage = dict(global_cfg.get('payload_storage') or {})
        payload_storage.setdefault('format', 'jsonl')
        payload_storage.setdefault('compression', 'zstd')
        payload_storage.setdefault('compression_level', 3)
        payload_storage.setdefault('rows_per_shard', 2000)
        global_cfg['payload_storage'] = payload_storage
        return global_cfg, configured_top_logprobs

    @staticmethod
    def _validate_response_anomaly_top_logprobs(configured_top_logprobs):
        """Reject attempts to override the detector's fixed top-k value."""
        if (
            configured_top_logprobs is not None
            and (
                not isinstance(configured_top_logprobs, int)
                or isinstance(configured_top_logprobs, bool)
                or configured_top_logprobs != RESPONSE_ANOMALY_TOP_LOGPROBS
            )
        ):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly.top_logprobs is fixed at "
                f"{RESPONSE_ANOMALY_TOP_LOGPROBS} and cannot be configured.",
            )

    @staticmethod
    def _validate_response_anomaly_payload_config(global_cfg):
        """Validate payload retention and compressed storage settings."""
        if global_cfg['payload_retention'] not in ('all', 'anomalies', 'none'):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly.payload_retention must be one of "
                "'all', 'anomalies' or 'none'.",
            )
        payload_storage = global_cfg['payload_storage']
        if payload_storage['format'] != 'jsonl':
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly.payload_storage.format must be 'jsonl'.",
            )
        if payload_storage['compression'] != 'zstd':
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly.payload_storage.compression must be 'zstd'.",
            )
        compression_level = payload_storage['compression_level']
        rows_per_shard = payload_storage['rows_per_shard']
        if (
            not isinstance(compression_level, int)
            or isinstance(compression_level, bool)
            or not 1 <= compression_level <= 22
        ):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly.payload_storage.compression_level must be "
                "an integer between 1 and 22.",
            )
        if (
            not isinstance(rows_per_shard, int)
            or isinstance(rows_per_shard, bool)
            or rows_per_shard <= 0
        ):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly.payload_storage.rows_per_shard must be a "
                "positive integer.",
            )

    def _get_response_anomaly_service_models(self):
        """Return configured service models, preserving absent-model behavior."""
        models = self.cfg.get('models')
        if not isinstance(models, list):
            return None
        service_models = [
            model_cfg
            for model_cfg in models
            if model_cfg.get('attr', 'service') == 'service'
        ]
        if not service_models:
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly is enabled but no service model is configured. "
                "Response anomaly detection requires service models (attr='service').",
            )
        return service_models

    def _warn_shared_response_anomaly_model_name(
        self, global_cfg, service_models
    ):
        """Warn when one global model name may be applied to multiple models."""
        if (
            len(service_models) > 1
            and global_cfg.get('model_name')
            and any(
                'model_name' not in (model_cfg.get('response_anomaly') or {})
                for model_cfg in service_models
            )
        ):
            self.logger.warning(
                "response_anomaly.model_name is configured globally while multiple "
                "service models are present; prefer setting model_name inside each "
                "model's response_anomaly config."
            )

    def _init_response_anomaly_model(self, model_cfg, global_cfg):
        """Build and validate one model's anomaly detection configuration."""
        model_anomaly_cfg = self._merge_response_anomaly_model_config(
            model_cfg, global_cfg
        )
        self._resolve_response_anomaly_model_path(model_cfg, model_anomaly_cfg)
        self._validate_response_anomaly_model_resources(
            model_cfg, model_anomaly_cfg
        )
        self._validate_response_anomaly_model_name(model_cfg, model_anomaly_cfg)
        self._validate_response_anomaly_resource_paths(
            model_cfg, model_anomaly_cfg
        )
        model_cfg['response_anomaly'] = model_anomaly_cfg
        self._inject_response_anomaly_request_config(model_cfg)

    def _merge_response_anomaly_model_config(self, model_cfg, global_cfg):
        """Merge global model resources with model-level overrides."""
        model_anomaly_cfg = dict(model_cfg.get('response_anomaly') or {})
        configured_top_logprobs = model_anomaly_cfg.pop('top_logprobs', None)
        self._validate_response_anomaly_top_logprobs(configured_top_logprobs)
        # NOTE: model_name intentionally has no model-abbr fallback. The abbr
        # is a task label (e.g. 'vllm-api-general-chat') unrelated to the
        # served model, so it would silently miss the keys in msProbe's
        # mtype_config.json and token2category. When model_name is not set,
        # derive it from the most specific source available, in order (each
        # path resolved to its directory basename, the same default the
        # config generator uses): explicit model_name is handled above by the
        # ``not model_anomaly_cfg.get('model_name')`` guard; then model-level
        # model_path, global model_name, global model_path, and finally the
        # model 'path' field.
        if not model_anomaly_cfg.get('model_name'):
            fallback = (
                self._model_name_from_path(model_anomaly_cfg.get('model_path'))
                or global_cfg.get('model_name')
                or self._model_name_from_path(global_cfg.get('model_path'))
                or self._model_name_from_path(model_cfg.get('path'))
            )
            if fallback:
                model_anomaly_cfg['model_name'] = fallback
        for key in (
            'model_path',
            'msprobe_config_path',
            'msprobe_mtype_path',
            'msprobe_token2category_dir',
        ):
            if key not in model_anomaly_cfg:
                model_anomaly_cfg[key] = global_cfg.get(key)
        return model_anomaly_cfg

    @staticmethod
    def _model_name_from_path(model_path):
        """Derive the de-facto model name from the model directory basename."""
        if not model_path:
            return None
        basename = osp.basename(osp.normpath(str(model_path).strip()))
        return basename or None

    @staticmethod
    def _validate_response_anomaly_model_name(model_cfg, model_anomaly_cfg):
        """Fail fast when no reliable msProbe model name can be determined."""
        if model_anomaly_cfg.get('model_name'):
            return
        has_explicit_resources = bool(
            model_anomaly_cfg.get('msprobe_mtype_path')
            and model_anomaly_cfg.get('msprobe_token2category_dir')
        )
        raise AISBenchConfigError(
            TMAN_CODES.UNKNOWN_ERROR,
            f"response_anomaly is enabled for model "
            f"'{model_cfg.get('abbr', '')}' but response_anomaly.model_name "
            "is not set and cannot be inferred from a model directory. "
            + (
                "Since explicit msProbe resource paths are configured, set "
                "response_anomaly.model_name to the key used in "
                "msprobe_mtype_path and in the token2category file names."
                if has_explicit_resources
                else "Set response_anomaly.model_name explicitly (it must "
                "match the keys in msProbe's mtype_config.json and the "
                "token2category file names), or set model "
                "'path'/model_path to the local model directory so the "
                "name can be derived from its basename."
            ),
        )

    @staticmethod
    def _resolve_response_anomaly_model_path(model_cfg, model_anomaly_cfg):
        """Use the model tokenizer path when no explicit model path is set."""
        if model_anomaly_cfg.get('model_path'):
            return
        model_path = str(model_cfg.get('path') or '').strip()
        if not model_path:
            return
        if not osp.isdir(model_path):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                f"response_anomaly is enabled for model "
                f"'{model_cfg.get('abbr', '')}' but its 'path' field "
                f"points to a non-existent directory: {model_path}. "
                "Fix the model 'path' or configure "
                "response_anomaly.model_path / msprobe paths.",
            )
        model_anomaly_cfg['model_path'] = model_path

    @staticmethod
    def _validate_response_anomaly_model_resources(model_cfg, model_anomaly_cfg):
        """Require either a tokenizer path or explicit model resources."""
        if model_anomaly_cfg.get('model_path') or (
            model_anomaly_cfg.get('msprobe_mtype_path')
            and model_anomaly_cfg.get('msprobe_token2category_dir')
        ):
            return
        missing = [
            "response_anomaly.model_path is not set and the model "
            "'path' field (tokenizer directory) is empty"
        ]
        if not model_anomaly_cfg.get('msprobe_mtype_path'):
            missing.append("response_anomaly.msprobe_mtype_path is not set")
        if not model_anomaly_cfg.get('msprobe_token2category_dir'):
            missing.append(
                "response_anomaly.msprobe_token2category_dir is not set"
            )
        raise AISBenchConfigError(
            TMAN_CODES.UNKNOWN_ERROR,
            f"response_anomaly is enabled for model "
            f"'{model_cfg.get('abbr', '')}' but no msProbe model "
            "resources are available: the token2category vocabulary is "
            "model-specific and cannot fall back to msProbe built-in "
            "defaults. Missing:\n"
            + "\n".join(f"  - {item}" for item in missing)
            + "\nProvide one of the following:\n"
            "  1) set the model 'path' to the local tokenizer directory "
            "so the msProbe config files and token2category vocabulary "
            "are auto-generated;\n"
            "  2) set response_anomaly.model_path to the local "
            "model/tokenizer directory;\n"
            "  3) generate them manually with "
            "`ais_bench-gen-response-anomaly-config --model-path <dir>` "
            "and set msprobe_mtype_path together with "
            "msprobe_token2category_dir.",
        )

    @staticmethod
    def _validate_response_anomaly_resource_paths(model_cfg, model_anomaly_cfg):
        """Validate paths that will not be generated from a local model."""
        invalid_paths = []
        model_path = model_anomaly_cfg.get('model_path')
        if model_path and not osp.isdir(model_path):
            invalid_paths.append(f"model_path={model_path} (directory not found)")
        if not model_path:
            path_checks = (
                ('msprobe_config_path', osp.isfile, 'file'),
                ('msprobe_mtype_path', osp.isfile, 'file'),
                ('msprobe_token2category_dir', osp.isdir, 'directory'),
            )
            for key, exists, path_type in path_checks:
                path = model_anomaly_cfg.get(key)
                if path and not exists(path):
                    invalid_paths.append(f"{key}={path} ({path_type} not found)")
        if not invalid_paths:
            return
        raise AISBenchConfigError(
            TMAN_CODES.UNKNOWN_ERROR,
            f"response_anomaly is enabled for model "
            f"'{model_cfg.get('abbr', '')}' but some configured msProbe "
            "resources do not exist:\n"
            + "\n".join(f"  - {item}" for item in invalid_paths)
            + "\nCheck that the paths are mounted/copied to this machine, "
            "or re-generate them with "
            "`ais_bench-gen-response-anomaly-config --model-path <dir>`.",
        )

    @staticmethod
    def _inject_response_anomaly_request_config(model_cfg):
        """Force the service response fields required by anomaly detection."""
        generation_kwargs = model_cfg.setdefault('generation_kwargs', {})
        if not isinstance(generation_kwargs, dict):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                "response_anomaly is enabled but "
                f"model '{model_cfg.get('abbr', '')}' has invalid "
                "generation_kwargs; expected a dict.",
            )
        generation_kwargs['logprobs'] = True
        generation_kwargs['top_logprobs'] = RESPONSE_ANOMALY_TOP_LOGPROBS
        generation_kwargs['response_anomaly_enabled'] = True

    @staticmethod
    def _is_supported_response_anomaly_model(model_cfg: dict) -> bool:
        """Only chat backends returning token ids + top-k logprobs are allowed."""
        model_type = model_cfg.get('type')
        if isinstance(model_type, str):
            return model_type in RESPONSE_ANOMALY_SUPPORTED_MODEL_NAMES
        if not isinstance(model_type, type):
            return False
        from ais_bench.benchmark.models.api_models.vllm_custom_api_chat import (
            VLLMCustomAPIChat,
        )
        return issubclass(model_type, VLLMCustomAPIChat)

    def _validate_response_anomaly_support(self):
        """Reject modes/links that are intentionally unsupported."""
        self._validate_response_anomaly_mode()
        self._validate_response_anomaly_infer_task()
        self._validate_response_anomaly_models()
        self._validate_response_anomaly_datasets()

    def _validate_response_anomaly_mode(self):
        """Allow response anomaly detection only in inference workflows."""
        mode = getattr(self.args, 'mode', 'all')
        if isinstance(mode, str) and mode not in ('all', 'infer', 'infer_judge'):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                f"response anomaly detection is not supported in mode "
                f"'{mode}'; supported modes are 'all', 'infer' and "
                "'infer_judge'.",
            )

    def _validate_response_anomaly_infer_task(self):
        """Reject custom inference tasks that bypass the supported pipeline."""
        infer_cfg = self.cfg.get('infer')
        if not isinstance(infer_cfg, dict):
            return
        task_type = (infer_cfg.get('runner') or {}).get('task', {}).get('type')
        task_name = self._cfg_type_name(task_type)
        if task_name and task_name not in ('OpenICLInferTask', 'OpenICLApiInferTask'):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                f"response anomaly detection is not supported for infer task "
                f"'{task_name}' (Agent/custom tasks are not supported).",
            )

    def _validate_response_anomaly_models(self):
        """Validate every configured model against the supported backends."""
        models = self.cfg.get('models')
        if not isinstance(models, list):
            return
        for model_cfg in models:
            if isinstance(model_cfg, dict):
                self._validate_response_anomaly_model_support(model_cfg)

    def _validate_response_anomaly_model_support(self, model_cfg):
        """Reject Agent and service backends without anomaly payload support."""
        agent_keys = ('agent', 'agent_name', 'llm_agent', 'llm_user')
        if any(key in model_cfg for key in agent_keys):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                f"response anomaly detection is not supported for Agent "
                f"models (model abbr='{model_cfg.get('abbr', '')}').",
            )
        if model_cfg.get('attr', 'service') != 'service':
            return
        if self._is_supported_response_anomaly_model(model_cfg):
            return
        model_type = model_cfg.get('type')
        raise AISBenchConfigError(
            TMAN_CODES.UNKNOWN_ERROR,
            f"response anomaly detection is not supported for model "
            f"type '{getattr(model_type, '__name__', model_type)}' "
            f"(model abbr='{model_cfg.get('abbr', '')}'): only "
            "VLLMCustomAPIChat backends return the required token "
            "ids and top-k logprobs. Use the vllm_api_general_chat / "
            "vllm_api_stream_chat / vllm_api_stream_chat_multiturn "
            "model configs instead.",
        )

    def _validate_response_anomaly_datasets(self):
        """Validate every dataset against unsupported Agent-style links."""
        datasets = self.cfg.get('datasets')
        if not isinstance(datasets, list):
            return
        for dataset_cfg in datasets:
            if isinstance(dataset_cfg, dict):
                self._validate_response_anomaly_dataset_support(dataset_cfg)

    def _validate_response_anomaly_dataset_support(self, dataset_cfg):
        """Reject datasets whose inferencer uses an Agent-style protocol."""
        infer_cfg = dataset_cfg.get('infer_cfg') or {}
        inferencer = infer_cfg.get('inferencer') or {}
        inferencer_name = self._cfg_type_name(inferencer.get('type'))
        dataset_name = self._cfg_type_name(dataset_cfg.get('type'))
        haystack = f"{inferencer_name} {dataset_name}".lower()
        unsupported_markers = (
            'swebench',
            'bfcl',
            'agent',
            'function_call',
            'tool_call',
            'harbor',
            'tau2',
        )
        if any(marker in haystack for marker in unsupported_markers):
            raise AISBenchConfigError(
                TMAN_CODES.UNKNOWN_ERROR,
                f"response anomaly detection is not supported for Agent/custom "
                f"evaluation (inferencer='{inferencer_name}', "
                f"dataset='{dataset_name}').",
            )

    @staticmethod
    def _cfg_type_name(value) -> str:
        """Return the short class name of a config type value."""
        if value is None:
            return ''
        if isinstance(value, type):
            return value.__name__
        return str(value).rsplit('.', 1)[-1]

    @staticmethod
    def _normalize_custom_dataset_config(dataset_cfg):
        if not (dataset_cfg.get("path") or dataset_cfg.get("meta_path")):
            return
        dataset_type = dataset_cfg.get("type")
        if isinstance(dataset_type, str):
            from ais_bench.benchmark.registry import LOAD_DATASET

            try:
                with LOAD_DATASET.switch_scope_and_registry(dataset_cfg.get("_scope_")) as registry:
                    dataset_type = registry.get(dataset_type)
            except (ImportError, RuntimeError):
                # Defer unavailable or invalid dataset types to the actual build.
                return

        # Resolving a CustomDataset or its subclass already imports this module.
        # Keep the optional custom-dataset dependencies lazy for other types.
        custom_module = sys.modules.get("ais_bench.benchmark.datasets.custom")
        custom_dataset = getattr(custom_module, "CustomDataset", None)
        if (
            custom_dataset is not None
            and isinstance(dataset_type, type)
            and issubclass(dataset_type, custom_dataset)
            and dataset_type.load is custom_dataset.load
        ):
            custom_module.normalize_custom_dataset_paths(dataset_cfg, allow_cache=True)

    def _fill_dataset_configs(self):
        for dataset_cfg in self.cfg["datasets"]:
            self._normalize_custom_dataset_config(dataset_cfg)
            if dataset_cfg.get("infer_cfg", None) is None:
                continue
            fill_test_range_use_num_prompts(
                _normalize_sweep_arg(self.cfg["cli_args"].get("num_prompts")), dataset_cfg
            )
            # 多档展开已按各组合所属模型写入 model_path；此处仅补齐缺失值，
            # 避免被 models[0] 覆盖（多模型 + 需模型路径的数据集场景）
            if not dataset_cfg.get("model_path"):
                fill_model_path_if_datasets_need(self.cfg["models"][0], dataset_cfg)
            retriever_cfg = dataset_cfg["infer_cfg"]["retriever"]
            infer_cfg = dataset_cfg["infer_cfg"]
            if "prompt_template" in infer_cfg:
                retriever_cfg["prompt_template"] = infer_cfg["prompt_template"]
            if "ice_template" in infer_cfg:
                retriever_cfg["ice_template"] = infer_cfg["ice_template"]

    def _search_models_config(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        default_configs_dir = os.path.join(parent_dir, 'configs')
        models_dir = [
            os.path.join(self.args.config_dir, 'models'),
            os.path.join(default_configs_dir, './models'),
        ]
        for model_arg in self.args.models:
            for model in match_cfg_file(models_dir, [model_arg]):
                self.table.append(["--models", model[0], os.path.abspath(model[1])])

    def _search_datasets_config(self):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        default_configs_dir = os.path.join(parent_dir, 'configs')
        datasets_dir = [
            os.path.join(self.args.config_dir, 'datasets'),
            os.path.join(self.args.config_dir, 'dataset_collections'),
            os.path.join(default_configs_dir, './datasets'),
            os.path.join(default_configs_dir, './dataset_collections')
        ]
        for dataset_arg in self.args.datasets:
            if '/' in dataset_arg:
                dataset_name, _dataset_suffix = dataset_arg.split('/', 1)
            else:
                dataset_name = dataset_arg

            for dataset in match_cfg_file(datasets_dir, [dataset_name]):
                self.table.append(["--datasets", dataset[0], os.path.abspath(dataset[1])])

    def _search_summarizers_config(self):
        summarizer_arg = self.args.summarizer if self.args.summarizer is not None else 'example'
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        default_configs_dir = os.path.join(parent_dir, 'configs')
        summarizers_dir = [
            os.path.join(self.args.config_dir, 'summarizers'),
            os.path.join(default_configs_dir, './summarizers'),
        ]

        # Check if summarizer_arg contains '/'
        if '/' in summarizer_arg:
            # If it contains '/', split the string by '/'
            # and use the second part as the configuration key
            summarizer_file, summarizer_key = summarizer_arg.split('/', 1)
        else:
            # If it does not contain '/', keep the original logic unchanged
            summarizer_file = summarizer_arg

        s = match_cfg_file(summarizers_dir, [summarizer_file])[0]
        self.table.append(["--summarizer", s[0], os.path.abspath(s[1])])

    def _get_config_from_arg(self):
        if self.args.mode in ('agentx', 'agentx_raw') and self.args.reuse and self.args.dry_run:
            # reuse 要重跑并覆盖产物，dry-run 要求零写入；组合只会得到空 workflow 并静默退出。
            raise AISBenchConfigError(
                TMAN_CODES.INVALID_ARG_VALUE_IN_CMD,
                '--reuse cannot be combined with --dry-run in agentx/agentx_raw mode.'
            )
        if not self.args.config and self.args.mode in ('agentx', 'agentx_raw'):
            return self._build_agentx_config_from_cli()
        if self.args.config:
            try:
                config = Config.fromfile(self.args.config, format_python_code=False)
            except BaseException as e:
                raise AISBenchConfigError(TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT, f'Config file {self.args.config} contain invaild syntax: {e}')
            # mmengine 惰性导入会把 `import copy` 这类无别名标准库导入泄漏进
            # 配置项，dump 出的配置文件无法再次解析，这里先剔除。
            config = drop_non_config_objects(config)
            config = try_fill_in_custom_cfgs(config)
            CustomConfigChecker(config, self.args.config).check()
            config.merge_from_dict(dict(cli_args = vars(self.args)))
            if config.get('models') and self.args.mode not in ('agentx', 'agentx_raw'):
                self._apply_cli_api_model_overrides(config['models'])
            # AgentX 的模型/分词器目录统一放在 model 配置的 path 字段；
            # 配置文件里没有该字段时，也允许用 --path / --trust-remote-code 注入。
            if self.args.mode in ('agentx', 'agentx_raw'):
                self._apply_agentx_cli_overrides(config)
            return config

        models = self._load_models_config()
        datasets = self._load_datasets_config()
        summarizer = self._load_summarizers_config()

        return Config(
            dict(
                models=models,
                datasets=datasets,
                summarizer=summarizer,
                cli_args=vars(self.args),
            ),
            format_python_code=False,
        )

    def _build_agentx_config_from_cli(self):
        """无配置文件时，按 ``--mode agentx/agentx_raw`` 的命令行参数构造内存配置。

        只服务 AgentX：模型来自 ``--url/--endpoint/--model-name/--path``，
        数据集参数来自 ``--batch-size/--agentx-*``。时长、warmup、seed 不下发，
        保持 ``agentx`` 预设的榜单口径。``agentx_raw`` 只要求 ``--agentx-extra-arg``，
        完整 Harness 命令由该参数描述。
        """
        args = self.args
        models = []
        datasets = []

        if args.mode in ('agentx', 'agentx_raw'):
            raw_mode = args.mode == 'agentx_raw'
            if raw_mode:
                if not args.agentx_extra_arg:
                    raise AISBenchConfigError(
                        TMAN_CODES.INVALID_ARG_VALUE_IN_CMD,
                        '--mode agentx_raw requires --agentx-extra-arg describing '
                        'the whole agentx command.'
                    )
            else:
                # --reuse 只影响产物目录（沿用已有时间戳目录并覆盖原结果），
                # 仍按正常启动参数构造配置并重新执行 Harness。
                missing = [
                    flag for flag, value in (
                        ('--url', args.url),
                        ('--model-name', args.model_name),
                        ('--path', args.path),
                        ('--agentx-dataset-variant', args.agentx_dataset_variant),
                    ) if not value
                ]
                if missing:
                    raise AISBenchConfigError(
                        TMAN_CODES.INVALID_ARG_VALUE_IN_CMD,
                        f"--mode agentx without a config file requires {', '.join(missing)}."
                    )
            # agentx 的并发档位用 --batch-size 表达（缺省 1），多档由 AgentXTask 逐档
            # 串行执行，每档独立 Harness 进程和输出目录。
            # agentx_raw 不接受 --batch-size（见 AGENTX_RAW_ALLOWED_DESTS），并发档位只能
            # 按 extra args 里的 --concurrency 反推，缺省 1。
            if raw_mode:
                concurrency = 1
                extra_concurrency = extra_arg_value(args.agentx_extra_arg, '--concurrency')
                try:
                    concurrency = int(extra_concurrency) if extra_concurrency else 1
                except (TypeError, ValueError):
                    concurrency = 1
            else:
                concurrency = args.batch_size if args.batch_size is not None else 1

            model_cfg = dict(abbr=args.model_abbr or args.model_name or 'agentx-raw')
            if args.model_name:
                model_cfg['model'] = args.model_name
            if args.url:
                model_cfg['url'] = args.url
            if args.api_key:
                model_cfg['api_key'] = args.api_key
            if args.path:
                model_cfg['path'] = args.path
            if args.trust_remote_code is not None:
                model_cfg['trust_remote_code'] = args.trust_remote_code

            if args.endpoint is not None:
                model_cfg['endpoint'] = args.endpoint

            dataset_args = dict(
                concurrency=concurrency,
                cooldown=args.cooldown,
                run_mode=args.agentx_run_mode,
                duration=args.agentx_duration,
                trace_limit=args.agentx_trace_limit,
                variant=args.agentx_dataset_variant,
                dataset_path=args.agentx_dataset_path,
                agentx_python=args.agentx_python,
                agentx_bin=args.agentx_bin,
                api_key=args.api_key,
                extra_args=args.agentx_extra_arg,
                env=self._parse_agentx_env(args.agentx_env),
            )
            # 去掉未显式指定的项，让任务侧走各自的默认值
            dataset_args = {
                key: value for key, value in dataset_args.items()
                if value not in (None, [], {})
            }
            if raw_mode:
                dataset_args['raw_mode'] = True

            # 与配置文件路径共用同一套校验，避免两处规则漂移
            try:
                validate_agentx_args(model_cfg, dataset_args)
            except (ValueError, FileNotFoundError) as exc:
                raise AISBenchConfigError(
                    TMAN_CODES.INVALID_ARG_VALUE_IN_CMD, str(exc)
                ) from exc

            models.append(model_cfg)
            datasets.append(
                dict(
                    abbr=args.dataset_abbr or 'agentx-weka-trace',
                    args=dataset_args,
                )
            )

        return Config(
            dict(
                models=models,
                datasets=datasets,
                summarizer={},
                cli_args=vars(args),
            ),
            format_python_code=False,
        )

    def _apply_agentx_cli_overrides(self, config):
        """配置文件与纯 CLI 共用显式覆盖规则和启动前校验。

        CLI 显式值覆盖配置值，未给的参数保持配置值；``cooldown`` 例外，只认
        ``--cooldown``（缺省 None，由 ``resolve_cooldown`` 回落 5 秒）。
        """
        models = config.get('models') or []
        datasets = config.get('datasets') or []
        if len(models) != 1 or len(datasets) != 1:
            raise AISBenchConfigError(
                TMAN_CODES.INVALID_ARG_VALUE_IN_CMD,
                'AgentX requires exactly one model and one dataset per run.',
            )
        model = models[0]
        for cli_name, field in (
            ('model_name', 'model'), ('url', 'url'), ('path', 'path'),
            ('endpoint', 'endpoint'),
            ('api_key', 'api_key'), ('trust_remote_code', 'trust_remote_code'),
            ('model_abbr', 'abbr'),
        ):
            value = getattr(self.args, cli_name, None)
            if value is not None:
                model[field] = value
        if self.args.dataset_abbr is not None:
            datasets[0]['abbr'] = self.args.dataset_abbr
        dataset_args = dict(datasets[0].get('args') or {})
        if self.args.mode == 'agentx_raw':
            if not getattr(self.args, 'agentx_extra_arg', None):
                raise AISBenchConfigError(
                    TMAN_CODES.INVALID_ARG_VALUE_IN_CMD,
                    '--mode agentx_raw requires --agentx-extra-arg describing '
                    'the whole agentx command.'
                )
            dataset_args['raw_mode'] = True
        mapping = {
            'batch_size': 'concurrency',
            'agentx_run_mode': 'run_mode',
            'agentx_duration': 'duration',
            'agentx_trace_limit': 'trace_limit',
            'agentx_dataset_variant': 'variant',
            'agentx_dataset_path': 'dataset_path',
            'agentx_python': 'agentx_python',
            'agentx_bin': 'agentx_bin',
            'api_key': 'api_key',
        }
        for cli_name, field in mapping.items():
            value = getattr(self.args, cli_name, None)
            if value is not None:
                dataset_args[field] = value
        # 配置文件里没有 cooldown 字段，任务间等待只由 --cooldown 决定；
        # 未显式传入时写 None，最终由 resolve_cooldown 回落 5 秒。
        dataset_args['cooldown'] = self.args.cooldown
        if getattr(self.args, 'agentx_extra_arg', None):
            dataset_args['extra_args'] = self.args.agentx_extra_arg
        if getattr(self.args, 'agentx_env', None):
            # 按键合并配置文件里的 env：CLI 同名键覆盖，未指定的键保留配置值
            dataset_args['env'] = {
                **(dataset_args.get('env') or {}),
                **self._parse_agentx_env(self.args.agentx_env),
            }
        datasets[0]['args'] = dataset_args
        try:
            validate_agentx_args(model, dataset_args)
        except (ValueError, FileNotFoundError) as exc:
            raise AISBenchConfigError(TMAN_CODES.INVALID_ARG_VALUE_IN_CMD, str(exc)) from exc

    @staticmethod
    def _parse_agentx_env(items):
        env = {}
        for item in items or []:
            key, sep, value = str(item).partition('=')
            if not sep or not key:
                raise AISBenchConfigError(
                    TMAN_CODES.INVALID_ARG_VALUE_IN_CMD,
                    f"`--agentx-env` expects KEY=VALUE, got {item!r}."
                )
            env[key] = value
        return env

    def _load_datasets_config(self):
        datasets = []
        if self.args.datasets:
            script_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(script_dir)
            default_configs_dir = os.path.join(parent_dir, 'configs')
            datasets_dir = [
                os.path.join(self.args.config_dir, 'datasets'),
                os.path.join(self.args.config_dir, 'dataset_collections'),
                os.path.join(default_configs_dir, './datasets'),
                os.path.join(default_configs_dir, './dataset_collections')
            ]
            for dataset_arg in self.args.datasets:
                if '/' in dataset_arg:
                    dataset_name, dataset_suffix = dataset_arg.split('/', 1)
                    dataset_key_suffix = dataset_suffix
                else:
                    dataset_name = dataset_arg
                    dataset_key_suffix = '_datasets'

                for dataset in match_cfg_file(datasets_dir, [dataset_name]):
                    self.logger.info(f'Loading {dataset[0]}: {dataset[1]}')
                    try:
                        cfg = Config.fromfile(dataset[1])
                    except BaseException as e:
                        raise AISBenchConfigError(TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT, f'Config file {dataset[1]} contain invaild syntax: {e}')
                    dataset_cfg_exist = False
                    for k in cfg.keys():
                        if k.endswith(dataset_key_suffix):
                            datasets += cfg[k]
                            dataset_cfg_exist = True
                    if not dataset_cfg_exist:
                        raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"Config file {dataset[1]} does not contain a param end with {dataset_key_suffix}!")
        else:
            if not self.args.custom_dataset_path:
                raise CommandError(TMAN_CODES.CMD_MISS_REQUIRED_ARG, 'You must specify a custom dataset path, or specify --datasets.')
            # lazily import custom dataset support to avoid pulling the
            # huggingface `datasets` dependency in isolated environments
            from ais_bench.benchmark.datasets.custom import make_custom_dataset_config
            dataset = {'path': self.args.custom_dataset_path}
            if self.args.custom_dataset_infer_method is not None:
                dataset['infer_method'] = self.args.custom_dataset_infer_method
            if self.args.custom_dataset_data_type is not None:
                dataset['data_type'] = self.args.custom_dataset_data_type
            if self.args.custom_dataset_meta_path is not None:
                dataset['meta_path'] = self.args.custom_dataset_meta_path
            dataset = make_custom_dataset_config(dataset)
            datasets.append(dataset)
        return datasets

    def _load_models_config(self):
        if not self.args.models:
            raise CommandError(TMAN_CODES.CMD_MISS_REQUIRED_ARG, 'You must specify a config file path, or specify --models and --datasets.')
        models = []
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        default_configs_dir = os.path.join(parent_dir, 'configs')
        models_dir = [
            os.path.join(self.args.config_dir, 'models'),
            os.path.join(default_configs_dir, './models'),

        ]
        if self.args.models:
            for model_arg in self.args.models:
                for model in match_cfg_file(models_dir, [model_arg]):
                    self.logger.info(f'Loading {model[0]}: {model[1]}')
                    try:
                        cfg = Config.fromfile(model[1])
                    except BaseException as e:
                        raise AISBenchConfigError(TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT, f'Config file {model[1]} contain invaild syntax: {e}')
                    if 'models' not in cfg:
                        raise AISBenchConfigError(TMAN_CODES.CFG_CONTENT_MISS_REQUIRED_PARAM, f"Config file {model[1]} does not contain 'models' param")
                    models += cfg['models']
        self._apply_cli_api_model_overrides(models)
        return models

    def _resolve_model_field_name(self, model_cfg):
        """Return the model-name key ('model'/'model_name') accepted by the model
        class, or None if the type accepts neither.

        Which field name a config can carry depends on its `type` (the model
        class), not on the config file itself.
        """
        try:
            params = inspect.signature(model_cfg["type"].__init__).parameters
        except (TypeError, ValueError):
            return None
        for key in ("model", "model_name"):
            if key in params:
                return key
        return None

    def _apply_cli_api_model_overrides(self, models):
        """Override each model config with API model args explicitly given on the CLI.

        Local models do not support these API-only arguments. Explicit CLI
        values are ignored for them with a warning. For service models, only
        fields already present in a model config are overwritten (no new keys
        are injected), so that classes not supporting a given param (e.g.
        MindieStreamApi) are not passed unexpected keywords. The model-name
        field is resolved by the model `type` signature.
        """
        fields = ["path", "request_rate", "retry", "api_key", "host_ip",
                  "host_port", "url", "max_out_len", "batch_size",
                  "trust_remote_code", "generation_kwargs"]
        for model_cfg in models:
            if model_cfg.get("attr", "service") != "service":
                unsupported_args = [
                    "--model-name" if field == "model_name"
                    else f"--{field.replace('_', '-')}"
                    for field in ["model_name", *fields]
                    if getattr(self.args, field, None) is not None
                ]
                if unsupported_args:
                    self.logger.warning(
                        "CLI API model argument(s) %s are not supported for "
                        "local model %s and will be ignored",
                        ", ".join(unsupported_args),
                        model_cfg.get("abbr", "<unknown>"),
                    )
                continue
            # 1) model/model_name depends on the type: overwrite if accepted,
            #    otherwise warn and skip.
            model_val = getattr(self.args, "model_name", None)
            if model_val is not None:
                target_key = self._resolve_model_field_name(model_cfg)
                if target_key is not None:
                    model_cfg[target_key] = model_val
                else:
                    type_name = getattr(model_cfg.get("type"), "__name__", model_cfg.get("type"))
                    self.logger.warning(
                        'CLI --model-name=%s is ignored: model type %s accepts '
                        'neither model nor model_name',
                        model_val, type_name,
                    )
            # 2) Other common fields: only overwrite existing keys.
            for field in fields:
                cli_val = getattr(self.args, field, None)
                if cli_val is None or field not in model_cfg:
                    continue
                if field == "batch_size":
                    # 多档 sweep 时 batch_size 是列表，由组合展开器逐副本写入；
                    # 单值（含长度 1 列表）在此归一成 int 覆盖既有键。
                    cli_val = _normalize_sweep_arg(cli_val)
                    if not isinstance(cli_val, int):
                        continue
                model_cfg[field] = cli_val

    def _load_summarizers_config(self):
        # parse summarizer args
        summarizer_arg = self.args.summarizer if self.args.summarizer is not None else 'example'
        script_dir = os.path.dirname(os.path.abspath(__file__))
        parent_dir = os.path.dirname(script_dir)
        default_configs_dir = os.path.join(parent_dir, 'configs')
        summarizers_dir = [
            os.path.join(self.args.config_dir, 'summarizers'),
            os.path.join(default_configs_dir, './summarizers'),

        ]

        # Check if summarizer_arg contains '/'
        if '/' in summarizer_arg:
            # If it contains '/', split the string by '/'
            # and use the second part as the configuration key
            summarizer_file, summarizer_key = summarizer_arg.split('/', 1)
        else:
            # If it does not contain '/', keep the original logic unchanged
            summarizer_key = 'summarizer'
            summarizer_file = summarizer_arg

        s = match_cfg_file(summarizers_dir, [summarizer_file])[0]
        self.logger.info(f'Loading {s[0]}: {s[1]}')
        try:
            cfg = Config.fromfile(s[1])
        except BaseException as e:
            raise AISBenchConfigError(TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT, f'Config file {s[1]} contain invaild syntax: {e}')
        # Use summarizer_key to retrieve the summarizer definition
        # from the configuration file
        summarizer = cfg[summarizer_key]
        return summarizer

    def _update_and_init_work_dir(self):
        if self.args.work_dir is not None:
            self.cfg['work_dir'] = self.args.work_dir
        else:
            self.cfg.setdefault('work_dir', os.path.join('outputs', 'default'))

        # cfg_time_str defaults to the current time
        self.cfg_time_str = dir_time_str = self.args.dir_time_str

        if self.args.reuse:
            if self.args.reuse == 'latest':
                if not os.path.exists(self.cfg.work_dir) or not os.listdir(
                        self.cfg.work_dir):
                    self.logger.warning('No previous experiment results found to reuse.')
                else:
                    dirs = os.listdir(self.cfg.work_dir)
                    dir_time_str = sorted(dirs)[-1]
            else:
                dir_time_str = self.args.reuse
            self.args.dir_time_str = dir_time_str
            self.logger.info(f'Reusing experiements from {dir_time_str}')

        # update "actual" work_dir
        self.cfg['work_dir'] = osp.join(self.cfg.work_dir, dir_time_str)
        current_workdir = self.cfg['work_dir']
        self.logger.info(f'Current exp folder: {current_workdir}')

        os.makedirs(osp.join(self.cfg.work_dir, 'configs'), exist_ok=True)
        # Remove a response anomaly status left by a previous interrupted run so
        # stale state never blocks or misleads a new run's task board.
        stale_anomaly_status = osp.join(
            self.cfg.work_dir,
            'status_tmp',
            ResponseAnomalyCoordinator.STATUS_FILE_NAME,
        )
        try:
            if os.path.isfile(stale_anomaly_status):
                os.remove(stale_anomaly_status)
        except OSError:
            # Best-effort cleanup; a concurrent process may have removed it.
            pass

    def _update_cfg_of_workflow(self, workflow):
        for work in workflow:
            self.cfg = work.update_cfg(self.cfg)

    @staticmethod
    def _agentx_secret_key(key):
        lowered = str(key).lower()
        return any(word in lowered for word in (
            'key', 'token', 'secret', 'password', 'credential', 'authorization',
        ))

    _AGENTX_SECRET_ARG_RE = re.compile(
        r'(--[A-Za-z0-9_-]*(?:api[-_]?key|token|secret|password|credential|authorization)'
        r'[A-Za-z0-9_-]*)(=|\s+)(\S+)',
        re.IGNORECASE,
    )

    @classmethod
    def _redact_secret_argv_text(cls, text):
        # 透传参数串（--agentx-extra-arg / 数据集 extra_args）里的敏感选项值同样要脱敏，
        # 否则会以明文写进 configs/<时间戳>_<pid>.py 快照。
        redacted = cls._AGENTX_SECRET_ARG_RE.sub(
            lambda match: match.group(1) + match.group(2) + '<redacted>', str(text)
        )
        # --header/-H 里的 Authorization、X-Api-Key 等不命中上面的选项名规则，
        # 复用 console 日志同一条 header 规则补齐。
        return redact_text(redacted, [])

    def _redact_agentx_snapshot(self, cfg):
        cli_args = cfg.get('cli_args') or {}
        if cli_args.get('api_key') is not None:
            cli_args['api_key'] = '<redacted>'
        if cli_args.get('agentx_extra_arg') is not None:
            cli_args['agentx_extra_arg'] = self._redact_secret_argv_text(
                cli_args['agentx_extra_arg']
            )
        if cli_args.get('agentx_env'):
            redacted_items = []
            for item in cli_args['agentx_env']:
                key, sep, value = str(item).partition('=')
                redacted_items.append(key + sep + ('<redacted>' if self._agentx_secret_key(key) else value))
            cli_args['agentx_env'] = redacted_items
        for model in cfg.get('models') or []:
            if model.get('api_key') is not None:
                model['api_key'] = '<redacted>'
        for dataset in cfg.get('datasets') or []:
            dataset_args = dataset.get('args') or {}
            if dataset_args.get('api_key') is not None:
                dataset_args['api_key'] = '<redacted>'
            env = dataset_args.get('env') or {}
            for key in env:
                if self._agentx_secret_key(key):
                    env[key] = '<redacted>'
            if dataset_args.get('extra_args') is not None:
                dataset_args['extra_args'] = self._redact_secret_argv_text(
                    dataset_args['extra_args']
                )

    def _restore_agentx_secrets(self, original, restored):
        original_cli = original.get('cli_args') or {}
        restored_cli = restored.get('cli_args') or {}
        if original_cli.get('api_key') is not None:
            restored_cli['api_key'] = original_cli['api_key']
        if original_cli.get('agentx_env') is not None:
            restored_cli['agentx_env'] = original_cli['agentx_env']
        if original_cli.get('agentx_extra_arg') is not None:
            restored_cli['agentx_extra_arg'] = original_cli['agentx_extra_arg']
        for source, target in zip(original.get('models') or [], restored.get('models') or []):
            if source.get('api_key') is not None:
                target['api_key'] = source['api_key']
        for source, target in zip(original.get('datasets') or [], restored.get('datasets') or []):
            source_args = source.get('args') or {}
            target_args = target.get('args') or {}
            if source_args.get('api_key') is not None:
                target_args['api_key'] = source_args['api_key']
            if source_args.get('env') is not None:
                target_args['env'] = source_args['env']
            if source_args.get('extra_args') is not None:
                target_args['extra_args'] = source_args['extra_args']

    def _dump_and_reload_config(self):
        # dump config
        output_config_path = osp.join(self.cfg.work_dir, 'configs',
                                    f'{self.cfg_time_str}_{os.getpid()}.py')

        is_agentx = self.args.mode in ('agentx', 'agentx_raw')
        original_cfg = copy.deepcopy(self.cfg) if is_agentx else None
        dump_cfg = copy.deepcopy(self.cfg) if is_agentx else self.cfg
        if is_agentx:
            self._redact_agentx_snapshot(dump_cfg)
        recur_convert_config_type(dump_cfg)
        dump_cfg.dump(output_config_path)
        # eval nums set：仅做合法性校验；多档条数由各组合的 test_range 与 manifest 承载
        num_prompts = _normalize_sweep_arg(self.args.num_prompts)
        if isinstance(num_prompts, int) and num_prompts <= 0:
            raise CommandError(TMAN_CODES.INVALID_ARG_VALUE_IN_CMD, "'--num-prompts' must be a positive integer greater than 0.")
        # Config is intentally reloaded here to avoid initialized
        # types cannot be serialized
        try:
            self.cfg = Config.fromfile(output_config_path, format_python_code=False)
            if is_agentx:
                self._restore_agentx_secrets(original_cfg, self.cfg)
        except BaseException as e:
            raise AISBenchConfigError(TMAN_CODES.INVAILD_SYNTAX_IN_CFG_CONTENT, f'Config file {output_config_path} contain invaild syntax: {e}')

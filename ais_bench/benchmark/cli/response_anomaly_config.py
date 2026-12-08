"""Response anomaly detection configuration handling.

These helpers were originally kept inside ``ConfigManager``. They only deal
with the optional ``response_anomaly`` experiment configuration and its
per-model overrides, so they live in their own module.
"""

import os.path as osp

from ais_bench.benchmark.utils.logging.error_codes import TMAN_CODES
from ais_bench.benchmark.utils.logging.exceptions import AISBenchConfigError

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


class ResponseAnomalyConfigurator:
    """Normalize, validate and inject the response anomaly configuration.

    Args:
        cfg (dict): The experiment config, updated in place.
        args: Parsed command line arguments.
        logger: Logger used for warnings.
    """

    def __init__(self, cfg, args, logger):
        self.cfg = cfg
        self.args = args
        self.logger = logger

    def apply(self):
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

    def inject_payload_storage(self):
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
        # ``ConfigDict.setdefault`` returns the plain dict passed in while
        # storing a converted ConfigDict, so writes to the returned object are
        # lost. Re-read the key to get the object actually stored in the model
        # config.
        model_cfg.setdefault('generation_kwargs', {})
        generation_kwargs = model_cfg['generation_kwargs']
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
            # Config snapshots dump ``type`` as a fully qualified class path
            # (e.g. ``...vllm_custom_api_chat.VLLMCustomAPIChat``), so compare
            # the bare class name.
            model_type_name = model_type.rsplit('.', 1)[-1]
            return model_type_name in RESPONSE_ANOMALY_SUPPORTED_MODEL_NAMES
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

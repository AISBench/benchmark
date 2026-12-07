import math
import sys
import os
import types
from datetime import datetime

from mmengine.config import ConfigDict, Config
from ais_bench.benchmark.utils.logging.exceptions import AISBenchConfigError
from ais_bench.benchmark.utils.logging.logger import AISLogger
from ais_bench.benchmark.utils.logging.error_codes import UTILS_CODES

DATASETS_NEED_MODELS = ["ais_bench.benchmark.datasets.synthetic.SyntheticDataset",
                        "ais_bench.benchmark.datasets.sharegpt.ShareGPTDataset",
                        "ais_bench.benchmark.datasets.mooncake_trace.MooncakeTraceDataset"]
MAX_NUM_WORKERS = int(os.cpu_count() * 0.8)
DEFAULT_PRESSURE_TIME = 15
MAX_PRESSURE_TIME = 60 * 60 * 24  # 24 hours
MAX_BATCH_SIZE = 100000
MAX_REQUEST_COUNT = 2 ** 20
MAX_REQUEST_SIZE = 2 ** 20
# 相邻两个测试任务之间的默认等待秒数，供 --cooldown 使用
SWEEP_COOLDOWN_SECONDS = 5

logger = AISLogger()


def get_config_type(obj) -> str:
    if obj is None:
        return None
    if isinstance(obj, str):
        return obj
    return f"{obj.__module__}.{obj.__name__}"


def drop_non_config_objects(config):
    """Remove module and function objects leaked into a config by lazy import.

    mmengine's lazy-import parser keeps every top-level name defined in the
    config file. Standard-library imports without an alias (e.g.
    ``import copy``) are executed as real imports and are not registered as
    imported names, so the module object ends up in the parsed config.
    ``Config.dump`` then renders the module repr into the generated Python
    file, which fails to parse when the file is reloaded. mmengine's non-lazy
    parser drops module and function values, so mirror that behavior here.

    Args:
        config: A ``Config``/``ConfigDict``/``dict`` loaded from a config file.

    Returns:
        The same config with module and function values removed.
    """
    # Use the raw dict to avoid building lazy objects (``ConfigDict.items``
    # resolves every ``LazyObject`` once lazy import is disabled).
    cfg_dict = getattr(config, '_cfg_dict', config)
    if isinstance(cfg_dict, dict):
        for key in [key for key, value in dict.items(cfg_dict)
                    if isinstance(value, (types.ModuleType, types.FunctionType))]:
            del cfg_dict[key]
    return config


def recur_convert_config_type(cfg):
    """Recursively convert the type of the config to the string type.

    Args:
        cfg: The config to convert.
    """
    if isinstance(cfg, (dict, ConfigDict, Config)):
        for key, value in cfg.items():
            if key == "type" or key == "judge_dataset_type":
                cfg[key] = get_config_type(value)
            else:
                cfg[key] = recur_convert_config_type(value)
    elif isinstance(cfg, list):
        for i, item in enumerate(cfg):
            cfg[i] = recur_convert_config_type(item) if isinstance(
                item, (dict, ConfigDict, Config, list)) else item
    else:
        return cfg
    return cfg


def get_current_time_str():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def fill_model_path_if_datasets_need(model_cfg, dataset_cfg):
    data_type = get_config_type(dataset_cfg.get("type"))
    if data_type in DATASETS_NEED_MODELS:
        model_path = model_cfg.get("path")
        trust_remote_code = model_cfg.get("trust_remote_code", False)
        if not model_path:
            raise AISBenchConfigError(
                UTILS_CODES.SYNTHETIC_DS_MISS_REQUIRED_PARAM,
                "[path] in model config is required for synthetic(tokenid) and sharegpt dataset."
            )
        dataset_cfg.update({"model_path": model_path, "trust_remote_code": trust_remote_code})


def fill_test_range_use_num_prompts(num_prompts, dataset_cfg: dict):
    if not num_prompts:
        return
    # 列表形态说明本次运行是多组合 sweep，test_range 由展开器逐副本写入，
    # 这里必须跳过，避免把列表拼进 test_range 字符串。
    if isinstance(num_prompts, (list, tuple)):
        return
    reader_cfg = dataset_cfg["reader_cfg"]
    if "test_range" in reader_cfg:
        if isinstance(num_prompts, int):
            logger.warning("`test_range` has been set, `--num-prompts` will be ignored")
        return
    reader_cfg["test_range"] = f"[:{str(num_prompts)}]"
    logger.info(f"Keeping the first {num_prompts} prompts for dataset [{dataset_cfg.get('abbr')}]")


def clear_repeat_tasks(tasks: list) -> list:
    """Clear repeat tasks in the list.

    Args:
        tasks: A list of tasks.

    Returns:
        A list of tasks without repeat tasks.
    """
    seen = set()
    unique_tasks = []

    for task in tasks:
        model_abbr = task["models"][0].get("abbr")
        dataset_abbr = task["datasets"][0][0].get("abbr")
        key = (model_abbr, dataset_abbr)

        if key not in seen:
            seen.add(key)
            unique_tasks.append(task)

    return unique_tasks


def create_int_validator(
    param_name: str,
    min_value: int = None,
    max_value: int = None,
    allow_none: bool = False,
    error_message_suffix: str = None,
):
    """Create a validator function for integer command-line arguments.

    Args:
        param_name: Name of the parameter (used in error messages)
        min_value: Minimum allowed value (inclusive). If None, no minimum check.
        max_value: Maximum allowed value (inclusive). If None, no maximum check.
        allow_none: If True, allows None values. If False, raises error on None.
        error_message_suffix: Optional suffix to append to error messages for additional context.

    Returns:
        A validator function that can be used as argparse type parameter.

    Example:
        >>> validator = create_int_validator("max_workers", min_value=1, max_value=10)
        >>> validator("5")  # Returns 5
        >>> validator("0")  # Raises ArgumentTypeError
        >>> validator("abc")  # Raises ArgumentTypeError
    """
    def validator(value):
        # Handle None values
        if allow_none and (value is None or str(value).lower() == 'none'):
            return None

        # Convert to integer
        try:
            int_value = int(value)
        except (ValueError, TypeError) as e:
            error_msg = f"`{param_name}` must be an integer, but got {value!r}"
            if error_message_suffix:
                error_msg += f" {error_message_suffix}"
            raise AISBenchConfigError(UTILS_CODES.INVALID_INTEGER_TYPE, error_msg)
        # Check minimum value
        if min_value is not None and int_value < min_value:
            error_msg = f"`{param_name}` must be >= {min_value}, but got {int_value}"
            if error_message_suffix:
                error_msg += f" {error_message_suffix}"
            raise AISBenchConfigError(UTILS_CODES.ARGUMENT_TOO_SMALL, error_msg)

        # Check maximum value
        if max_value is not None and int_value > max_value:
            error_msg = f"`{param_name}` must be <= {max_value}, but got {int_value}"
            if error_message_suffix:
                error_msg += f" {error_message_suffix}"
            raise AISBenchConfigError(UTILS_CODES.ARGUMENT_TOO_LARGE, error_msg)

        return int_value

    return validator


# Create specific validators using the factory function
validate_max_workers = create_int_validator(
    param_name="--max-num-workers",
    min_value=1,
    max_value=MAX_NUM_WORKERS,
    error_message_suffix=f"(maximum recommended: {MAX_NUM_WORKERS}, which is 0.8 * total_cpu_count)"
)

validate_max_workers_per_gpu = create_int_validator(
    param_name="--max-workers-per-gpu",
    min_value=1,
)

validate_num_prompts = create_int_validator(
    param_name="--num-prompts",
    min_value=1,
    allow_none=True,
)

validate_num_warmups = create_int_validator(
    param_name="--num-warmups",
    min_value=0,
)

validate_pressure_time = create_int_validator(
    param_name="--pressure-time",
    min_value=1,
    max_value=MAX_PRESSURE_TIME,
    error_message_suffix=f"(maximum: {MAX_PRESSURE_TIME} seconds, which is 24 hours)"
)

validate_batch_size = create_int_validator(
    param_name="--batch-size",
    min_value=1,
    max_value=MAX_BATCH_SIZE,
)


def validate_cooldown(value):
    """Validate the wait in seconds between consecutive benchmark tasks."""
    try:
        cooldown = float(value)
    except (TypeError, ValueError):
        raise AISBenchConfigError(
            UTILS_CODES.INVALID_TYPE,
            f"`--cooldown` must be a number of seconds, but got {value!r}",
        )
    if not math.isfinite(cooldown) or cooldown < 0:
        raise AISBenchConfigError(
            UTILS_CODES.ARGUMENT_TOO_SMALL,
            f"`--cooldown` must be a non-negative finite number of seconds, but got {value!r}",
        )
    return cooldown


validate_request_count = create_int_validator(
    param_name="--request-count",
    min_value=1,
    max_value=MAX_REQUEST_COUNT,
)

validate_request_size = create_int_validator(
    param_name="--tokenid-config-request-size",
    min_value=1,
    max_value=MAX_REQUEST_SIZE,
)

validate_prefix_len = create_int_validator(
    param_name="--tokenid-config-prefix-len",
    min_value=0,
    error_message_suffix="(an absolute token count is required; fractions/ratios are not supported)",
)

from __future__ import annotations

import copy
import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .errors import ScenarioValidationError


_ALLOWED = {
    "": {"schema_version", "run", "tokenizer", "corpus", "requests", "output", "prefix_cache", "service", "validation", "aisbench", "multimodal"},
    "run": {"run_id", "random_seed", "output_dir", "overwrite"},
    "tokenizer": {"path", "block_size", "revision", "trust_remote_code"},
    "corpus": {"path", "field", "selection", "suffix_mode"},
    "corpus.selection": {"mode", "values", "indices", "question_sha256"},
    "requests": {"count", "input_length", "output_length"},
    "requests.input_length": {"mode", "value", "values", "ranges", "min", "max", "mean", "std", "path"},
    "requests.output_length": {"mode", "value", "min", "max", "mean", "std", "path"},
    "output": {"output_key"},
    "prefix_cache": {"mode", "target_hit_rate", "seed_blocks", "minimum_non_shared_length", "groups", "order"},
    "prefix_cache.groups": {"count", "assignment", "overrides"},
    "prefix_cache.groups.assignment": {"mode", "exponent", "weights"},
    "prefix_cache.order": {"strategy"},
    "service": {"inference_url", "metrics_url", "reset_url", "model", "dp_size", "assume_empty_cache", "engine_label_map", "timeout_seconds", "api_key", "poll_interval_seconds"},
    "validation": {"target_warning_pp", "actual_warning_pp"},
    "aisbench": {"config", "work_dir", "extra_args", "dataset", "model", "steady_state"},
    "aisbench.dataset": {"abbr", "input_columns", "output_column", "prompt_template", "pred_role"},
    "aisbench.model": {"abbr", "attr", "stream", "max_out_len", "retry", "batch_size", "generation_kwargs"},
    "multimodal": {"mmmu_parquet_dir", "scenarios"},
}

MULTIMODAL_SCENARIOS = ("single_1080p", "multi_720p_5")

_MODES = {
    "input": {"fixed", "explicit", "range", "truncated_normal", "csv"},
    "output": {"fixed", "uniform", "truncated_normal", "csv"},
    "selection": {"random", "indices", "question_sha256", "mixed"},
    "suffix": {"records", "source_tail"},
    "assignment": {"uniform", "zipf", "weights"},
    "order": {"sequential", "within_group_shuffle", "interleave", "global_shuffle", "input_len_asc"},
    "cache": {"cold", "warmup"},
}


def _require_dict(value: Any, path: str) -> dict[str, Any]:
    """校验 value 必须是 dict（JSON 对象），否则抛校验错误，原样返回。"""
    if not isinstance(value, dict):
        raise ScenarioValidationError(f"{path or 'scenario'} must be an object")
    return value


def _strict_keys(value: dict[str, Any], path: str) -> None:
    """递归校验 dict 的键是否都在白名单 _ALLOWED 内，拒绝未知字段。"""
    allowed = _ALLOWED.get(path)
    if allowed is not None:
        unknown = sorted(set(value) - allowed)
        if unknown:
            prefix = f"{path}." if path else ""
            raise ScenarioValidationError(f"unknown field: {prefix}{unknown[0]}")
    for key, child in value.items():
        child_path = f"{path}.{key}" if path else key
        if child_path in _ALLOWED:
            _strict_keys(_require_dict(child, child_path), child_path)


def _positive(value: Any, path: str) -> int:
    """校验 value 是正整数（排除 bool），返回原值。"""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ScenarioValidationError(f"{path} must be a positive integer")
    return value


def _non_negative(value: Any, path: str) -> int:
    """校验 value 是非负整数（排除 bool），返回原值。

    prefix_cache.seed_blocks / minimum_non_shared_length 允许为 0，
    用于构造无 seed、无自然后缀的整 prompt 共享场景。
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ScenarioValidationError(f"{path} must be a non-negative integer")
    return value


def _validate_extra_args(value: Any) -> dict[str, Any]:
    """Validate the Scenario mapping used to append AISBench CLI options.

    Scalar values become one option value, lists become ``nargs`` values, and
    booleans represent switch-style options (``true`` emits the option while
    ``false`` omits it).  Keeping the option name as the JSON key makes the
    parameter/value relationship explicit and avoids ambiguous flat lists.
    """
    extra_args = _require_dict(value, "aisbench.extra_args")
    for option, option_value in extra_args.items():
        if not option or not option.startswith("-"):
            raise ScenarioValidationError(
                "aisbench.extra_args keys must be non-empty CLI option names starting with '-'"
            )
        if isinstance(option_value, bool):
            continue
        if isinstance(option_value, (str, int, float)):
            continue
        if isinstance(option_value, list) and option_value and all(
            not isinstance(item, bool) and isinstance(item, (str, int, float))
            for item in option_value
        ):
            continue
        raise ScenarioValidationError(
            f"aisbench.extra_args[{option!r}] must be a string, number, boolean, "
            "or a non-empty list of strings/numbers"
        )
    return extra_args


def _mode(section: dict[str, Any], allowed: set[str], path: str) -> str:
    """校验 section 的 mode 取值必须在 allowed 集合内，返回 mode。"""
    value = section.get("mode")
    if value not in allowed:
        raise ScenarioValidationError(f"{path}.mode must be one of {sorted(allowed)}")
    return value


def _validate_input_config(config: dict[str, Any], path: str, base: Path, expected_count: int | None) -> None:
    """按 mode 校验输入长度配置（fixed/explicit/range/truncated_normal/csv），并解析 csv 路径。"""
    mode = _mode(config, _MODES["input"], path)
    unknown = set(config) - {"mode", "value", "values", "ranges", "min", "max", "mean", "std", "path"}
    if unknown:
        raise ScenarioValidationError(f"unknown field: {path}.{sorted(unknown)[0]}")
    if mode == "fixed":
        _positive(config.get("value"), f"{path}.value")
    elif mode == "explicit":
        # 显式列表：逐项校验为正整数，且数量须等于请求总数。
        values = config.get("values")
        if not isinstance(values, list) or not values:
            raise ScenarioValidationError(f"{path}.values must be a non-empty list")
        for index, value in enumerate(values):
            _positive(value, f"{path}.values[{index}]")
        if expected_count is not None and len(values) != expected_count:
            raise ScenarioValidationError(f"{path}.values length must equal expected request count")
    elif mode == "range":
        # 区间抽样：每段校验 min/max/count，且总数须等于请求总数。
        ranges = config.get("ranges")
        if not isinstance(ranges, list) or not ranges:
            raise ScenarioValidationError(f"{path}.ranges must be a non-empty list")
        total = 0
        for index, item in enumerate(ranges):
            if not isinstance(item, dict) or set(item) - {"min", "max", "count"}:
                raise ScenarioValidationError(f"{path}.ranges[{index}] has invalid fields")
            low = _positive(item.get("min"), f"{path}.ranges[{index}].min")
            high = _positive(item.get("max"), f"{path}.ranges[{index}].max")
            if high < low:
                raise ScenarioValidationError(f"{path}.ranges[{index}].max must be >= min")
            total += _positive(item.get("count"), f"{path}.ranges[{index}].count")
        if expected_count is not None and total != expected_count:
            raise ScenarioValidationError(f"{path} range counts must equal expected request count")
    elif mode == "truncated_normal":
        # 截断正态：校验 min/max 区间与 std>0。
        low = _positive(config.get("min"), f"{path}.min")
        high = _positive(config.get("max"), f"{path}.max")
        if high < low:
            raise ScenarioValidationError(f"{path}.max must be >= min")
        if "std" in config and float(config["std"]) <= 0:
            raise ScenarioValidationError(f"{path}.std must be positive")
    else:
        # csv 模式：要求 path 非空并解析为绝对路径。
        if not isinstance(config.get("path"), str) or not config["path"]:
            raise ScenarioValidationError(f"{path}.path must be a non-empty string")
        config["path"] = _resolve_path(base, config["path"])


def _validate_output_config(config: dict[str, Any], path: str, base: Path) -> None:
    """按 mode 校验输出长度配置（fixed/uniform/truncated_normal/csv），并解析 csv 路径。"""
    mode = _mode(config, _MODES["output"], path)
    unknown = set(config) - {"mode", "value", "min", "max", "mean", "std", "path"}
    if unknown:
        raise ScenarioValidationError(f"unknown field: {path}.{sorted(unknown)[0]}")
    if mode == "fixed":
        _positive(config.get("value"), f"{path}.value")
    elif mode in {"uniform", "truncated_normal"}:
        low = _positive(config.get("min"), f"{path}.min")
        high = _positive(config.get("max"), f"{path}.max")
        if high < low:
            raise ScenarioValidationError(f"{path}.max must be >= min")
        if mode == "truncated_normal" and "std" in config and float(config["std"]) <= 0:
            raise ScenarioValidationError(f"{path}.std must be positive")
    else:
        if not isinstance(config.get("path"), str) or not config["path"]:
            raise ScenarioValidationError(f"{path}.path must be a non-empty string")
        config["path"] = _resolve_path(base, config["path"])


def _minimum_input_tokens(config: dict[str, Any], path: str) -> int:
    """计算输入长度配置能产生的最小 token 数（用于校验非共享区约束）。"""
    mode = config["mode"]
    if mode == "fixed":
        return int(config["value"])
    if mode == "explicit":
        return min(int(value) for value in config["values"])
    if mode == "range":
        return min(int(item["min"]) for item in config["ranges"])
    if mode == "truncated_normal":
        return int(config["min"])
    # csv 模式：读取文件并取 input 长度列的最小值。
    try:
        with Path(config["path"]).open(encoding="utf-8-sig", newline="") as source:
            rows = list(csv.DictReader(source))
    except OSError as exc:
        raise ScenarioValidationError(f"{path} CSV cannot be read: {exc}") from exc
    aliases = ("input_prompt_tokens", "content_tokens", "input_tokens")
    if not rows:
        raise ScenarioValidationError(f"{path} CSV must contain at least one data row")
    column = next((name for name in aliases if name in rows[0]), None)
    if column is None:
        raise ScenarioValidationError(f"{path} CSV requires one of columns {list(aliases)}")
    try:
        return min(int(row[column]) for row in rows)
    except (KeyError, TypeError, ValueError) as exc:
        raise ScenarioValidationError(f"{path} CSV contains an invalid input length: {exc}") from exc


@dataclass(frozen=True)
class Scenario:
    """校验通过后的场景对象：保存源文件路径与规范化后的有效配置。"""

    source_path: Path   # 场景 JSON 文件绝对路径
    data: dict[str, Any]  # 规范化后的完整配置（含默认值）

    @property
    def run_id(self) -> str:
        return self.data["run"]["run_id"]

    @property
    def random_seed(self) -> int:
        return self.data["run"]["random_seed"]

    @property
    def output_dir(self) -> Path:
        return Path(self.data["run"]["output_dir"])

    @property
    def block_size(self) -> int:
        return self.data["tokenizer"]["block_size"]

    @property
    def cache_mode(self) -> str:
        return self.data["prefix_cache"]["mode"]

    @property
    def dp_size(self) -> int:
        return self.data["service"]["dp_size"]

    def section(self, name: str) -> dict[str, Any]:
        """按段名取配置，如 scenario.section("service")。"""
        return self.data[name]

    def to_effective_dict(self) -> dict[str, Any]:
        """返回一份深拷贝的有效配置，调用方可安全修改而不影响内部数据。"""
        return copy.deepcopy(self.data)


def new_execution_timestamp() -> str:
    """Return a filename-safe local timestamp with second resolution."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def with_execution_timestamp(scenario: Scenario, timestamp: str) -> Scenario:
    """Append one execution timestamp to both run_id and output_dir."""
    if len(timestamp) != 15 or timestamp[8] != "_" or not (timestamp[:8] + timestamp[9:]).isdigit():
        raise ScenarioValidationError("execution timestamp must use YYYYMMDD_HHMMSS")
    data = scenario.to_effective_dict()
    data["run"]["run_id"] = f"{scenario.run_id}_{timestamp}"
    output_dir = scenario.output_dir
    if not output_dir.name:
        raise ScenarioValidationError("run.output_dir must have a final directory name")
    data["run"]["output_dir"] = str(output_dir.parent / f"{output_dir.name}_{timestamp}")
    return Scenario(scenario.source_path, data)


def _resolve_path(base: Path, value: str) -> str:
    """把配置里的路径解析为绝对路径：相对路径以 base 为基准。"""
    path = Path(value)
    return str((base / path).resolve() if not path.is_absolute() else path.resolve())


def _validate_prefix_cache_settings(
    pc: dict[str, Any],
    tokenizer: dict[str, Any],
    input_cfg: dict[str, Any],
    source: Path,
) -> str:
    """Validate settings used only by the text Prefix Cache generator."""
    cache_mode = _mode(pc, _MODES["cache"], "prefix_cache")
    target = pc.get("target_hit_rate")
    if isinstance(target, bool) or not isinstance(target, (int, float)) or not 0 <= target <= 1:
        raise ScenarioValidationError("prefix_cache.target_hit_rate must be in [0, 1]")
    pc["seed_blocks"] = _non_negative(pc.get("seed_blocks", 1), "prefix_cache.seed_blocks")
    seed_tokens = tokenizer["block_size"] * pc["seed_blocks"]
    pc["minimum_non_shared_length"] = _non_negative(
        pc.get("minimum_non_shared_length", seed_tokens),
        "prefix_cache.minimum_non_shared_length",
    )
    if pc["minimum_non_shared_length"] < seed_tokens:
        raise ScenarioValidationError(
            f"prefix_cache.minimum_non_shared_length must be at least seed length {seed_tokens}"
        )
    reserved_tokens = pc["minimum_non_shared_length"]
    if _minimum_input_tokens(input_cfg, "requests.input_length") < reserved_tokens:
        raise ScenarioValidationError(
            f"requests.input_length must be at least {reserved_tokens} tokens to contain the configured non-shared region"
        )
    groups = _require_dict(pc.get("groups"), "prefix_cache.groups")
    groups["count"] = _positive(groups.get("count"), "prefix_cache.groups.count")
    assignment = groups.setdefault("assignment", {"mode": "uniform"})
    _mode(assignment, _MODES["assignment"], "prefix_cache.groups.assignment")
    overrides = groups.setdefault("overrides", {})
    if not isinstance(overrides, dict):
        raise ScenarioValidationError("prefix_cache.groups.overrides must be an object")
    for group_id, override in overrides.items():
        expected_group_id = (
            group_id.startswith("group-")
            and group_id[6:].isdigit()
            and int(group_id[6:]) < groups["count"]
        )
        if not expected_group_id:
            raise ScenarioValidationError(f"invalid Prefix Group override id: {group_id}")
        if not isinstance(override, dict):
            raise ScenarioValidationError(
                f"prefix_cache.groups.overrides.{group_id} must be an object"
            )
        unknown = set(override) - {"input_length", "output_length", "corpus_selection"}
        if unknown:
            raise ScenarioValidationError(
                f"unknown field: prefix_cache.groups.overrides.{group_id}.{sorted(unknown)[0]}"
            )
        if "input_length" in override:
            path = f"prefix_cache.groups.overrides.{group_id}.input_length"
            _validate_input_config(override["input_length"], path, source.parent, None)
            if _minimum_input_tokens(override["input_length"], path) < reserved_tokens:
                raise ScenarioValidationError(
                    f"{path} must be at least {reserved_tokens} tokens to contain the configured non-shared region"
                )
        if "output_length" in override:
            _validate_output_config(
                override["output_length"],
                f"prefix_cache.groups.overrides.{group_id}.output_length",
                source.parent,
            )
        if "corpus_selection" in override:
            _mode(
                override["corpus_selection"],
                _MODES["selection"],
                f"prefix_cache.groups.overrides.{group_id}.corpus_selection",
            )
    # 100% 整 prompt 缓存模式：无 seed、无自然后缀，所有请求共享同一个
    # 整块对齐的 prompt。输入长度固定即可；vLLM 对恰好整块结束的 prompt
    # 不缓存最后一个完整块（L=4096、B=128 时实测只有 31/32 命中），因此
    # 推荐使用 N*block_size + 1 的形式：最后一个完整块可被缓存，唯一未
    # 命中的是 1 token 的不完整尾块，理论命中率 floor((L-1)/B)*B/L ≈ 99.98%。
    full_prompt_shared = pc["seed_blocks"] == 0 and pc["minimum_non_shared_length"] == 0
    if full_prompt_shared and target == 1.0:
        if input_cfg.get("mode") != "fixed":
            raise ScenarioValidationError(
                "100% full-prompt mode requires requests.input_length.mode='fixed'"
            )
        if int(input_cfg["value"]) <= tokenizer["block_size"]:
            raise ScenarioValidationError(
                "100% full-prompt mode requires input_length greater than one block"
            )
        if overrides:
            raise ScenarioValidationError(
                "100% full-prompt mode does not support prefix_cache.groups.overrides"
            )
    order = pc.setdefault("order", {"strategy": "interleave"})
    if order.get("strategy") not in _MODES["order"]:
        raise ScenarioValidationError(
            f"prefix_cache.order.strategy must be one of {sorted(_MODES['order'])}"
        )
    return cache_mode


def _validate(raw: dict[str, Any], source: Path, *, mode: str = "text") -> dict[str, Any]:
    """对原始场景 dict 做完整语义校验与默认值填充，返回规范化副本。

    校验缺失/未知字段、类型与取值约束、路径解析、prefix cache 相关的一致性
    （如非共享区下限、分组覆盖 id、cold 多 DP 的地址要求），并原地补默认值。
    """
    if mode not in {"text", "mm"}:
        raise ScenarioValidationError("scenario mode must be 'text' or 'mm'")
    _strict_keys(raw, "")
    # 深拷贝后再修改，避免污染调用方的原始数据。
    data = copy.deepcopy(raw)
    # Scenario 允许省略配置值；默认值与 config_examples/scenario.example.json
    # 保持一致。多态配置（range/csv 等）只在整个配置缺失或 fixed 模式下
    # 填默认，避免给其他 mode 注入不合法的 fixed 字段。
    data.setdefault("schema_version", "1.0")
    data.setdefault("run", {})
    data.setdefault("tokenizer", {})
    data.setdefault("corpus", {})
    data.setdefault("requests", {})
    data.setdefault("output", {})
    data.setdefault("prefix_cache", {})
    data.setdefault("service", {})
    data.setdefault("validation", {})
    data.setdefault("aisbench", {})
    data.setdefault("multimodal", {})
    run = _require_dict(data["run"], "run")
    tokenizer = _require_dict(data["tokenizer"], "tokenizer")
    corpus = _require_dict(data["corpus"], "corpus")
    requests = _require_dict(data["requests"], "requests")
    output = _require_dict(data["output"], "output")
    pc = _require_dict(data["prefix_cache"], "prefix_cache")
    service = _require_dict(data["service"], "service")
    multimodal = _require_dict(data["multimodal"], "multimodal")
    run.setdefault("run_id", "gsm8k-prefix-cache-60")
    run.setdefault("random_seed", 42)
    run.setdefault("output_dir", "./outputs/gsm8k-prefix-cache-60")
    tokenizer.setdefault("path", "/home/weights/Qwen3.6-27B")
    if mode == "text":
        tokenizer.setdefault("block_size", 16)
    corpus.setdefault("path", "./GSM8K.jsonl")
    requests.setdefault("count", 100)
    input_cfg = requests.setdefault("input_length", {"mode": "fixed", "value": 1024})
    if isinstance(input_cfg, dict):
        input_cfg.setdefault("mode", "fixed")
        if input_cfg["mode"] == "fixed":
            input_cfg.setdefault("value", 1024)
    output_cfg = requests.setdefault("output_length", {"mode": "fixed", "value": 32})
    if isinstance(output_cfg, dict):
        output_cfg.setdefault("mode", "fixed")
        if output_cfg["mode"] == "fixed":
            output_cfg.setdefault("value", 32)
    output.setdefault("output_key", None)
    if mode == "text":
        pc.setdefault("mode", "warmup")
        pc.setdefault("target_hit_rate", 0.6)
        pc.setdefault("seed_blocks", 1)
        groups_cfg = pc.setdefault("groups", {"count": 1, "assignment": {"mode": "uniform"}})
        if isinstance(groups_cfg, dict):
            groups_cfg.setdefault("count", 1)
            assignment_cfg = groups_cfg.setdefault("assignment", {"mode": "uniform"})
            if isinstance(assignment_cfg, dict):
                assignment_cfg.setdefault("mode", "uniform")
        order_cfg = pc.setdefault("order", {"strategy": "interleave"})
        if isinstance(order_cfg, dict):
            order_cfg.setdefault("strategy", "interleave")
    service.setdefault("inference_url", "http://127.0.0.1:8000/v1/completions")
    service.setdefault("metrics_url", "http://127.0.0.1:8000/metrics")
    service.setdefault("reset_url", "http://127.0.0.1:8000/reset_prefix_cache")
    service.setdefault("model", "model-name")
    service.setdefault("dp_size", 2)
    service.setdefault("assume_empty_cache", False)
    if data["schema_version"] != "1.0":
        raise ScenarioValidationError("schema_version must be '1.0'")
    if not isinstance(run.get("run_id"), str) or not run["run_id"].strip():
        raise ScenarioValidationError("run.run_id must be a non-empty string")
    if isinstance(run.get("random_seed"), bool) or not isinstance(run.get("random_seed"), int):
        raise ScenarioValidationError("run.random_seed must be an integer")
    run.setdefault("overwrite", False)
    run["output_dir"] = _resolve_path(source.parent, run["output_dir"])
    if mode == "text":
        tokenizer["block_size"] = _positive(tokenizer.get("block_size"), "tokenizer.block_size")
    tokenizer.setdefault("revision", None)
    tokenizer.setdefault("trust_remote_code", False)
    corpus.setdefault("field", "question")
    corpus["path"] = _resolve_path(source.parent, corpus["path"])
    selection = corpus.setdefault("selection", {"mode": "random"})
    if isinstance(selection, dict):
        selection.setdefault("mode", "random")
    _mode(selection, _MODES["selection"], "corpus.selection")
    # suffix_mode=source_tail 时，自然后缀取自共享前缀所来源的那条语料的结尾，
    # 从而让 prompt 以该语料原本的任务/问题结尾（而不是截断的半句话）。
    suffix_mode = corpus.get("suffix_mode", "records")
    if suffix_mode not in _MODES["suffix"]:
        raise ScenarioValidationError(
            f"corpus.suffix_mode must be one of {sorted(_MODES['suffix'])}"
        )
    corpus["suffix_mode"] = suffix_mode
    count = _positive(requests.get("count"), "requests.count")
    input_cfg = _require_dict(input_cfg, "requests.input_length")
    output_cfg = _require_dict(output_cfg, "requests.output_length")
    _validate_input_config(input_cfg, "requests.input_length", source.parent, count)
    _validate_output_config(output_cfg, "requests.output_length", source.parent)
    if output["output_key"] not in (None, "max_tokens", "output_tokens"):
        raise ScenarioValidationError(
            "output.output_key must be null, 'max_tokens', or 'output_tokens'"
        )
    cache_mode = (
        _validate_prefix_cache_settings(pc, tokenizer, input_cfg, source)
        if mode == "text"
        else None
    )
    service["dp_size"] = _positive(service.get("dp_size", 1), "service.dp_size")
    service.setdefault("reset_url", None)
    service.setdefault("assume_empty_cache", False)
    service.setdefault("engine_label_map", {})
    service.setdefault("timeout_seconds", 30)
    service.setdefault("api_key", "")
    service.setdefault("poll_interval_seconds", 5.0)
    poll_interval = service.get("poll_interval_seconds")
    if isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float)) or poll_interval < 0:
        raise ScenarioValidationError("service.poll_interval_seconds must be a non-negative number")
    for field in ("inference_url", "metrics_url", "model"):
        if not isinstance(service.get(field), str) or not service[field]:
            raise ScenarioValidationError(f"service.{field} must be a non-empty string")
    validation = _require_dict(data["validation"], "validation")
    validation.setdefault("target_warning_pp", 1.0)
    validation.setdefault("actual_warning_pp", 5.0)
    aisbench = _require_dict(data["aisbench"], "aisbench")
    steady_state = aisbench.get("steady_state", False)
    if not isinstance(steady_state, bool):
        raise ScenarioValidationError("aisbench.steady_state must be a boolean")
    aisbench.setdefault("config", "./plugins/prefix_cache/config_examples/prefix_cache_perf.py")
    aisbench.setdefault("work_dir", "./outputs/default")
    aisbench.setdefault("extra_args", {})
    dataset_cfg = _require_dict(aisbench.setdefault("dataset", {}), "aisbench.dataset")
    dataset_cfg.setdefault("abbr", None)
    dataset_cfg.setdefault("input_columns", ["question", "max_out_len"])
    dataset_cfg.setdefault("output_column", "answer")
    dataset_cfg.setdefault("prompt_template", "{question}")
    dataset_cfg.setdefault("pred_role", "BOT")
    model_cfg = _require_dict(aisbench.setdefault("model", {}), "aisbench.model")
    model_cfg.setdefault("abbr", None)
    model_cfg.setdefault("attr", "service")
    model_cfg.setdefault("stream", True)
    model_cfg.setdefault("max_out_len", 1)
    model_cfg.setdefault("retry", 2)
    model_cfg.setdefault("batch_size", 1)
    model_cfg.setdefault("generation_kwargs", {"temperature": 0, "ignore_eos": True})
    for field in ("config", "work_dir"):
        if not isinstance(aisbench[field], str) or not aisbench[field]:
            raise ScenarioValidationError(f"aisbench.{field} must be a non-empty string")
    _validate_extra_args(aisbench["extra_args"])
    if dataset_cfg["abbr"] is not None and (
        not isinstance(dataset_cfg["abbr"], str) or not dataset_cfg["abbr"]
    ):
        raise ScenarioValidationError("aisbench.dataset.abbr must be null or a non-empty string")
    if dataset_cfg["input_columns"] != ["question", "max_out_len"]:
        raise ScenarioValidationError(
            "aisbench.dataset.input_columns must equal ['question', 'max_out_len'] "
            "to preserve prompt and per-request output-length semantics"
        )
    if dataset_cfg["output_column"] != "answer":
        raise ScenarioValidationError("aisbench.dataset.output_column must be 'answer'")
    if dataset_cfg["prompt_template"] != "{question}":
        raise ScenarioValidationError(
            "aisbench.dataset.prompt_template must be '{question}' to preserve theoretical token accounting"
        )
    if not isinstance(dataset_cfg["pred_role"], str) or not dataset_cfg["pred_role"]:
        raise ScenarioValidationError("aisbench.dataset.pred_role must be a non-empty string")
    if model_cfg["abbr"] is not None and (
        not isinstance(model_cfg["abbr"], str) or not model_cfg["abbr"]
    ):
        raise ScenarioValidationError("aisbench.model.abbr must be null or a non-empty string")
    if model_cfg["attr"] != "service":
        raise ScenarioValidationError(
            "aisbench.model.attr must be 'service': the Prefix Cache model is a "
            "served API, and any other value makes AISBench skip perf summarization "
            "(TTFT/TPOT/ITL) for it"
        )
    if not isinstance(model_cfg["stream"], bool):
        raise ScenarioValidationError("aisbench.model.stream must be a boolean")
    _positive(model_cfg["max_out_len"], "aisbench.model.max_out_len")
    retry = model_cfg["retry"]
    if isinstance(retry, bool) or not isinstance(retry, int) or retry < 0:
        raise ScenarioValidationError("aisbench.model.retry must be a non-negative integer")
    _positive(model_cfg["batch_size"], "aisbench.model.batch_size")
    if not isinstance(model_cfg["generation_kwargs"], dict):
        raise ScenarioValidationError("aisbench.model.generation_kwargs must be an object")
    multimodal.setdefault("scenarios", [MULTIMODAL_SCENARIOS[0]])
    mmmu_parquet_dir = multimodal.get("mmmu_parquet_dir")
    if mmmu_parquet_dir is not None:
        if not isinstance(mmmu_parquet_dir, str) or not mmmu_parquet_dir:
            raise ScenarioValidationError(
                "multimodal.mmmu_parquet_dir must be a non-empty string when configured"
            )
        multimodal["mmmu_parquet_dir"] = _resolve_path(source.parent, mmmu_parquet_dir)
    scenarios = multimodal["scenarios"]
    if not isinstance(scenarios, list) or not scenarios:
        raise ScenarioValidationError("multimodal.scenarios must be a non-empty list")
    if any(not isinstance(item, str) or item not in MULTIMODAL_SCENARIOS for item in scenarios):
        raise ScenarioValidationError(
            f"multimodal.scenarios entries must be one of {list(MULTIMODAL_SCENARIOS)}"
        )
    if len(set(scenarios)) != len(scenarios):
        raise ScenarioValidationError("multimodal.scenarios must not contain duplicates")
    # cold 多 DP 必须显式提供推理地址，否则无法路由。
    if mode == "text" and cache_mode == "cold" and service["dp_size"] > 1 and not service["inference_url"]:
        raise ScenarioValidationError("cold multi-DP requires inference_url")
    return data


def validate_scenario_mode(scenario: Scenario, mode: str) -> None:
    """Validate constraints that depend on the CLI prepare mode."""
    if mode not in {"text", "mm"}:
        raise ScenarioValidationError("prepare mode must be 'text' or 'mm'")
    if mode == "text":
        return
    multimodal = scenario.section("multimodal")
    if not multimodal.get("mmmu_parquet_dir"):
        raise ScenarioValidationError(
            "multimodal.mmmu_parquet_dir is required when prepare --mode mm"
        )
    requests = scenario.section("requests")
    if requests["input_length"]["mode"] != "fixed":
        raise ScenarioValidationError(
            "requests.input_length.mode must be 'fixed' when prepare --mode mm"
        )
    if requests["output_length"]["mode"] != "fixed":
        raise ScenarioValidationError(
            "requests.output_length.mode must be 'fixed' when prepare --mode mm"
        )


def load_scenario(path: Path | str, *, mode: str = "text") -> Scenario:
    """读取并解析场景 JSON 文件，校验后返回 Scenario 对象。

    任何读取/解析/校验失败都会以 ScenarioValidationError 形式抛出。
    """
    source = Path(path).resolve()
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ScenarioValidationError(f"cannot read scenario {source}: {exc}") from exc
    return Scenario(source, _validate(_require_dict(raw, "scenario"), source, mode=mode))

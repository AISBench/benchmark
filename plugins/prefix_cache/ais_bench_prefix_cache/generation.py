from __future__ import annotations

import csv
import hashlib
import itertools
import json
import logging
import math
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Protocol, Sequence

from .errors import ArtifactValidationError, PromptRoundTripError, ScenarioValidationError

logger = logging.getLogger(__name__)

_ColdObjective = tuple[float, float, float, float]
_ColdStateKey = tuple[tuple[int, ...], int]
_ColdStateValue = tuple[_ColdObjective, tuple[int, ...], tuple[int, ...]]
_ColdStates = dict[_ColdStateKey, _ColdStateValue]
_ColdLaneLayout = tuple[
    dict[tuple[str, int], list[int]],
    list[tuple[str, int]],
    list[int],
    list[int],
    dict[tuple[str, int], list[int]],
]
_COLD_BEAM_WIDTH = 256
_COLD_BEAM_TRANSITION_LIMIT = 2_000_000
_BOUNDARY_REPAIR_WINDOW = 32
_BOUNDARY_REPAIR_ATTEMPTS = 64
_BOUNDARY_REPAIR_CORE_EDGE = 3


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = False) -> str: ...


# Retain the tokenizer alongside its cached tokens so its identity cannot be
# reused while entries survive. Tokenizer configuration must stay immutable.
CorpusTokenCache = dict[tuple[int, str, bool], tuple[TokenizerLike, tuple[int, ...]]]


@dataclass(frozen=True)
class GSMRecord:
    """语料（GSM8K）中的一条记录。"""
    line_index: int        # 源文件行号
    question: str          # 规范化后的题干文本
    question_sha256: str   # 题干的 SHA-256，用于去重/溯源


@dataclass(frozen=True)
class CanonicalPrefix:
    """某个 Prefix Group 的规范化共享前缀（由语料重复拼接并截断到所需长度）。"""
    group_id: str
    text: str                      # 前缀文本
    token_ids: tuple[int, ...]     # 前缀 token 序列
    sha256: str                    # 前缀指纹
    gsm_indices: tuple[int, ...]   # 来源语料行号
    gsm_hashes: tuple[str, ...]    # 来源语料 hash
    boundary_repairs: tuple[dict[str, Any], ...] = ()
    marker_tokens: int = 0         # 首个语料前的确定性 group marker 长度


@dataclass(frozen=True)
class RequestPlan:
    """一条请求的完整生成计划（构造 prompt 与模拟命中率的载体）。"""
    request_id: str
    sequence_index: int            # 全局序号
    group_id: str                  # 所属 Prefix Group
    occurrence_index_within_group: int  # 组内出现次序
    dp_rank: int | None            # cold 模式下路由到的 DP 卡
    lane_sequence: int | None      # 该 lane 内的序号（用于串行放行）
    target_input_tokens: int
    actual_input_tokens: int       # 实际构造出的输入 token 数
    max_tokens: int
    shared_prefix_tokens: int      # 共享前缀长度（求解器的核心决策量）
    seed_tokens: int               # 唯一 seed 块长度
    natural_suffix_tokens: int     # 自然后缀长度
    question: str = ""
    answer: str = "none"
    gsm_indices: tuple[int, ...] = ()
    gsm_hashes: tuple[str, ...] = ()
    canonical_prefix_sha256: str = ""
    seed_sha256: str = ""
    request_random_seed: int = 0
    watermark_before: int = 0      # 模拟：请求到达前缓存水位
    theoretical_hit_tokens: int = 0  # 模拟：理论命中 token 数
    watermark_after: int = 0       # 模拟：请求后缓存水位
    suffix_padding_tokens: int = 0
    boundary_repairs: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        if not self.boundary_repairs:
            row.pop("boundary_repairs")
        if not self.suffix_padding_tokens:
            row.pop("suffix_padding_tokens")
        return row


@dataclass(frozen=True)
class TheorySummary:
    """缓存水位模拟的汇总结果。"""
    rows: tuple[RequestPlan, ...]
    total_input_tokens: int
    total_hit_tokens: int
    global_hit_rate: float
    group_stats: dict[str, dict[str, float | int]]
    dp_stats: dict[int, dict[str, float | int]]


@dataclass(frozen=True)
class SolveResult:
    """共享前缀长度求解的结果与可达性/偏差诊断。"""
    shared_prefix_tokens: tuple[int, ...]   # 每条请求的共享前缀长度（核心产物）
    requested_hit_tokens: int               # 目标命中 token 数
    effective_hit_tokens: int               # 实际达到的命中 token 数
    effective_hit_rate: float
    min_reachable_rate: float               # 理论最低可达命中率（全不共享）
    max_reachable_rate: float               # 理论最高可达命中率（全共享）
    target_reachable: bool                  # 目标命中率是否落在可达区间
    group_reachability: dict[str, dict[str, float]]  # 各组的可达区间
    adjusted: bool                          # 是否因约束无法精确命中目标
    reason: str | None                      # 无法精确命中的原因
    strategy: str = "unknown"               # 实际采用的求解策略
    trajectory_status: str = "PASS"         # PASS / BEST_EFFORT
    trajectory_issues: tuple[str, ...] = () # 无法完全满足平滑轨迹时的诊断


def _message_text(message: dict, index: int | None = None) -> str:
    """Extract ``role`` and string ``content`` from one OpenAI-style message."""
    content = message.get("content")
    if not isinstance(content, str):
        where = f" at index {index}" if index is not None else ""
        raise TypeError(
            f"message object{where} must have a string 'content' field, "
            f"got {type(content).__name__}"
        )
    role = message.get("role")
    if isinstance(role, str) and role:
        return f"{role}: {content}"
    return content


def normalize_question(value: Any) -> str:
    """规范化语料文本：支持纯文本、消息列表和单条消息。

    - ``str``: 保持原有行为（合并空白、去首尾空格）。
    - ``list`` / ``tuple``: 逐项提取文本后拼接；字符串原样保留，
      ``{"role": ..., "content": ...}`` 消息保留 ``role: content``，
      项之间用空行分隔。
    - ``dict``: 取 ``role: content``（无 role 时只取 content）。

    其它类型抛 ``TypeError``，由 :func:`load_gsm8k` 转为可读的语料校验错误。
    """
    if isinstance(value, str):
        text = value
    elif isinstance(value, dict):
        text = _message_text(value)
    elif isinstance(value, (list, tuple)):
        parts: list[str] = []
        for index, item in enumerate(value):
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(_message_text(item, index))
            else:
                raise TypeError(
                    "corpus field list items must be strings or message "
                    f"objects, got {type(item).__name__} at index {index}"
                )
        text = "\n\n".join(parts)
    else:
        raise TypeError(
            "corpus field must be a string, a message list, or a message "
            f"object, got {type(value).__name__}"
        )
    return " ".join(text.strip().split())


_PARQUET_SUFFIXES = frozenset({".parquet", ".pq"})
_PARQUET_BATCH_SIZE = 16


def _decode_parquet_cell(value: Any, location: str = "parquet cell") -> Any:
    """解码 parquet 中以字符串存储的 JSON 数组/对象。

    MRCR 的 ``prompt`` 列在 parquet 中是 JSON 字符串；若不解析，消息结构会被
    当成普通 JSON 文本拼进语料，``role`` 和 ``content`` 都无法按字段处理。
    非法 JSON 保留为普通文本，但必须记录带行号的告警，避免静默损坏 MRCR。
    """
    if not isinstance(value, str):
        return value
    stripped = value.lstrip()
    if not stripped.startswith(("[", "{")):
        return value
    try:
        decoded = json.loads(value)
    except json.JSONDecodeError as exc:
        logger.warning(
            "[gen] %s looks like JSON but is malformed (%s at char %d); "
            "preserving it as plain text",
            location, exc.msg, exc.pos,
        )
        return value
    return decoded if isinstance(decoded, (list, dict)) else value


def _parquet_field_values(path: Path, field: str) -> Iterable[Any]:
    """按批流式读取 parquet 的一列，避免一次性载入整个大文件。"""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ScenarioValidationError(
            "pyarrow is required to read parquet corpora; "
            "install it with 'pip install pyarrow'"
        ) from exc
    try:
        parquet = pq.ParquetFile(path)
    except Exception as exc:
        raise ScenarioValidationError(f"cannot read parquet corpus {path}: {exc}") from exc
    available = parquet.schema_arrow.names
    if field not in available:
        raise ScenarioValidationError(
            f"parquet corpus {path} has no field {field!r}; "
            f"available fields: {', '.join(available)}"
        )
    row_index = 0
    for batch in parquet.iter_batches(columns=[field], batch_size=_PARQUET_BATCH_SIZE):
        for value in batch.column(0).to_pylist():
            location = f"{path} row {row_index}"
            row_index += 1
            yield _decode_parquet_cell(value, location)


def load_gsm8k(path: Path, field: str = "question") -> list[GSMRecord]:
    """读取 JSONL 或 Parquet 语料并构造 GSMRecord 列表，校验空内容。

    - ``.parquet`` / ``.pq``：按 ``field`` 列流式读取，行号从 0 开始；
      若单元格是 JSON 编码的消息数组/对象（如 MRCR 的 ``prompt``），
      会自动解码后交给 :func:`normalize_question`。
    - 其它后缀：按 JSONL 逐行读取，每行须包含 ``field``。
    """
    parquet_input = path.suffix.lower() in _PARQUET_SUFFIXES
    logger.info(
        "[gen] load_gsm8k path=%s field=%s format=%s",
        path, field, "parquet" if parquet_input else "jsonl",
    )
    if parquet_input:
        items: Iterable[Any] = _parquet_field_values(path, field)
        kind = "row"
    else:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except OSError as exc:
            raise ScenarioValidationError(f"cannot read corpus {path}: {exc}") from exc
        logger.info("[gen] load_gsm8k lines=%d", len(lines))
        items = lines
        kind = "line"
    records: list[GSMRecord] = []
    try:
        for index, item in enumerate(items):
            try:
                value = item if parquet_input else json.loads(item)[field]
                question = normalize_question(value)
            except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
                raise ScenarioValidationError(
                    f"{path.name} {kind} {index} is invalid: {exc}"
                ) from exc
            if not question:
                raise ScenarioValidationError(
                    f"{path.name} {kind} {index} has empty {field}"
                )
            digest = hashlib.sha256(question.encode("utf-8")).hexdigest()
            records.append(GSMRecord(index, question, digest))
    except ScenarioValidationError:
        raise
    except Exception as exc:
        if parquet_input:
            raise ScenarioValidationError(
                f"cannot read parquet corpus {path}: {exc}"
            ) from exc
        raise
    if not records:
        raise ScenarioValidationError("corpus is empty")
    logger.info(
        "[gen] load_gsm8k records=%d first_index=%d first_sha256=%s",
        len(records), records[0].line_index, records[0].question_sha256,
    )
    return records


def select_gsm8k(records: Sequence[GSMRecord], config: dict[str, Any], count: int, seed: int) -> list[GSMRecord]:
    """按 selection 配置（random/indices/question_sha256/mixed）选出 count 条语料。"""
    logger.info("[gen] select_gsm8k mode=%s config_keys=%s count=%d seed=%d", config["mode"], sorted(config), count, seed)
    mode = config["mode"]
    by_index = {item.line_index: item for item in records}
    by_hash: dict[str, list[GSMRecord]] = {}
    for item in records:
        by_hash.setdefault(item.question_sha256, []).append(item)
    if mode == "random":
        rng = random.Random(seed)
        selected: list[GSMRecord] = []
        while len(selected) < count:
            cycle = list(records)
            rng.shuffle(cycle)
            selected.extend(cycle)
        result = selected[:count]
        logger.info(
            "[gen] select_gsm8k mode=random selected=%d line_index_preview=%s (first 5)",
            len(result), [item.line_index for item in result[:5]],
        )
        return result
    values = config.get("values")
    if values is None:
        values = config.get("indices" if mode == "indices" else "question_sha256", [])
    logger.info("[gen] select_gsm8k value_count=%d value_preview=%s (first 5)", len(values), values[:5])
    if mode == "indices":
        try:
            selected = [by_index[int(value)] for value in values]
        except (KeyError, ValueError, TypeError) as exc:
            raise ScenarioValidationError(f"specified GSM8K index does not exist: {exc}") from exc
    elif mode == "question_sha256":
        selected = []
        for value in values:
            matches = by_hash.get(str(value), [])
            if len(matches) != 1:
                raise ScenarioValidationError(f"GSM8K hash must resolve uniquely: {value}")
            selected.append(matches[0])
    else:
        # mixed 模式：合并 indices 与 question_sha256 两部分的选择结果。
        selected = []
        index_values = config.get("indices", [])
        hash_values = config.get("question_sha256", [])
        if index_values:
            selected.extend(select_gsm8k(records, {"mode": "indices", "values": index_values}, len(index_values), seed))
        if hash_values:
            selected.extend(select_gsm8k(records, {"mode": "question_sha256", "values": hash_values}, len(hash_values), seed))
    if not selected:
        raise ScenarioValidationError("specified GSM8K selection is empty")
    # 不足 count 时循环复用已选中的记录。
    result = [selected[i % len(selected)] for i in range(count)]
    logger.info(
        "[gen] select_gsm8k selected=%d line_index_preview=%s (first 5)",
        len(result), [item.line_index for item in result[:5]],
    )
    return result


def _csv_values(path: str, aliases: Sequence[str]) -> list[int]:
    """从 CSV 读取指定别名列的整数值（用于显式长度配置）。"""
    logger.info("[gen] _csv_values path=%s aliases=%s", path, list(aliases))
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    fieldnames = rows[0].keys() if rows else []
    column = next((name for name in aliases if name in fieldnames), None)
    if column is None:
        raise ScenarioValidationError(f"CSV requires one of columns {list(aliases)}")
    values = [int(row[column]) for row in rows]
    if not values or any(value < 1 for value in values):
        raise ScenarioValidationError(f"CSV column {column} must contain positive integers")
    logger.info("[gen] _csv_values rows=%d column=%s value_preview=%s (first 5)", len(rows), column, values[:5])
    return values


def _log_lengths(label: str, values: list[int]) -> list[int]:
    """带日志返回长度序列（供各生成函数复用）。"""
    logger.info(
        "[gen] %s count=%d min=%d max=%d mean=%.2f value_preview=%s (first 5)",
        label, len(values), min(values), max(values), sum(values) / len(values), values[:5],
    )
    return values


def build_input_lengths(config: dict[str, Any], count: int, seed: int) -> list[int]:
    """按输入长度配置生成 count 条请求的输入长度序列。"""
    mode = config["mode"]
    logger.info("[gen] build_input_lengths mode=%s config_keys=%s count=%d seed=%d", mode, sorted(config), count, seed)
    if mode == "fixed":
        return _log_lengths("build_input_lengths", [int(config["value"])] * count)
    if mode == "explicit":
        values = [int(value) for value in config["values"]]
        if len(values) != count:
            raise ScenarioValidationError("explicit input length count must equal requests.count")
        return _log_lengths("build_input_lengths", values)
    if mode == "csv":
        values = _csv_values(config["path"], ("input_prompt_tokens", "content_tokens", "input_tokens"))
        if len(values) != count:
            raise ScenarioValidationError("input CSV row count must equal requests.count")
        return _log_lengths("build_input_lengths", values)
    if mode == "range":
        rng = random.Random(seed)
        return _log_lengths("build_input_lengths", [rng.randint(int(item["min"]), int(item["max"])) for item in config["ranges"] for _ in range(int(item["count"]))])
    return _truncated_normal_values(config, count, seed, "build_input_lengths")


def _truncated_normal_values(config: dict[str, Any], count: int, seed: int, label: str = "_truncated_normal_values") -> list[int]:
    """从截断正态分布采样 count 个整数值（min<=x<=max），失败时抛校验错误。"""
    logger.info("[gen] %s config=%s count=%d seed=%d", label, config, count, seed)
    low, high = int(config["min"]), int(config["max"])
    if low == high:
        return _log_lengths(label, [low] * count)
    mean = float(config.get("mean", (low + high) / 2))
    std = float(config.get("std", max(1.0, (high - low) / 4)))
    logger.info("[gen] %s low=%d high=%d mean=%.2f std=%.2f", label, low, high, mean, std)
    rng = random.Random(seed)
    values: list[int] = []
    attempts = 0
    while len(values) < count and attempts < max(1000, count * 100):
        value = int(round(rng.gauss(mean, std)))
        if low <= value <= high:
            values.append(value)
        attempts += 1
    if len(values) != count:
        raise ScenarioValidationError("truncated_normal could not produce enough values")
    logger.info("[gen] %s attempts=%d produced=%d", label, attempts, len(values))
    return _log_lengths(label, values)


def build_output_lengths(config: dict[str, Any], count: int, seed: int) -> list[int]:
    """按输出长度配置生成 count 条请求的输出（max_tokens）长度序列。"""
    mode = config["mode"]
    logger.info("[gen] build_output_lengths mode=%s config=%s count=%d seed=%d", mode, config, count, seed)
    if mode == "fixed":
        return _log_lengths("build_output_lengths", [int(config["value"])] * count)
    if mode == "csv":
        values = _csv_values(config["path"], ("output_tokens",))
        if len(values) != count:
            raise ScenarioValidationError("output CSV row count must equal requests.count")
        return _log_lengths("build_output_lengths", values)
    low, high = int(config["min"]), int(config["max"])
    rng = random.Random(seed)
    if mode == "uniform":
        return _log_lengths("build_output_lengths", [rng.randint(low, high) for _ in range(count)])
    return _truncated_normal_values(config, count, seed, "build_output_lengths")


def assign_groups(count: int, config: dict[str, Any], seed: int) -> list[str]:
    """按权重把 count 条请求分配到各 Prefix Group，返回每条请求的 group_id。

    支持 uniform / zipf / weights 三种分配模式；用 Largest Remainder 法
    把配额小数部分均摊到各分组，保证总数恰为 count。
    """
    logger.info("[gen] assign_groups count=%d group_count=%d assignment=%s seed=%d", count, config["count"], config["assignment"], seed)
    group_count = int(config["count"])
    assignment = config["assignment"]
    mode = assignment["mode"]
    if mode == "uniform":
        weights = [1.0] * group_count
    elif mode == "zipf":
        exponent = float(assignment.get("exponent", 1.0))
        if exponent <= 0:
            raise ScenarioValidationError("zipf exponent must be positive")
        weights = [1 / ((index + 1) ** exponent) for index in range(group_count)]
    else:
        weights = [float(value) for value in assignment.get("weights", [])]
        if len(weights) != group_count or any(value < 0 for value in weights) or sum(weights) <= 0:
            raise ScenarioValidationError("explicit group weights must match group count and sum positive")
    logger.info("[gen] assign_groups group_count=%d mode=%s weights=%s", group_count, mode, weights)
    total = sum(weights)
    quotas = [count * value / total for value in weights]
    allocations = [math.floor(value) for value in quotas]
    remaining = count - sum(allocations)
    logger.info("[gen] assign_groups quotas=%s allocations=%s remaining=%d", quotas, allocations, remaining)
    # 按小数余量从大到小把剩余配额依次补齐到各分组。
    order = sorted(range(group_count), key=lambda index: (-(quotas[index] - allocations[index]), index))
    for index in order[:remaining]:
        allocations[index] += 1
    groups = [f"group-{index}" for index, amount in enumerate(allocations) for _ in range(amount)]
    if mode == "zipf":
        # zipf 模式下打乱顺序，避免长尾集中在头部。
        random.Random(seed).shuffle(groups)
    logger.info(
        "[gen] assign_groups distribution=%s group_preview=%s (first 5)",
        dict(Counter(groups)), groups[:5],
    )
    return groups


def order_indices(group_ids: Sequence[str], strategy: str, seed: int, input_lengths: Sequence[int] | None = None) -> list[int]:
    """生成请求的发送顺序排列，控制 Prefix Cache 命中特性。

    策略：sequential（原序）/ global_shuffle（全局乱序）/ within_group_shuffle
    （组内乱序）/ interleave（组间交错）/ input_len_asc（组内按输入长度升序）。
    """
    logger.info("[gen] order_indices count=%d strategy=%s seed=%d input_lengths_provided=%s", len(group_ids), strategy, seed, input_lengths is not None)
    indices = list(range(len(group_ids)))
    rng = random.Random(seed)
    if strategy == "sequential":
        logger.info("[gen] order_indices strategy=sequential result_preview=%s (first 5)", indices[:5])
        return indices
    if strategy == "global_shuffle":
        rng.shuffle(indices)
        logger.info("[gen] order_indices strategy=global_shuffle result_preview=%s (first 5)", indices[:5])
        return indices
    # 按分组把请求装进桶，再按策略重排桶内顺序。
    buckets: dict[str, list[int]] = {}
    for index, group in enumerate(group_ids):
        buckets.setdefault(group, []).append(index)
    logger.info("[gen] order_indices buckets=%s", {group: len(members) for group, members in buckets.items()})
    if strategy == "input_len_asc":
        if input_lengths is None or len(input_lengths) != len(group_ids):
            raise ScenarioValidationError("input_len_asc requires one input length per request")
        for group in buckets:
            buckets[group].sort(key=lambda index: (int(input_lengths[index]), index))
    if strategy == "within_group_shuffle":
        result: list[int] = []
        for group in sorted(buckets):
            rng.shuffle(buckets[group])
            result.extend(buckets[group])
        logger.info("[gen] order_indices strategy=within_group_shuffle result_preview=%s (first 5)", result[:5])
        return result
    # interleave：用 zip_longest 把各组的请求轮流取出，实现交错。
    result = []
    for row in itertools.zip_longest(*(buckets[group] for group in sorted(buckets))):
        result.extend(index for index in row if index is not None)
    logger.info("[gen] order_indices strategy=interleave result_preview=%s (first 5)", result[:5])
    return result


def assign_cold_routes(group_ids: Sequence[str], dp_size: int, explicit: Sequence[int] | None = None) -> tuple[list[int], list[int]]:
    """cold 模式：为每条请求分派 DP rank 与 lane 序号。

    默认按组内出现次序轮转到各 DP 卡（group_round_robin）；显式 routes 可覆盖。
    lane 序列用于让同一 (group, rank) 上的请求按序发送。
    """
    logger.info("[gen] assign_cold_routes count=%d dp_size=%d explicit_preview=%s (first 5)", len(group_ids), dp_size, explicit[:5] if explicit is not None else None)
    if explicit is not None:
        if len(explicit) != len(group_ids) or any(rank < 0 or rank >= dp_size for rank in explicit):
            raise ScenarioValidationError("explicit DP routes are invalid")
        ranks = list(explicit)
    else:
        # 每个组内第 k 条请求路由到 rank = k % dp_size。
        seen: dict[str, int] = {}
        ranks = []
        for group in group_ids:
            occurrence = seen.get(group, 0)
            ranks.append(occurrence % dp_size)
            seen[group] = occurrence + 1
    lane_seen: dict[tuple[str, int], int] = {}
    lane_sequences = []
    for group, rank in zip(group_ids, ranks):
        lane = (group, rank)
        lane_sequences.append(lane_seen.get(lane, 0))
        lane_seen[lane] = lane_sequences[-1] + 1
    logger.info(
        "[gen] assign_cold_routes lanes=%d rank_preview=%s lane_sequence_preview=%s (first 5)",
        len(set(zip(group_ids, ranks))), ranks[:5], lane_sequences[:5],
    )
    return ranks, lane_sequences


def simulate_theory(plans: Sequence[RequestPlan], mode: str, warmup_watermarks: dict[str, int] | None = None, verbose: bool = True) -> TheorySummary:
    """按缓存水位模拟理论命中率。

    对每条请求维护其缓存键（组 或 组×rank）的水位；命中 = min(共享前缀, 既有水位)，
    随后水位提升到该请求的共享前缀长度。最终汇总全局/分组/DP 的命中统计。
    """
    if verbose:
        logger.info("[gen] simulate_theory plans=%d mode=%s warmup_watermarks=%s", len(plans), mode, warmup_watermarks)
    watermarks: dict[object, int] = {}
    if mode == "warmup":
        for group, level in (warmup_watermarks or {}).items():
            watermarks[group] = level
    rows: list[RequestPlan] = []
    group_totals: dict[str, list[int]] = {}
    dp_totals: dict[int, list[int]] = {}
    for plan in plans:
        key: object = plan.group_id if mode == "warmup" else (plan.group_id, plan.dp_rank or 0)
        before = watermarks.get(key, 0)
        hit = min(plan.shared_prefix_tokens, before)
        after = max(before, plan.shared_prefix_tokens)
        watermarks[key] = after
        row = replace(plan, watermark_before=before, theoretical_hit_tokens=hit, watermark_after=after)
        rows.append(row)
        if verbose:
            logger.info("[gen] simulate_theory request_id=%s key=%s watermark_before=%d hit=%d watermark_after=%d", plan.request_id, key, before, hit, after)
        group_totals.setdefault(plan.group_id, [0, 0])
        group_totals[plan.group_id][0] += plan.actual_input_tokens
        group_totals[plan.group_id][1] += hit
        if plan.dp_rank is not None:
            dp_totals.setdefault(plan.dp_rank, [0, 0])
            dp_totals[plan.dp_rank][0] += plan.actual_input_tokens
            dp_totals[plan.dp_rank][1] += hit
    total_input = sum(row.actual_input_tokens for row in rows)
    total_hit = sum(row.theoretical_hit_tokens for row in rows)
    global_rate = total_hit / total_input if total_input else 0.0
    stats = lambda values: {"input_tokens": values[0], "hit_tokens": values[1], "hit_rate": values[1] / values[0] if values[0] else 0.0}
    group_stats = {key: stats(value) for key, value in group_totals.items()}
    dp_stats = {key: stats(value) for key, value in dp_totals.items()}
    if verbose:
        logger.info(
            "[gen] simulate_theory total_input_tokens=%d total_hit_tokens=%d "
            "global_hit_rate=%.4f group_stats=%s dp_stats=%s",
            total_input, total_hit, global_rate, group_stats, dp_stats,
        )
    return TheorySummary(tuple(rows), total_input, total_hit, global_rate, group_stats, dp_stats)


def _plans_for_prefixes(input_lengths: Sequence[int], output_lengths: Sequence[int], group_ids: Sequence[str], ranks: Sequence[int | None], lane_sequences: Sequence[int | None], prefixes: Sequence[int]) -> list[RequestPlan]:
    """按给定的一组共享前缀长度构造临时 RequestPlan 列表（供求解器打分用）。"""
    occurrences: dict[str, int] = {}
    plans = []
    for index, (length, out_len, group, rank, lane_seq, prefix) in enumerate(zip(input_lengths, output_lengths, group_ids, ranks, lane_sequences, prefixes)):
        occurrence = occurrences.get(group, 0)
        occurrences[group] = occurrence + 1
        plans.append(RequestPlan(f"request-{index:08d}", index, group, occurrence, rank, lane_seq, length, length, out_len, prefix, 0, length - prefix))
    return plans


def _balanced_warmup_prefixes(
    input_lengths: Sequence[int],
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
) -> list[int]:
    """Distribute warmup hits along the request stream instead of front-loading them."""
    total_input = sum(input_lengths)
    suffix_capacity = [0] * (len(caps) + 1)
    for index in range(len(caps) - 1, -1, -1):
        suffix_capacity[index] = suffix_capacity[index + 1] + caps[index]
    prefixes: list[int] = []
    cumulative_input = 0
    cumulative_units = 0
    for index, (length, cap) in enumerate(zip(input_lengths, caps)):
        cumulative_input += length
        # Track the final effective rate at every prefix.  The lower bound keeps
        # enough work in the current request to ensure the exact final total is
        # still reachable after respecting all remaining request capacities.
        ideal_units = int(desired_hit_units * cumulative_input / total_input + 0.5) if total_input else 0
        minimum_units = max(cumulative_units, desired_hit_units - suffix_capacity[index + 1])
        maximum_units = min(desired_hit_units, cumulative_units + cap)
        next_units = min(max(ideal_units, minimum_units), maximum_units)
        prefixes.append((next_units - cumulative_units) * block_size)
        cumulative_units = next_units
    if cumulative_units != desired_hit_units:
        return []
    return prefixes


def _cold_beam_lane_layout(
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
) -> tuple[list[int], list[tuple[int, ...]], int]:
    """Map requests to independent ``(group, rank)`` beam-search lanes."""
    lane_index: dict[tuple[str, int], int] = {}
    request_lanes: list[int] = []
    for group, rank in zip(group_ids, ranks):
        key = (group, int(rank or 0))
        if key not in lane_index:
            lane_index[key] = len(lane_index)
        request_lanes.append(lane_index[key])
    lane_requests = [
        tuple(index for index, request_lane in enumerate(request_lanes) if request_lane == lane)
        for lane in range(len(lane_index))
    ]
    return request_lanes, lane_requests, len(lane_index)


class _ColdFutureCapacity:
    """Cached upper bound for the remaining cold-lane hit capacity."""

    def __init__(self, caps: Sequence[int], lane_requests: Sequence[Sequence[int]]) -> None:
        caps_snapshot = tuple(caps)
        lane_requests_snapshot = tuple(tuple(indices) for indices in lane_requests)

        # Keep the LRU wrapper on this solver instance.  Decorating the module-
        # level method directly makes the shared function cache retain ``self``
        # and, transitively, every scenario's caps/lane request collections.
        @lru_cache(maxsize=65_536)
        def lane_units(start: int, lane: int, watermark: int) -> int:
            future_hits = 0
            future_watermark = watermark
            for index in lane_requests_snapshot[lane]:
                if index < start:
                    continue
                cap = caps_snapshot[index]
                future_hits += min(cap, future_watermark)
                future_watermark = max(future_watermark, cap)
            return future_hits

        self._lane_units = lane_units

    def lane_units(self, start: int, lane: int, watermark: int) -> int:
        return self._lane_units(start, lane, watermark)

    def total_units(self, start: int, watermarks: tuple[int, ...]) -> int:
        return sum(
            self.lane_units(start, lane, watermark)
            for lane, watermark in enumerate(watermarks)
        )


def _advance_cold_beam(
    states: _ColdStates,
    index: int,
    cap: int,
    lane: int,
    cumulative_input: int,
    previous_input: int,
    desired_hit_units: int,
    block_size: int,
    target_rate: float,
    future_capacity: _ColdFutureCapacity,
) -> _ColdStates:
    """Expand one request across every retained cold beam state."""
    next_states: _ColdStates = {}
    for (watermarks, hit_units), (objective, prefixes, lane_hits) in states.items():
        watermark = watermarks[lane]
        previous_rate = lane_hits[lane] * block_size / previous_input if previous_input else 0.0
        for prefix_units in range(cap + 1):
            added_units = min(prefix_units, watermark)
            next_hit_units = hit_units + added_units
            if next_hit_units > desired_hit_units:
                continue
            next_watermarks_list = list(watermarks)
            next_watermarks_list[lane] = max(watermark, prefix_units)
            next_watermarks = tuple(next_watermarks_list)
            if next_hit_units + future_capacity.total_units(index + 1, next_watermarks) < desired_hit_units:
                continue

            next_lane_hits = list(lane_hits)
            next_lane_hits[lane] += added_units
            current_rate = next_lane_hits[lane] * block_size / cumulative_input if cumulative_input else 0.0
            overshoot = max(0.0, current_rate - target_rate)
            next_objective = (
                max(objective[0], overshoot),
                objective[1] + overshoot,
                objective[2] + max(0.0, previous_rate - current_rate),
                objective[3] + abs(current_rate - target_rate),
            )
            state_key = (next_watermarks, next_hit_units)
            next_value = (next_objective, prefixes + (prefix_units,), tuple(next_lane_hits))
            previous = next_states.get(state_key)
            if previous is None or next_value < previous:
                next_states[state_key] = next_value
    return next_states


def _prune_cold_beam(states: _ColdStates, beam_width: int) -> _ColdStates:
    """Retain the best deterministic cold-search states."""
    if len(states) <= beam_width:
        return states
    ranked = sorted(
        states.items(),
        key=lambda item: (item[1][0], -sum(item[0][0]), item[1][1]),
    )[:beam_width]
    return dict(ranked)


def _target_convergent_cold_prefixes(
    input_lengths: Sequence[int],
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
    beam_width: int = _COLD_BEAM_WIDTH,
) -> list[int] | None:
    """Find an exact cold schedule with low cumulative-rate overshoot.

    States retain independent watermarks for every ``(group, rank)`` lane.
    The lexicographic objective first minimizes per-lane peak/total overshoot
    above the final effective target, then per-lane rate declines and distance
    from the target. Final hit tokens remain an exact hard constraint. Lane hit
    totals travel with the retained path; feasibility keys and beam width stay
    unchanged to avoid expanding the candidate space for these diagnostics.
    """
    request_lanes, lane_requests, lane_count = _cold_beam_lane_layout(group_ids, ranks)
    total_input = sum(input_lengths)
    target_rate = desired_hit_units * block_size / total_input if total_input else 0.0
    future_capacity = _ColdFutureCapacity(caps, lane_requests)
    initial_watermarks = (0,) * lane_count
    states: _ColdStates = {(initial_watermarks, 0): ((0.0, 0.0, 0.0, 0.0), (), (0,) * lane_count)}
    lane_inputs = [0] * lane_count

    for index, cap in enumerate(caps):
        lane = request_lanes[index]
        previous_input = lane_inputs[lane]
        lane_inputs[lane] += input_lengths[index]
        next_states = _advance_cold_beam(
            states, index, cap, lane, lane_inputs[lane],
            previous_input, desired_hit_units,
            block_size, target_rate, future_capacity,
        )
        if not next_states:
            return None
        states = _prune_cold_beam(next_states, beam_width)

    exact = [value for (_, hit_units), value in states.items() if hit_units == desired_hit_units]
    if not exact:
        return None
    _, chosen_units, _ = min(exact)
    return [units * block_size for units in chosen_units]


def _waterfill_capped_units(
    total_units: int,
    weights: Sequence[int],
    capacities: Sequence[int],
) -> tuple[list[float], list[int]]:
    """Return continuous water-fill values and their floored integers."""
    positive_weights = [max(1, weight) for weight in weights]
    low = 0.0
    high = 1.0
    while sum(min(capacity, high * weight) for weight, capacity in zip(positive_weights, capacities)) < total_units:
        high *= 2.0
    for _ in range(80):
        middle = (low + high) / 2.0
        allocated = sum(
            min(capacity, middle * weight)
            for weight, capacity in zip(positive_weights, capacities)
        )
        if allocated < total_units:
            low = middle
        else:
            high = middle

    real_values = [
        min(float(capacity), high * weight)
        for weight, capacity in zip(positive_weights, capacities)
    ]
    values = [min(capacity, int(math.floor(value + 1e-12))) for value, capacity in zip(real_values, capacities)]
    return real_values, values


def _place_capped_remainder(
    values: list[int],
    real_values: Sequence[float],
    capacities: Sequence[int],
    remaining: int,
    monotonic: bool,
) -> bool:
    """Place residual units by largest remainder under capacity constraints."""
    order = sorted(
        range(len(values)),
        key=lambda index: (real_values[index] - values[index], index),
        reverse=True,
    )
    while remaining:
        progressed = False
        for index in order:
            if values[index] >= capacities[index]:
                continue
            if monotonic and index + 1 < len(values) and values[index] + 1 > values[index + 1]:
                continue
            values[index] += 1
            remaining -= 1
            progressed = True
            if not remaining:
                break
        if not progressed:
            return False
    return True


def _capped_proportional_units(
    total_units: int,
    weights: Sequence[int],
    capacities: Sequence[int],
    *,
    monotonic: bool = False,
) -> list[int] | None:
    """Allocate integer units proportionally without exceeding capacities.

    A continuous water-fill is rounded down first; the remaining fewer-than-N
    units are placed by largest remainder.  ``monotonic`` additionally keeps
    the allocation non-decreasing, which lets a cold lane's hit sequence map
    directly to cache watermarks.
    """
    if total_units < 0 or total_units > sum(capacities):
        return None
    if not capacities:
        return [] if total_units == 0 else None
    if total_units == 0:
        return [0] * len(capacities)
    if any(weight < 0 for weight in weights) or any(capacity < 0 for capacity in capacities):
        return None

    real_values, values = _waterfill_capped_units(total_units, weights, capacities)
    if not _place_capped_remainder(
        values, real_values, capacities, total_units - sum(values), monotonic,
    ):
        return None
    if monotonic and any(later < earlier for earlier, later in zip(values, values[1:])):
        return None
    return values


def _cold_lane_layout(
    input_lengths: Sequence[int],
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    caps: Sequence[int],
) -> tuple[_ColdLaneLayout | None, str | None]:
    """Collect monotonic lane metadata required by the scalable solver."""
    lane_indices: dict[tuple[str, int], list[int]] = {}
    for index, (group, rank) in enumerate(zip(group_ids, ranks)):
        lane_indices.setdefault((group, int(rank or 0)), []).append(index)

    lane_keys = list(lane_indices)
    lane_capacities: list[int] = []
    lane_weights: list[int] = []
    lane_uppers: dict[tuple[str, int], list[int]] = {}
    for key in lane_keys:
        indices = lane_indices[key]
        lane_caps = [caps[index] for index in indices]
        lane_lengths = [input_lengths[index] for index in indices]
        if any(later < earlier for earlier, later in zip(lane_caps, lane_caps[1:])):
            return None, (
                f"scalable lane {key[0]}/dp-{key[1]} has non-monotonic "
                "prefix capacities"
            )
        uppers = [0] + lane_caps[:-1]
        lane_uppers[key] = uppers
        lane_capacities.append(sum(uppers))
        lane_weights.append(sum(lane_lengths))
    return (
        lane_indices, lane_keys, lane_capacities, lane_weights, lane_uppers,
    ), None


def _allocate_cold_hit_units(
    input_lengths: Sequence[int],
    caps: Sequence[int],
    desired_hit_units: int,
    lane_indices: dict[tuple[str, int], list[int]],
    lane_keys: Sequence[tuple[str, int]],
    lane_capacities: Sequence[int],
    lane_weights: Sequence[int],
    lane_uppers: dict[tuple[str, int], list[int]],
) -> list[int] | None:
    """Allocate an exact monotonic hit sequence across independent lanes."""

    lane_targets = _capped_proportional_units(
        desired_hit_units,
        lane_weights,
        lane_capacities,
    )
    if lane_targets is None:
        return None

    hit_units = [0] * len(caps)
    for key, lane_target in zip(lane_keys, lane_targets):
        indices = lane_indices[key]
        uppers = lane_uppers[key]
        lane_hits = _capped_proportional_units(
            lane_target,
            [input_lengths[index] for index in indices],
            uppers,
            monotonic=True,
        )
        if lane_hits is None:
            return None
        for index, units in zip(indices, lane_hits):
            hit_units[index] = units
    return hit_units


def _cold_prefixes_from_hits(
    hit_units: Sequence[int],
    caps: Sequence[int],
    lane_indices: dict[tuple[str, int], list[int]],
    desired_hit_units: int,
    block_size: int,
) -> list[int] | None:
    """Materialize prefixes that make the cold simulator reproduce hits."""

    prefixes = [0] * len(caps)
    for indices in lane_indices.values():
        for position, index in enumerate(indices):
            source = position + 1 if position + 1 < len(indices) else position
            prefixes[index] = hit_units[indices[source]] * block_size
    if sum(hit_units) != desired_hit_units:
        return None
    if any(prefix > cap * block_size for prefix, cap in zip(prefixes, caps)):
        return None
    return prefixes


def _scalable_cold_prefixes(
    input_lengths: Sequence[int],
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
) -> tuple[list[int] | None, str | None]:
    """Construct a smooth exact cold schedule in near-linear time.

    For a lane with non-decreasing prefix capacities, choose a non-decreasing
    hit sequence ``h``.  Setting request ``i``'s prefix to ``h[i + 1]`` (and
    the last request to ``h[-1]``) makes the cold-cache simulator produce
    exactly ``h``: the previous request grows the watermark needed by the next
    one.  This avoids enumerating every prefix length for every beam state.
    """
    layout, reason = _cold_lane_layout(input_lengths, group_ids, ranks, caps)
    if layout is None:
        return None, reason
    lane_indices, lane_keys, lane_capacities, lane_weights, lane_uppers = layout
    hit_units = _allocate_cold_hit_units(
        input_lengths, caps, desired_hit_units, lane_indices, lane_keys,
        lane_capacities, lane_weights, lane_uppers,
    )
    if hit_units is None:
        return None, "scalable lane allocation could not satisfy the exact monotonic target"
    prefixes = _cold_prefixes_from_hits(
        hit_units, caps, lane_indices, desired_hit_units, block_size,
    )
    if prefixes is None:
        return None, "scalable lane watermarks could not reproduce the exact target within capacity"
    return prefixes, None


def _theory_for_prefixes(
    input_lengths: Sequence[int],
    output_lengths: Sequence[int],
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    lane_sequences: Sequence[int | None],
    prefixes: Sequence[int],
    mode: str,
) -> TheorySummary:
    """Simulate one candidate prefix schedule with the production model."""
    plans = _plans_for_prefixes(
        input_lengths, output_lengths, group_ids, ranks, lane_sequences, prefixes,
    )
    warm = None
    if mode == "warmup":
        warm = {
            group: max(
                (prefix for prefix, current in zip(prefixes, group_ids) if current == group),
                default=0,
            )
            for group in set(group_ids)
        }
    return simulate_theory(plans, mode, warm, verbose=False)


def _nearest_reachable_hit_units(
    target_tokens: int,
    max_hit: int,
    block_size: int,
) -> int:
    """Select the block-aligned reachable hit total nearest the target."""
    max_hit_units = max_hit // block_size
    lower_units = max(0, min(max_hit_units, target_tokens // block_size))
    upper_units = max(0, min(max_hit_units, lower_units + 1))
    return min(
        {lower_units, upper_units, 0, max_hit_units},
        key=lambda units: (abs(units * block_size - target_tokens), units),
    )


def _target_prefix_schedule(
    input_lengths: Sequence[int],
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
    mode: str,
) -> tuple[list[int] | None, str, str | None]:
    """Choose the smooth solver appropriate for mode and problem size."""
    if not desired_hit_units:
        return [0] * len(caps), "target_convergent", None
    if mode == "warmup":
        warmup_prefixes = _balanced_warmup_prefixes(
            input_lengths, caps, desired_hit_units, block_size,
        )
        reason = None if warmup_prefixes else (
            "balanced warmup allocation could not reproduce the exact target"
        )
        return warmup_prefixes, "target_convergent", reason

    candidate_count = sum(cap + 1 for cap in caps)
    estimated_transitions = _COLD_BEAM_WIDTH * candidate_count
    beam_reason = None
    if estimated_transitions <= _COLD_BEAM_TRANSITION_LIMIT:
        beam_prefixes = _target_convergent_cold_prefixes(
            input_lengths, group_ids, ranks, caps,
            desired_hit_units, block_size, _COLD_BEAM_WIDTH,
        )
        if beam_prefixes is not None:
            return beam_prefixes, "target_convergent", None
        beam_reason = "bounded beam search exhausted before retaining an exact target path"

    scalable_prefixes, reason = _scalable_cold_prefixes(
        input_lengths, group_ids, ranks, caps,
        desired_hit_units, block_size,
    )
    if scalable_prefixes is not None:
        reason = None
    elif beam_reason:
        reason = f"{beam_reason}; {reason}"
    logger.info(
        "[gen] solve_prefix_lengths scalable cold path transitions=%d limit=%d "
        "beam_width=%d selected=%s fallback_reason=%s",
        estimated_transitions, _COLD_BEAM_TRANSITION_LIMIT,
        _COLD_BEAM_WIDTH, scalable_prefixes is not None, reason,
    )
    strategy = "scalable_lane_convergent" if scalable_prefixes is not None else "target_convergent"
    return scalable_prefixes, strategy, reason


def _warmup_fallback_prefixes(
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
) -> tuple[list[int], int]:
    """Build the legacy exact warmup allocation and return unconsumed units."""
    prefixes = [0] * len(caps)
    remaining_units = desired_hit_units
    for index, cap in enumerate(caps):
        assigned = min(cap, remaining_units)
        prefixes[index] = assigned * block_size
        remaining_units -= assigned
    return prefixes, remaining_units


def _cold_fallback_prefixes(
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
) -> tuple[list[int], int]:
    """Build the legacy exact cold allocation and return unconsumed units."""
    prefixes = [0] * len(caps)
    remaining_units = desired_hit_units
    lanes: dict[tuple[str, int], list[int]] = {}
    for index, (group, rank) in enumerate(zip(group_ids, ranks)):
        lanes.setdefault((group, int(rank or 0)), []).append(index)

    for lane_indices in lanes.values():
        anchor = max(lane_indices, key=lambda index: (caps[index], -index))
        lane_capacity = sum(caps[index] for index in lane_indices if index != anchor)
        lane_units = min(lane_capacity, remaining_units)
        lane_remaining = lane_units
        for index in lane_indices:
            if index == anchor:
                continue
            assigned = min(caps[index], lane_remaining)
            prefixes[index] = assigned * block_size
            lane_remaining -= assigned
        if lane_remaining:
            raise ArtifactValidationError("cold Prefix Cache lane construction did not consume its target")
        prefixes[anchor] = max(
            (prefixes[index] for index in lane_indices if index != anchor),
            default=0,
        )
        remaining_units -= lane_units
    return prefixes, remaining_units


def _exact_fallback_prefixes(
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    caps: Sequence[int],
    desired_hit_units: int,
    block_size: int,
    mode: str,
) -> list[int]:
    """Construct an exact legacy schedule when a smooth solver has no path."""
    if mode == "warmup":
        prefixes, remaining_units = _warmup_fallback_prefixes(
            caps, desired_hit_units, block_size,
        )
    else:
        prefixes, remaining_units = _cold_fallback_prefixes(
            group_ids, ranks, caps, desired_hit_units, block_size,
        )
    if remaining_units:
        raise ArtifactValidationError("Prefix Cache solver could not construct the selected reachable target")
    return prefixes


def _rate_trajectory_issues(label: str, rows: Sequence[RequestPlan], block_size: int = 0) -> list[str]:
    """Ignore one-block rounding noise, but detect sustained or larger drift.

    Compare each rate to the preceding peak, rather than just its neighbour,
    so repeated sub-block declines cannot hide a substantial overall decline.
    The tolerance uses the cumulative input at each point; a final-denominator
    tolerance would incorrectly reject normal rounding in early requests.
    """
    cumulative_input = 0
    cumulative_hit = 0
    peak_lower_rate = 0.0
    declined = False
    overshot = False
    total_input = sum(row.actual_input_tokens for row in rows)
    final_rate = sum(row.theoretical_hit_tokens for row in rows) / total_input if total_input else 0.0
    for row in rows:
        cumulative_input += row.actual_input_tokens
        cumulative_hit += row.theoretical_hit_tokens
        rate = cumulative_hit / cumulative_input if cumulative_input else 0.0
        tolerance = max(1e-12, block_size / cumulative_input) if cumulative_input else 1e-12
        declined |= rate + tolerance + 1e-12 < peak_lower_rate
        overshot |= rate > final_rate + tolerance + 1e-12
        peak_lower_rate = max(peak_lower_rate, rate - tolerance)

    issues: list[str] = []
    if declined:
        issues.append(f"{label} cumulative hit rate is not monotonic")
    if overshot:
        issues.append(f"{label} cumulative hit rate overshoots its final rate")
    return issues


def _prefix_trajectory_issues(
    rows: Sequence[RequestPlan],
    mode: str,
    block_size: int = 0,
) -> list[str]:
    """Collect trajectory diagnostics at the cache-sharing scope.

    Warmup requests share one pre-established global schedule.  Cold requests
    instead build independent ``(group, dp_rank)`` watermarks; the first request
    in every lane must miss, so interleaving lanes can legitimately lower the
    global cumulative rate even when every lane is smooth.
    """
    if mode != "cold":
        return _rate_trajectory_issues("global", rows, block_size)

    issues: list[str] = []
    lane_rows: dict[tuple[str, int], list[RequestPlan]] = {}
    for row in rows:
        lane_rows.setdefault((row.group_id, int(row.dp_rank or 0)), []).append(row)
    for lane, current_rows in lane_rows.items():
        issues.extend(_rate_trajectory_issues(f"lane {lane[0]}/dp-{lane[1]}", current_rows, block_size))
    return issues


def _target_adjustment_reason(
    target_tokens: int,
    zero_hit: int,
    max_hit: int,
    adjusted: bool,
) -> str | None:
    """Explain why the selected block-aligned target differs from the request."""
    if target_tokens > max_hit:
        return "target exceeds maximum reachable hit rate"
    if target_tokens < zero_hit:
        return "target is below minimum reachable hit rate"
    if adjusted:
        return "block alignment prevents an exact target hit count"
    return None


def _validated_prefix_theory(
    input_lengths: Sequence[int],
    output_lengths: Sequence[int],
    group_ids: Sequence[str],
    ranks: Sequence[int | None],
    lane_sequences: Sequence[int | None],
    caps: Sequence[int],
    prefixes: Sequence[int],
    block_size: int,
    mode: str,
    strategy: str,
    target_tokens: int,
    desired_hit_tokens: int,
) -> tuple[TheorySummary, int, int]:
    """Validate capacities and exact hits, returning theory/error/hits."""
    if any(prefix > cap * block_size for prefix, cap in zip(prefixes, caps)):
        raise ArtifactValidationError("Prefix Cache trajectory solver exceeded a request prefix capacity")
    if strategy == "target_convergent" and mode == "cold":
        logger.info("[gen] solve_prefix_lengths target-convergent cold schedule selected")

    theory = _theory_for_prefixes(
        input_lengths, output_lengths, group_ids, ranks, lane_sequences,
        prefixes, mode,
    )
    hit_tokens = theory.total_hit_tokens
    error = abs(hit_tokens - target_tokens)
    if hit_tokens != desired_hit_tokens:
        raise ArtifactValidationError(
            f"Prefix Cache solver constructed {hit_tokens} hit tokens; expected {desired_hit_tokens}"
        )
    logger.info(
        "[gen] solve_prefix_lengths strategy=%s desired_hit=%d prefixes_count=%d prefix_min=%d prefix_max=%d best_error=%d best_hit=%d prefix_preview=%s (first 5)",
        strategy, desired_hit_tokens, len(prefixes), min(prefixes), max(prefixes),
        error, hit_tokens, prefixes[:5],
    )
    return theory, error, hit_tokens


def _trajectory_diagnostics(
    theory: TheorySummary,
    mode: str,
    block_size: int,
) -> tuple[str, list[str]]:
    """Return and log the trajectory validation status."""
    issues = _prefix_trajectory_issues(theory.rows, mode, block_size)
    status = "PASS" if not issues else "BEST_EFFORT"
    if issues:
        logger.warning(
            "[gen] solve_prefix_lengths trajectory_status=%s issues=%s",
            status, issues,
        )
    else:
        logger.info("[gen] solve_prefix_lengths trajectory_status=PASS")
    return status, issues


def _assemble_solve_result(
    prefixes: Sequence[int],
    group_ids: Sequence[str],
    target_hit_rate: float,
    target_tokens: int,
    total_input: int,
    zero_theory: TheorySummary,
    max_theory: TheorySummary,
    best_hit: int,
    strategy: str,
    trajectory_status: str,
    trajectory_issues: Sequence[str],
) -> SolveResult:
    """Assemble reachability metadata around an already validated schedule."""
    zero_hit = zero_theory.total_hit_tokens
    max_hit = max_theory.total_hit_tokens
    effective_rate = best_hit / total_input if total_input else 0.0
    min_rate = zero_hit / total_input if total_input else 0.0
    max_rate = max_hit / total_input if total_input else 0.0
    logger.info(
        "[gen] solve_prefix_lengths zero_hit=%d zero_rate=%.4f max_hit=%d max_rate=%.4f effective_hit=%d effective_rate=%.4f",
        zero_hit, min_rate, max_hit, max_rate, best_hit, effective_rate,
    )
    group_reachability = {
        group: {
            "min_reachable_rate": float(zero_theory.group_stats[group]["hit_rate"]),
            "max_reachable_rate": float(max_theory.group_stats[group]["hit_rate"]),
        }
        for group in sorted(set(group_ids))
    }
    target_reachable = min_rate <= target_hit_rate <= max_rate
    adjusted = best_hit != target_tokens
    reason = _target_adjustment_reason(target_tokens, zero_hit, max_hit, adjusted)
    logger.info(
        "[gen] solve_prefix_lengths group_reachability=%s target_reachable=%s adjusted=%s reason=%s",
        group_reachability, target_reachable, adjusted, reason,
    )
    return SolveResult(
        tuple(prefixes), target_tokens, best_hit, effective_rate, min_rate, max_rate,
        target_reachable, group_reachability, adjusted, reason, strategy,
        trajectory_status, tuple(trajectory_issues),
    )


def solve_prefix_lengths(input_lengths: Sequence[int], output_lengths: Sequence[int], group_ids: Sequence[str], ranks: Sequence[int | None], lane_sequences: Sequence[int | None], block_size: int, minimum_non_shared_tokens: int, mode: str, target_hit_rate: float) -> SolveResult:
    """求解每条请求的共享前缀长度（shared_prefix_tokens）。

    目标：让整体理论命中率尽量逼近配置的 target_hit_rate。由于共享前缀必须按
    block_size 对齐、且必须为每条请求保留 minimum_non_shared_tokens 的非共享区
    （seed + 自然后缀），再叠加 KV cache 水位约束，目标值不一定能精确达到。
    求解器先计算可达性区间（min/max），再将目标钳制到最近的 Block 对齐命中量。
    在最终命中 token 精确的前提下，warmup 按累计输入比例均衡分配；cold 使用
    lane 水位感知搜索，优先减少累计命中率超调与回落。搜索受限时回退精确构造。
    """
    logger.info(
        "[gen] solve_prefix_lengths requests=%d block_size=%d minimum_non_shared_tokens=%d mode=%s target_hit_rate=%.4f lengths_min=%d lengths_max=%d lengths_total=%d groups=%d lanes=%d input_preview=%s output_preview=%s group_preview=%s rank_preview=%s lane_sequence_preview=%s (first 5)",
        len(input_lengths), block_size, minimum_non_shared_tokens, mode, target_hit_rate,
        min(input_lengths), max(input_lengths), sum(input_lengths),
        len(set(group_ids)), len(set(zip(group_ids, (int(rank or 0) for rank in ranks)))) if mode == "cold" else len(set(group_ids)),
        input_lengths[:5], output_lengths[:5], group_ids[:5], ranks[:5], lane_sequences[:5],
    )
    # 只保存每条请求的最大 Block 容量。旧实现物化 0..cap 的所有候选，长输入
    # 场景会在搜索开始前就创建上百万个 Python 整数；实际只有 beam 才需要枚举范围。
    # vLLM's prefix hash never caches the terminal token (the last block is
    # excluded when a prompt ends exactly on a block boundary), so at least 1
    # trailing token must remain unshared even when minimum_non_shared_tokens == 0.
    # For all seeded modes (minimum_non_shared_tokens >= block_size >= 1),
    # max(1, minimum_non_shared_tokens) equals minimum_non_shared_tokens.
    effective_non_shared = max(1, minimum_non_shared_tokens)
    caps = [max(0, (length - effective_non_shared) // block_size) for length in input_lengths]
    logger.info(
        "[gen] solve_prefix_lengths caps count=%d min=%d max=%d total=%d",
        len(caps), min(caps), max(caps), sum(caps),
    )
    total_input = sum(input_lengths)
    # 把目标命中率换算成目标命中 token 总数（四舍五入），作为搜索的靶心。
    target_tokens = int(total_input * target_hit_rate + 0.5)
    logger.info("[gen] solve_prefix_lengths total_input=%d target_tokens=%d", total_input, target_tokens)

    # 先评估可达性上下界。旧实现先做局部搜索、最后才计算边界，导致目标高于
    # reachable_max 时仍可能停在次优局部解。边界现在是求解输入而非事后报告。
    zero_prefixes = [0] * len(caps)
    zero_theory = _theory_for_prefixes(
        input_lengths, output_lengths, group_ids, ranks, lane_sequences,
        zero_prefixes, mode,
    )
    max_prefixes = [cap * block_size for cap in caps]
    max_theory = _theory_for_prefixes(
        input_lengths, output_lengths, group_ids, ranks, lane_sequences,
        max_prefixes, mode,
    )
    max_hit = max_theory.total_hit_tokens

    # 所有共享前缀和理论命中量都是 block_size 的整数倍。按 Block 单位选取距
    # target_tokens 最近、且落在可达边界内的目标命中量。
    desired_hit_units = _nearest_reachable_hit_units(
        target_tokens, max_hit, block_size,
    )
    desired_hit_tokens = desired_hit_units * block_size

    prefixes: list[int] | None
    prefixes, strategy, fallback_reason = _target_prefix_schedule(
        input_lengths, group_ids, ranks, caps,
        desired_hit_units, block_size, mode,
    )

    if not prefixes and desired_hit_units:
        # 极端多 lane/大状态空间下 beam 可能无法保留精确路径。此时回退旧的
        # 精确 lane 构造，宁可牺牲轨迹平滑，也不能牺牲最终 target-driven 精度。
        strategy = "exact_lane_fallback"
        prefixes = _exact_fallback_prefixes(
            group_ids, ranks, caps, desired_hit_units, block_size, mode,
        )
        logger.warning(
            "[gen] solve_prefix_lengths exact fallback selected reason=%s",
            fallback_reason,
        )

    if not prefixes:
        prefixes = [0] * len(caps)

    # The trajectory solver is a secondary objective only.  Verify its exact
    # total below with the same cache simulator used by the generated Manifest.
    final_theory, _, best_hit = _validated_prefix_theory(
        input_lengths, output_lengths, group_ids, ranks, lane_sequences,
        caps, prefixes, block_size, mode, strategy, target_tokens,
        desired_hit_tokens,
    )
    trajectory_status, trajectory_issues = _trajectory_diagnostics(
        final_theory, mode, block_size,
    )
    if fallback_reason:
        trajectory_status = "BEST_EFFORT"
        trajectory_issues.append(f"smooth schedule fallback: {fallback_reason}")
    return _assemble_solve_result(
        prefixes, group_ids, target_hit_rate, target_tokens, total_input,
        zero_theory, max_theory, best_hit, strategy, trajectory_status,
        trajectory_issues,
    )


def _safe_token_text(tokenizer: TokenizerLike, token_id: int, special: set[int]) -> str | None:
    """判定某个 token 是否是"边界安全"的：单独 decode 且前后加字都不改变编码。"""
    if token_id in special:
        return None
    text = tokenizer.decode([token_id], skip_special_tokens=False)
    if not text:
        return None
    # 单独编回、左侧拼接、右侧拼接都必须保持该 token 不变。
    if tokenizer.encode(text, add_special_tokens=False) != [token_id]:
        return None
    if tokenizer.encode("X" + text, add_special_tokens=False)[-1:] != [token_id]:
        return None
    if tokenizer.encode(text + "X", add_special_tokens=False)[:1] != [token_id]:
        return None
    return text


def find_boundary_safe_token_ids(tokenizer: TokenizerLike, minimum: int) -> list[int]:
    # Prefer space-prefixed tokens: in BPE tokenizers they cannot merge with
    # preceding text, so seeds built from them stay stable at every junction.
    vocab_size = len(tokenizer)  # type: ignore[arg-type]
    logger.info("[gen] find_boundary_safe_token_ids minimum=%d vocab_size=%d", minimum, vocab_size)
    special = set(getattr(tokenizer, "all_special_ids", []))
    preferred: list[int] = []
    fallback: list[int] = []
    for token_id in range(vocab_size):
        text = _safe_token_text(tokenizer, token_id, special)
        if text is None:
            continue
        # 优先收集空格开头的 token（BPE 下与前置文本不会合并，seed 更稳定）。
        if text.startswith(" "):
            preferred.append(token_id)
            if len(preferred) >= minimum:
                logger.info("[gen] find_boundary_safe_token_ids preferred=%s", preferred)
                return preferred
        else:
            fallback.append(token_id)
    combined = preferred + fallback
    if len(combined) < minimum:
        raise ArtifactValidationError(f"tokenizer has only {len(combined)} boundary-safe tokens; need {minimum}")
    result = combined[:minimum]
    logger.info("[gen] find_boundary_safe_token_ids preferred=%d fallback=%d result=%s", len(preferred), len(fallback), result)
    return result


def _seed_round_trips(tokenizer: TokenizerLike, seed: Sequence[int]) -> bool:
    """校验 seed token 序列 decode 后再 encode 能原样恢复（round-trip 安全）。"""
    text = tokenizer.decode(seed, skip_special_tokens=False)
    return tokenizer.encode(text, add_special_tokens=False) == list(seed)


def build_unique_seed(tokenizer: TokenizerLike | None, safe_ids: Sequence[int], request_id: str, seed_length: int, random_seed: int, exclude: set[tuple[int, ...]] | None = None) -> tuple[int, ...]:
    """构造一个全局唯一且 round-trip 安全的 seed token 序列（长度 seed_length）。

    用 SHA-256 派生的字节流从 safe_ids 中抽样；若与已用 seed 重复或无法
    round-trip，则换 nonce 重试。
    """
    logger.info("[gen] build_unique_seed request_id=%s seed_length=%d random_seed=%d safe_ids=%d exclude=%d", request_id, seed_length, random_seed, len(safe_ids), len(exclude) if exclude else 0)
    # seed_length=0 表示显式关闭 seed（100% 整 prompt 共享模式）。
    if seed_length == 0:
        return ()
    if seed_length < 1 or len(safe_ids) < 2:
        raise ArtifactValidationError("seed generation requires positive length and at least two safe tokens")
    used = exclude if exclude is not None else set()
    for nonce in range(4096):
        digest = hashlib.sha256(f"{random_seed}:{request_id}:{nonce}".encode()).digest()
        stream = itertools.cycle(digest)
        seed = tuple(safe_ids[next(stream) % len(safe_ids)] for _ in range(seed_length))
        if seed in used:
            logger.info("[gen] build_unique_seed retry request_id=%s nonce=%d reason=duplicate_seed", request_id, nonce)
            continue
        if tokenizer is not None and not _seed_round_trips(tokenizer, seed):
            logger.info("[gen] build_unique_seed retry request_id=%s nonce=%d reason=round_trip_failure", request_id, nonce)
            continue
        logger.info("[gen] build_unique_seed request_id=%s nonce=%d seed_preview=%s (first 8)", request_id, nonce, seed[:8])
        return seed
    raise ArtifactValidationError(f"unable to construct a unique round-trip-safe seed for {request_id}")


def build_unique_seed_tokens(safe_ids: Sequence[int], request_ids: Sequence[str], seed_length: int, random_seed: int, tokenizer: TokenizerLike | None = None) -> dict[str, tuple[int, ...]]:
    """为一批 request_id 批量构造互不重复的唯一 seed，返回 {request_id: seed}。"""
    logger.info("[gen] build_unique_seed_tokens request_ids=%d seed_length=%d random_seed=%d", len(request_ids), seed_length, random_seed)
    result: dict[str, tuple[int, ...]] = {}
    used: set[tuple[int, ...]] = set()
    for request_id in request_ids:
        seed = build_unique_seed(tokenizer, safe_ids, request_id, seed_length, random_seed, used)
        used.add(seed)
        result[request_id] = seed
    logger.info("[gen] build_unique_seed_tokens result keys=%d", len(result))
    return result


def _repeat_tokens(
    records: Sequence[GSMRecord],
    tokenizer: TokenizerLike,
    target: int,
    token_cache: CorpusTokenCache | None = None,
) -> tuple[list[int], tuple[int, ...], tuple[str, ...]]:
    """循环拼接语料记录直至 token 数达到 target，返回 tokens 及来源索引/hash。"""
    logger.info("[gen] _repeat_tokens records=%d target=%d", len(records), target)
    tokens: list[int] = []
    indices: list[int] = []
    hashes: list[str] = []
    for record in itertools.cycle(records):
        cache_key = (id(tokenizer), record.question_sha256, bool(tokens))
        cached = token_cache.get(cache_key) if token_cache is not None else None
        if cached is None:
            piece_tuple = tuple(tokenizer.encode((" " if tokens else "") + record.question, add_special_tokens=False))
            if token_cache is not None:
                token_cache[cache_key] = (tokenizer, piece_tuple)
        else:
            _, piece_tuple = cached
        piece = list(piece_tuple)
        if not piece:
            continue
        tokens.extend(piece)
        indices.append(record.line_index)
        hashes.append(record.question_sha256)
        if len(tokens) >= target:
            logger.info("[gen] _repeat_tokens result tokens=%d indices=%d hashes=%d", len(tokens[:target]), len(indices), len(hashes))
            return tokens[:target], tuple(indices), tuple(hashes)
    raise ArtifactValidationError("cannot build tokens from empty GSM8K records")


def _round_trip_tokens(tokenizer: TokenizerLike, tokens: Sequence[int]) -> tuple[str, bool]:
    """Check token identity, including valid literal U+FFFD in source text."""
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    return text, tokenizer.encode(text, add_special_tokens=False) == list(tokens)


def _boundary_repair_shapes(max_removed: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Partition edge-replacement (head, tail) pairs into core UTF-8 shapes and wider cuts."""
    core: list[tuple[int, int]] = []
    extended: list[tuple[int, int]] = []
    for removed in range(1, max_removed + 1):
        for head in [0, removed, *range(1, removed)]:
            tail = removed - head
            if head <= _BOUNDARY_REPAIR_CORE_EDGE and tail <= _BOUNDARY_REPAIR_CORE_EDGE:
                core.append((head, tail))
            else:
                extended.append((head, tail))
    return core, extended


def _boundary_repair_candidates(
    body: list[int], safe_ids: Sequence[int],
) -> Iterable[tuple[list[int], int, int, int]]:
    """Yield deterministic, length-preserving edge replacements lazily."""
    padding_ids = list(dict.fromkeys(safe_ids))[:4]
    max_removed = min(_BOUNDARY_REPAIR_WINDOW, len(body))
    core, extended = _boundary_repair_shapes(max_removed)
    seen: set[tuple[int, ...]] = set()
    for shapes in (core, extended):
        for padding_id in padding_ids:
            for head, tail in shapes:
                retained = body[head:len(body) - tail] if tail else body[head:]
                candidate = [padding_id] * head + retained + [padding_id] * tail
                key = tuple(candidate)
                if key in seen:
                    continue
                seen.add(key)
                yield candidate, head, tail, padding_id


def _repair_token_segment(
    tokenizer: TokenizerLike,
    frozen_prefix: Sequence[int],
    segment: Sequence[int],
    safe_ids: Sequence[int],
    region: str,
    *,
    error_cls: type[ArtifactValidationError] = ArtifactValidationError,
) -> tuple[list[int], str, dict[str, Any]]:
    """Repair only segment edges under a fixed trial budget.

    A previous canonical cut may leave continuation-byte tokens at the next
    segment's start, so both edges are considered. The frozen prefix and total
    token count never change. Every candidate is checked in its full context.
    """
    if not list(dict.fromkeys(safe_ids)):
        raise ArtifactValidationError(f"boundary repair for {region} requires at least one boundary-safe token")
    prefix = list(frozen_prefix)
    body = list(segment)
    attempts = 0
    candidates = itertools.islice(_boundary_repair_candidates(body, safe_ids), _BOUNDARY_REPAIR_ATTEMPTS)
    for attempts, (repaired, head, tail, padding_id) in enumerate(candidates, 1):
        text, stable = _round_trip_tokens(tokenizer, prefix + repaired)
        if stable:
            detail = {
                "region": region,
                "start_token": len(prefix),
                "end_token": len(prefix) + len(body),
                "removed_head_tokens": head,
                "removed_tail_tokens": tail,
                "padding_tokens": head + tail,
                "padding_token_id": padding_id,
                "attempts": attempts,
            }
            logger.info(
                "[gen] boundary repair region=%s start=%d end=%d "
                "removed_head=%d removed_tail=%d padding=%d attempts=%d",
                region, len(prefix), len(prefix) + len(body),
                head, tail, head + tail, attempts,
            )
            return repaired, text, detail
    raise error_cls(
        f"unable to repair {region} token boundary at {len(prefix) + len(body)} "
        f"without changing fixed prefix/length; attempts={attempts}, "
        f"window={_BOUNDARY_REPAIR_WINDOW}"
    )


def _repair_canonical_boundaries(
    tokenizer: TokenizerLike,
    tokens: list[int],
    boundaries: Sequence[int],
    safe_ids: Sequence[int] | None,
    group: str,
) -> tuple[list[int], str, tuple[dict[str, Any], ...]]:
    """Freeze verified cuts in ascending order on a single group master."""
    repaired = list(tokens)
    previous = 0
    repairs = []
    text = ""
    for boundary in sorted(set(boundaries) | {len(tokens)}):
        if not 0 <= boundary <= len(tokens):
            raise ArtifactValidationError(f"invalid canonical prefix boundary {boundary} for {group}")
        if not boundary:
            continue
        text, stable = _round_trip_tokens(tokenizer, repaired[:boundary])
        if not stable:
            if safe_ids is None:
                safe_ids = find_boundary_safe_token_ids(tokenizer, 2)
            segment, text, detail = _repair_token_segment(
                tokenizer, repaired[:previous], repaired[previous:boundary],
                safe_ids, f"canonical:{group}",
            )
            repaired[previous:boundary] = segment
            repairs.append(detail)
        previous = boundary
    return repaired, text, tuple(repairs)


def build_canonical_prefixes(
    tokenizer: TokenizerLike,
    group_sources: dict[str, Sequence[GSMRecord]],
    max_lengths: dict[str, int],
    block_size: int,
    *,
    prefix_lengths: dict[str, Sequence[int]] | None = None,
    safe_ids: Sequence[int] | None = None,
) -> dict[str, CanonicalPrefix]:
    """为每个 Prefix Group 构造 canonical 前缀（语料重复拼接至组内最大共享长度）。

    各组的首个 block 必须互不相同，否则无法区分组；冲突时用确定性组标记兜底。
    """
    logger.info("[gen] build_canonical_prefixes groups=%s max_lengths=%s block_size=%d", sorted(group_sources), max_lengths, block_size)
    result: dict[str, CanonicalPrefix] = {}
    first_blocks: set[tuple[int, ...]] = set()
    for group_position, group in enumerate(sorted(group_sources)):
        source_records = list(group_sources[group])
        if not source_records:
            raise ArtifactValidationError(f"canonical prefix source is empty for {group}")
        selected: tuple[list[int], tuple[int, ...], tuple[str, ...], str] | None = None
        marker_tokens = 0
        boundaries = list(prefix_lengths[group]) if prefix_lengths is not None else [max_lengths[group]]
        boundaries.append(block_size)
        repairs: tuple[dict[str, Any], ...] = ()
        # 尝试不同旋转起点，找到首个 block 不与其他组冲突的版本。
        for offset in range(len(source_records)):
            rotated = source_records[offset:] + source_records[:offset]
            candidate_tokens, candidate_indices, candidate_hashes = _repeat_tokens(
                rotated, tokenizer, max(max_lengths[group], block_size)
            )
            candidate_tokens, candidate_text, candidate_repairs = _repair_canonical_boundaries(
                tokenizer, candidate_tokens, boundaries, safe_ids, group,
            )
            if tuple(candidate_tokens[:block_size]) not in first_blocks:
                selected = candidate_tokens, candidate_indices, candidate_hashes, candidate_text
                repairs = candidate_repairs
                logger.info("[gen] build_canonical_prefixes group=%s accepted rotation offset=%d", group, offset)
                break
        if selected is None:
            # Explicitly duplicated corpus selections can make every source rotation
            # identical. Add a deterministic group marker only in that collision case
            # so one bad override cannot abort the whole dataset generation.
            logger.info("[gen] build_canonical_prefixes group=%s all rotations collide -> adding deterministic marker", group)
            marker = tokenizer.encode(f"{group_position} prefix-cache-group-{group} ", add_special_tokens=False)
            marker_tokens = len(marker)
            source_tokens, source_indices, source_hashes = _repeat_tokens(
                source_records, tokenizer, max(max_lengths[group], block_size)
            )
            token_ids = marker + source_tokens
            token_ids, text, repairs = _repair_canonical_boundaries(
                tokenizer, token_ids, boundaries, safe_ids, group,
            )
            selected = token_ids, source_indices, source_hashes, text
            if tuple(token_ids[:block_size]) in first_blocks:
                raise ArtifactValidationError(f"canonical prefixes collide in first block for {group} after deterministic fallback")
        token_ids, indices, hashes, text = selected
        first_block = tuple(token_ids[:block_size])
        first_blocks.add(first_block)
        # All requested cuts and the complete master were already validated.
        digest = hashlib.sha256(bytes(str(token_ids), "utf-8")).hexdigest()
        result[group] = CanonicalPrefix(
            group, text, tuple(token_ids), digest, indices, hashes,
            marker_tokens=marker_tokens, boundary_repairs=repairs,
        )
        logger.info("[gen] build_canonical_prefixes group=%s tokens=%d text_len=%d sha256=%s source_count=%d source_preview=%s (first 5)", group, len(token_ids), len(text), digest, len(indices), indices[:5])
    return result


def build_prompt(
    tokenizer: TokenizerLike,
    canonical: CanonicalPrefix,
    shared_prefix_tokens: int,
    seed: Sequence[int],
    suffix_records: Sequence[GSMRecord],
    target_tokens: int,
    token_cache: CorpusTokenCache | None = None,
    source_case_tokens: Sequence[int] | None = None,
    *,
    safe_ids: Sequence[int] | None = None,
    boundary_repairs: list[dict[str, Any]] | None = None,
) -> tuple[str, tuple[int, ...], tuple[int, ...], tuple[str, ...]]:
    """按 共享前缀 + 唯一seed + 自然后缀 拼接出目标长度的 prompt 文本。

    source_case_tokens 提供时（corpus.suffix_mode=source_tail），自然后缀取该
    token 序列的最后 suffix_len 个 token，使 prompt 以这条语料原本的结尾
    （通常是最后一条任务/问题）收尾；要求该语料同时覆盖共享前缀与后缀，
    避免前缀与后缀在语料内重叠。

    返回 (文本, 实际token, 后缀来源索引, 后缀来源hash)，并校验 round-trip。
    token_cache 按 tokenizer 实例隔离；实例存活期间不可修改其分词配置。
    """
    logger.info("[gen] build_prompt group=%s shared_prefix_tokens=%d seed_len=%d target_tokens=%d suffix_records=%d source_case=%s", canonical.group_id, shared_prefix_tokens, len(seed), target_tokens, len(suffix_records), len(source_case_tokens) if source_case_tokens is not None else None)
    suffix_len = target_tokens - shared_prefix_tokens - len(seed)
    logger.info("[gen] build_prompt suffix_len=%d", suffix_len)
    if suffix_len < 0:
        raise ArtifactValidationError("prefix and seed exceed target input length")
    if source_case_tokens is not None:
        if canonical.marker_tokens:
            raise ArtifactValidationError(
                "corpus.suffix_mode=source_tail cannot use a canonical prefix "
                "with a deterministic group marker; select a distinct source case per group"
            )
        case_len = len(source_case_tokens)
        if shared_prefix_tokens + suffix_len > case_len:
            raise ArtifactValidationError(
                "corpus.suffix_mode=source_tail requires the source case to cover "
                f"prefix+suffix ({shared_prefix_tokens}+{suffix_len}={shared_prefix_tokens + suffix_len} tokens); "
                f"the selected case has only {case_len} tokens"
            )
        suffix = list(source_case_tokens[case_len - suffix_len:]) if suffix_len else []
        indices = canonical.gsm_indices[:1] if suffix_len else ()
        hashes = canonical.gsm_hashes[:1] if suffix_len else ()
        logger.info("[gen] build_prompt source_tail case_len=%d suffix_len=%d suffix_source=%s", case_len, len(suffix), indices[:1])
    else:
        suffix, indices, hashes = _repeat_tokens(suffix_records, tokenizer, suffix_len, token_cache) if suffix_len else ([], (), ())
    expected = list(canonical.token_ids[:shared_prefix_tokens]) + list(seed) + suffix
    text = tokenizer.decode(expected, skip_special_tokens=False)
    actual = tokenizer.encode(text, add_special_tokens=False)
    logger.info("[gen] build_prompt group=%s expected_tokens=%d actual_tokens=%d text_len=%d suffix_indices=%d", canonical.group_id, len(expected), len(actual), len(text), len(indices))
    if actual != expected:
        fixed = list(canonical.token_ids[:shared_prefix_tokens]) + list(seed)
        # Keep the existing seed retry for a prefix/seed junction failure.
        # A stable fixed part lets us repair a bad suffix without changing seed.
        if not suffix or not _round_trip_tokens(tokenizer, fixed)[1]:
            raise PromptRoundTripError("prompt token layout changed after decode/re-encode")
        if safe_ids is None:
            safe_ids = find_boundary_safe_token_ids(tokenizer, 2)
        repaired, text, detail = _repair_token_segment(
            tokenizer, fixed, suffix, safe_ids, "suffix",
            error_cls=PromptRoundTripError,
        )
        actual = fixed + repaired
        if boundary_repairs is not None:
            boundary_repairs.append(detail)
    return text, tuple(actual), indices, hashes

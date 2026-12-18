from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import warnings as python_warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

from . import __version__
from .artifacts import ArtifactPaths, artifact_paths, sha256_file, validate_artifacts, write_json, write_jsonl
from .errors import ArtifactValidationError, PromptRoundTripError, ScenarioValidationError
from .generation import (
    CanonicalPrefix,
    CorpusTokenCache,
    GSMRecord,
    RequestPlan,
    SolveResult,
    TheorySummary,
    assign_cold_routes,
    assign_groups,
    build_canonical_prefixes,
    build_input_lengths,
    build_output_lengths,
    build_prompt,
    build_unique_seed,
    build_unique_seed_tokens,
    find_boundary_safe_token_ids,
    load_gsm8k,
    order_indices,
    select_gsm8k,
    simulate_theory,
    solve_prefix_lengths,
)
from .scenario import Scenario, load_scenario, new_execution_timestamp, with_execution_timestamp

logger = logging.getLogger(__name__)


def _tokenizer_loader(scenario: Scenario):
    """按场景配置加载 HuggingFace AutoTokenizer，作为默认 tokenizer 加载器。"""
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ArtifactValidationError("transformers is required to load the configured tokenizer") from exc
    cfg = scenario.section("tokenizer")
    logger.info("[prepare] _tokenizer_loader path=%s revision=%s trust_remote_code=%s", cfg["path"], cfg.get("revision"), cfg.get("trust_remote_code", False))
    return AutoTokenizer.from_pretrained(cfg["path"], revision=cfg.get("revision"), trust_remote_code=cfg.get("trust_remote_code", False))


def _sha256_json(value: Any) -> str:
    """对任意 JSON 可序列化值做规范化后计算 SHA-256（键排序、紧凑分隔符）。"""
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _request_random_seed(global_seed: int, request_id: str) -> int:
    """由全局种子 + 请求 id 派生每条请求的确定性随机种子（可复现）。"""
    digest = hashlib.sha256(f"{global_seed}:{request_id}".encode("utf-8")).digest()
    result = int.from_bytes(digest[:8], "big")
    logger.info("[prepare] _request_random_seed global_seed=%d request_id=%s -> %d", global_seed, request_id, result)
    return result


def _percentile(sorted_values: list[int], percentile: float) -> float:
    """对已排序序列做线性插值分位数（支持单元素序列）。"""
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return sorted_values[lower] * (1 - fraction) + sorted_values[upper] * fraction


def _length_summary(values: list[int]) -> dict[str, Any]:
    """生成长度分布的摘要：min/max/mean/分位数，并分为最多 10 桶直方图。

    每个 bin 的 min/max 是该桶内实际取值的最小/最大值（count == 1 时二者相等）；
    桶按固定宽度 [bin_low, bin_high] 划分（最多 10 桶），仅输出非空桶。
    """
    logger.info("[prepare] _length_summary values_count=%d", len(values))
    ordered = sorted(values)
    low, high = ordered[0], ordered[-1]
    width = max(1, math.ceil((high - low + 1) / 10))
    bins: dict[tuple[int, int], dict[str, int]] = {}
    for value in ordered:
        bin_low = low + ((value - low) // width) * width
        bounds = (bin_low, min(high, bin_low + width - 1))
        slot = bins.get(bounds)
        if slot is None:
            bins[bounds] = slot = {"min": value, "max": value, "count": 0}
        slot["min"] = min(slot["min"], value)
        slot["max"] = max(slot["max"], value)
        slot["count"] += 1
    result = {
        "min": low,
        "max": high,
        "mean": sum(ordered) / len(ordered),
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "bins": [
            {"min": slot["min"], "max": slot["max"], "count": slot["count"]}
            for _, slot in sorted(bins.items())
        ],
    }
    logger.info("[prepare] _length_summary result=%s", result)
    return result


def _tokenizer_manifest(tokenizer: Any, effective: dict[str, Any], block_size: int) -> dict[str, Any]:
    """生成 tokenizer 的指纹信息（路径/类/词表/特殊 id），用于工件溯源与一致性校验。"""
    special_ids = sorted(int(value) for value in getattr(tokenizer, "all_special_ids", []))
    fingerprint_source = {
        "path": effective["tokenizer"]["path"],
        "revision": effective["tokenizer"].get("revision"),
        "class": f"{tokenizer.__class__.__module__}.{tokenizer.__class__.__qualname__}",
        "vocab_size": len(tokenizer),
        "special_token_ids": special_ids,
    }
    logger.info("[prepare] _tokenizer_manifest tokenizer_class=%s block_size=%d fingerprint_source=%s", fingerprint_source["class"], block_size, fingerprint_source)
    result = fingerprint_source | {
        "block_size": block_size,
        "fingerprint_sha256": _sha256_json(fingerprint_source),
    }
    logger.info("[prepare] _tokenizer_manifest result=%s", result)
    return result


def _build_prompt_with_seed_retry(
    tokenizer: Any,
    canonical: Any,
    prefix_len: int,
    seeds: dict[str, tuple[int, ...]],
    request_id: str,
    rotated_pool: list[Any],
    target_tokens: int,
    safe_ids: list[int],
    seed_length: int,
    random_seed: int,
    token_cache: CorpusTokenCache | None = None,
    source_case_tokens: Sequence[int] | None = None,
    boundary_repairs: list[dict[str, Any]] | None = None,
):
    """构造 prompt；若 round-trip 失败则换一个唯一 seed 重试，最多 64 次。"""
    logger.info("[prepare] _build_prompt_with_seed_retry request_id=%s prefix_len=%d target_tokens=%d seed_length=%d random_seed=%d rotated_pool=%d source_case=%s", request_id, prefix_len, target_tokens, seed_length, random_seed, len(rotated_pool), len(source_case_tokens) if source_case_tokens is not None else None)
    for attempt in range(64):
        try:
            result = build_prompt(
                tokenizer, canonical, prefix_len, seeds[request_id], rotated_pool,
                target_tokens, token_cache, source_case_tokens,
                safe_ids=safe_ids, boundary_repairs=boundary_repairs,
            )
            logger.info("[prepare] _build_prompt_with_seed_retry request_id=%s attempt=%d ok", request_id, attempt)
            return result
        except PromptRoundTripError:
            # seed 可能导致 decode/re-encode 后 token 布局变化，重新生成一个不重复的 seed。
            logger.warning("[prepare] _build_prompt_with_seed_retry request_id=%s attempt=%d PromptRoundTripError -> regenerating seed", request_id, attempt)
            seeds[request_id] = build_unique_seed(tokenizer, safe_ids, request_id, seed_length, random_seed + attempt * 10007 + 1, set(seeds.values()))
    raise ArtifactValidationError(f"unable to construct a round-trip-safe prompt for {request_id}")


def _apply_group_length_overrides(
    input_lengths: list[int],
    output_lengths: list[int],
    groups: Sequence[str],
    overrides: dict[str, Any],
    seed: int,
) -> None:
    """Apply per-group input/output length overrides in place."""
    for group_index, group in enumerate(sorted(set(groups))):
        positions = [index for index, value in enumerate(groups) if value == group]
        override = overrides.get(group, {})
        if "input_length" in override:
            values = build_input_lengths(
                override["input_length"], len(positions), seed + 100 + group_index,
            )
            if len(values) != len(positions):
                raise ArtifactValidationError(
                    f"{group} input_length generated {len(values)} values; "
                    f"expected {len(positions)}"
                )
            for position, value in zip(positions, values):
                input_lengths[position] = value
        if "output_length" in override:
            values = build_output_lengths(
                override["output_length"], len(positions), seed + 200 + group_index,
            )
            if len(values) != len(positions):
                raise ArtifactValidationError(
                    f"{group} output_length generated {len(values)} values; "
                    f"expected {len(positions)}"
                )
            for position, value in zip(positions, values):
                output_lengths[position] = value


def _plan_request_shape(scenario: Scenario, effective: dict[str, Any]) -> tuple[
    list[int], list[int], list[str], list[int | None], list[int | None], SolveResult,
]:
    """Build the token/group/route plan shared by inspect and prepare.

    This phase is deliberately corpus- and tokenizer-free.  It performs only
    deterministic configuration planning and prefix-length solving, so inspect
    can report theoretical reachability without constructing prompts.
    """
    request_cfg = effective["requests"]
    pc_cfg = effective["prefix_cache"]
    count = request_cfg["count"]
    seed = scenario.random_seed
    input_lengths = build_input_lengths(request_cfg["input_length"], count, seed)
    output_lengths = build_output_lengths(request_cfg["output_length"], count, seed + 1)
    groups = assign_groups(count, pc_cfg["groups"], seed + 2)
    _apply_group_length_overrides(
        input_lengths, output_lengths, groups,
        pc_cfg["groups"].get("overrides", {}), seed,
    )

    ordering = order_indices(groups, pc_cfg["order"]["strategy"], seed + 4, input_lengths)
    input_lengths = [input_lengths[index] for index in ordering]
    output_lengths = [output_lengths[index] for index in ordering]
    groups = [groups[index] for index in ordering]
    if scenario.cache_mode == "cold":
        ranks_raw, lane_raw = assign_cold_routes(groups, scenario.dp_size)
        ranks: list[int | None] = list(ranks_raw)
        lanes: list[int | None] = list(lane_raw)
    else:
        ranks = [None] * count
        lanes = [None] * count

    solve = solve_prefix_lengths(
        input_lengths, output_lengths, groups, ranks, lanes,
        scenario.block_size, pc_cfg["minimum_non_shared_length"],
        scenario.cache_mode, pc_cfg["target_hit_rate"],
    )
    logger.info(
        "[plan] requests=%d input_min=%d input_max=%d input_total=%d group_distribution=%s dp_size=%d strategy=%s input_preview=%s output_preview=%s group_preview=%s rank_preview=%s lane_preview=%s prefix_preview=%s (first 5)",
        count, min(input_lengths), max(input_lengths), sum(input_lengths),
        dict(Counter(groups)), scenario.dp_size,
        pc_cfg["order"]["strategy"],
        input_lengths[:5], output_lengths[:5], groups[:5], ranks[:5], lanes[:5], solve.shared_prefix_tokens[:5],
    )
    return input_lengths, output_lengths, groups, ranks, lanes, solve


def _build_group_pools(
    records: list[GSMRecord],
    groups: list[str],
    overrides: dict[str, Any],
    default_selection: dict[str, Any],
    seed: int,
) -> dict[str, list[GSMRecord]]:
    """Select the independent corpus pool used by every Prefix Group."""
    group_pools: dict[str, list[GSMRecord]] = {}
    for group_index, group in enumerate(sorted(set(groups))):
        group_positions = [index for index, value in enumerate(groups) if value == group]
        override = overrides.get(group, {})
        selection = override.get("corpus_selection", default_selection)
        logger.info(
            "[prepare] group=%s group_index=%d positions_count=%d override_keys=%s selection_mode=%s",
            group, group_index, len(group_positions), sorted(override), selection["mode"],
        )
        group_pools[group] = select_gsm8k(
            records, selection, max(2, len(group_positions)), seed + 300 + group_index,
        )
    logger.info("[prepare] group_pools sizes=%s", {group: len(pool) for group, pool in group_pools.items()})
    return group_pools


def _build_request_seed_material(
    tokenizer: Any,
    safe_ids: list[int],
    count: int,
    seed_length: int,
    seed: int,
) -> tuple[list[str], dict[str, int], dict[str, tuple[int, ...]]]:
    """Build deterministic request IDs, per-request RNG seeds and token seeds."""
    request_ids = [f"request-{index:08d}" for index in range(count)]
    request_random_seeds = {
        request_id: _request_random_seed(seed + 5, request_id)
        for request_id in request_ids
    }
    logger.info(
        "[prepare] request_ids count=%d first=%s last=%s random_seed_preview=%s (first 5)",
        len(request_ids), request_ids[0], request_ids[-1],
        {key: request_random_seeds[key] for key in request_ids[:5]},
    )
    seeds: dict[str, tuple[int, ...]] = {}
    used_seeds: set[tuple[int, ...]] = set()
    for request_id in request_ids:
        request_seed = build_unique_seed(
            tokenizer, safe_ids, request_id, seed_length,
            request_random_seeds[request_id], used_seeds,
        )
        used_seeds.add(request_seed)
        seeds[request_id] = request_seed
        logger.info("[prepare] request_id=%s seed_preview=%s (first 8) used_seeds=%d", request_id, request_seed[:8], len(used_seeds))
    return request_ids, request_random_seeds, seeds


def _source_case_tokens_by_group(
    tokenizer: Any,
    canonical: dict[str, CanonicalPrefix],
    group_pools: dict[str, list[GSMRecord]],
) -> dict[str, tuple[int, ...]]:
    """Tokenize the single corpus case backing each group's canonical prefix.

    ``corpus.suffix_mode=source_tail`` reuses this case's trailing tokens as the
    natural suffix, so every prompt ends with the case's original ending
    (typically a concrete task/question) instead of a mid-document truncation.
    """
    result: dict[str, tuple[int, ...]] = {}
    for group, prefix in canonical.items():
        if prefix.marker_tokens:
            raise ScenarioValidationError(
                f"corpus.suffix_mode=source_tail is incompatible with {group}'s "
                "deterministic group-marker fallback: the canonical prefix no longer "
                "starts at the source case's first token; select a distinct source case per group"
            )
        if len(prefix.gsm_indices) != 1:
            raise ScenarioValidationError(
                f"corpus.suffix_mode=source_tail requires {group}'s canonical prefix to "
                f"come from a single case, but it was built from {len(prefix.gsm_indices)} "
                "records; select exactly one long corpus row (corpus.selection mode "
                "'indices' or 'question_sha256' with a single value)"
            )
        line_index = prefix.gsm_indices[0]
        record = next(
            (item for item in group_pools[group] if item.line_index == line_index), None,
        )
        if record is None:
            raise ArtifactValidationError(
                f"cannot locate source case {line_index} for {group} suffix"
            )
        token_ids = tuple(tokenizer.encode(record.question, add_special_tokens=False))
        overlap = min(len(prefix.token_ids), len(token_ids))
        if prefix.token_ids[:overlap] != token_ids[:overlap]:
            raise ArtifactValidationError(
                f"canonical prefix for {group} does not start with source case {line_index}"
            )
        result[group] = token_ids
        logger.info(
            "[prepare] source_case_tokens group=%s line_index=%d tokens=%d",
            group, line_index, len(token_ids),
        )
    return result


def _generate_request_plans(
    tokenizer: Any,
    canonical: dict[str, CanonicalPrefix],
    group_pools: dict[str, list[GSMRecord]],
    solve: SolveResult,
    groups: list[str],
    ranks: list[int | None],
    lanes: list[int | None],
    input_lengths: list[int],
    output_lengths: list[int],
    request_ids: list[str],
    request_random_seeds: dict[str, int],
    seeds: dict[str, tuple[int, ...]],
    safe_ids: list[int],
    seed_length: int,
    progress: Callable[[int, int], None] | None,
    source_case_tokens: dict[str, tuple[int, ...]] | None = None,
) -> tuple[list[RequestPlan], CorpusTokenCache]:
    """Construct every prompt and its immutable request plan."""
    count = len(request_ids)
    plans: list[RequestPlan] = []
    occurrences: dict[str, int] = {}
    corpus_token_cache: CorpusTokenCache = {}
    if progress is not None:
        progress(0, count)

    for index, request_id in enumerate(request_ids):
        group = groups[index]
        occurrence = occurrences.get(group, 0)
        occurrences[group] = occurrence + 1
        prefix_len = solve.shared_prefix_tokens[index]
        pool = group_pools[group]
        rotation_offset = occurrence % len(pool)
        rotated_pool = pool[rotation_offset:] + pool[:rotation_offset]
        logger.info(
            "[prepare] build plan index=%d request_id=%s group=%s occurrence=%d prefix_len=%d pool_size=%d rotation_offset=%d",
            index, request_id, group, occurrence, prefix_len, len(pool), rotation_offset,
        )
        repairs = [
            dict(detail) for detail in canonical[group].boundary_repairs
            if detail["start_token"] < prefix_len
        ]
        text, tokens, suffix_indices, suffix_hashes = _build_prompt_with_seed_retry(
            tokenizer, canonical[group], prefix_len, seeds, request_id,
            rotated_pool, input_lengths[index], safe_ids, seed_length,
            request_random_seeds[request_id], corpus_token_cache,
            source_case_tokens=source_case_tokens.get(group) if source_case_tokens is not None else None,
            boundary_repairs=repairs,
        )
        suffix_padding = sum(detail["padding_tokens"] for detail in repairs if detail["region"] == "suffix")
        seed_hash = hashlib.sha256(str(seeds[request_id]).encode()).hexdigest()
        plan = RequestPlan(
            request_id, index, group, occurrence, ranks[index], lanes[index],
            input_lengths[index], len(tokens), output_lengths[index], prefix_len,
            seed_length, len(tokens) - prefix_len - seed_length - suffix_padding, text, "none",
            suffix_indices, suffix_hashes, canonical[group].sha256, seed_hash,
            request_random_seed=request_random_seeds[request_id],
            suffix_padding_tokens=suffix_padding,
            boundary_repairs=tuple(repairs),
        )
        plans.append(plan)
        logger.info(
            "[prepare] plan request_id=%s sequence_index=%d group=%s occurrence=%d dp_rank=%s lane=%s target_input_tokens=%d actual_input_tokens=%d max_tokens=%d shared_prefix_tokens=%d seed_tokens=%d natural_suffix_tokens=%d seed_sha256=%s",
            plan.request_id, plan.sequence_index, plan.group_id,
            plan.occurrence_index_within_group, plan.dp_rank, plan.lane_sequence,
            plan.target_input_tokens, plan.actual_input_tokens, plan.max_tokens,
            plan.shared_prefix_tokens, plan.seed_tokens, plan.natural_suffix_tokens,
            plan.seed_sha256,
        )
        if progress is not None:
            progress(index + 1, count)
    return plans, corpus_token_cache


def _minimal_request_rows(
    theory: TheorySummary,
    output_key: str | None,
) -> list[dict[str, Any]]:
    """Build the minimal AISBench request rows in stable key order."""
    request_rows: list[dict[str, Any]] = []
    for row in theory.rows:
        request_row: dict[str, Any] = {"question": row.question, "answer": row.answer}
        if output_key is not None:
            request_row[output_key] = row.max_tokens
        request_rows.append(request_row)
    return request_rows


def _build_warmup_plan(
    scenario: Scenario,
    tokenizer: Any,
    canonical: dict[str, CanonicalPrefix],
    max_by_group: dict[str, int],
    safe_ids: list[int],
    seed_length: int,
    seed: int,
    input_lengths: list[int],
    groups: list[str],
    group_pools: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    """Build one non-statistical warmup request for every group and DP rank.

    Warmup uses the same total token length as the longest formal request of the
    group (shared prefix + seed + natural suffix), not just the shared prefix.
    This matters for vLLM's last-block rule: a prompt that ends exactly on a
    block boundary does not cache its last complete block.  Keeping the natural
    suffix in warmup makes the last shared block non-terminal, so it is cached.
    """
    if scenario.cache_mode != "warmup":
        return []

    warm_ids = [
        f"warmup:{group}:{rank}"
        for group in sorted(canonical)
        for rank in range(scenario.dp_size)
    ]
    logger.info("[prepare] warmup requests=%d request_id_preview=%s (first 5)", len(warm_ids), warm_ids[:5])
    warm_seeds = build_unique_seed_tokens(
        safe_ids, warm_ids, seed_length, seed + 6, tokenizer,
    )
    logger.info("[prepare] warmup seed_count=%d seed_preview=%s (first 8 tokens of first 5 requests)", len(warm_seeds), {key: warm_seeds[key][:8] for key in warm_ids[:5]})
    group_targets = {
        group: max(
            (length for index, length in enumerate(input_lengths) if groups[index] == group),
            default=max_by_group[group] + seed_length,
        )
        for group in canonical
    }
    warmup_plan: list[dict[str, Any]] = []
    for group in sorted(canonical):
        for rank in range(scenario.dp_size):
            request_id = f"warmup:{group}:{rank}"
            target_tokens = max(group_targets[group], max_by_group[group] + seed_length)
            prompt, tokens, _, _ = _build_prompt_with_seed_retry(
                tokenizer, canonical[group], max_by_group[group], warm_seeds,
                request_id, group_pools[group], target_tokens,
                safe_ids, seed_length, seed + 6,
            )
            warmup_plan.append({
                "request_id": request_id,
                "group_id": group,
                "dp_rank": rank,
                "prompt": prompt,
                "input_tokens": len(tokens),
                "shared_prefix_tokens": max_by_group[group],
                "max_tokens": 1,
                "included_in_formal_statistics": False,
            })
            logger.info(
                "[prepare] warmup plan request_id=%s group=%s dp_rank=%d input_tokens=%d shared_prefix_tokens=%d",
                request_id, group, rank, len(tokens), max_by_group[group],
            )
    return warmup_plan


def _prepare_validation(
    solve: SolveResult,
    theory: TheorySummary,
    target_hit_rate: float,
    target_warning_pp: float,
) -> tuple[float, float, list[dict[str, Any]], str]:
    """Build warning-only validation diagnostics for prepared artifacts."""
    signed_difference_pp = (theory.global_hit_rate - target_hit_rate) * 100
    absolute_difference_pp = abs(signed_difference_pp)
    warnings: list[dict[str, Any]] = []
    if not solve.target_reachable:
        warnings.append({
            "code": "TARGET_UNREACHABLE",
            "requested_target_hit_rate": target_hit_rate,
            "reachable_min": solve.min_reachable_rate,
            "reachable_max": solve.max_reachable_rate,
        })
    if absolute_difference_pp > target_warning_pp:
        warnings.append({"code": "TARGET_DEVIATION", "difference_pp": absolute_difference_pp})
    if solve.trajectory_issues:
        warnings.append({
            "code": "TRAJECTORY_BEST_EFFORT",
            "strategy": solve.strategy,
            "issues": list(solve.trajectory_issues),
        })
    validation_status = "PASS" if not warnings else "PASS_WITH_WARNING"
    return signed_difference_pp, absolute_difference_pp, warnings, validation_status


def _build_prepared_analysis(
    scenario: Scenario,
    effective: dict[str, Any],
    solve: SolveResult,
    theory: TheorySummary,
    signed_difference_pp: float,
    absolute_difference_pp: float,
    warnings: list[dict[str, Any]],
    validation_status: str,
) -> dict[str, Any]:
    """Build the prepare-stage analysis document."""
    return {
        "schema_version": "1.0",
        "run_id": scenario.run_id,
        "status": "prepared",
        "requested_target_hit_rate": effective["prefix_cache"]["target_hit_rate"],
        "effective_target_hit_rate": solve.effective_hit_rate,
        "theoretical_hit_rate": theory.global_hit_rate,
        "trajectory": {
            "strategy": solve.strategy,
            "status": solve.trajectory_status,
            "issues": list(solve.trajectory_issues),
        },
        "target_difference_pp": absolute_difference_pp,
        "target_signed_difference_pp": signed_difference_pp,
        "target_absolute_difference_pp": absolute_difference_pp,
        "validation": {
            "status": validation_status,
            "target_reachable": solve.target_reachable,
            "warning_only": True,
            "affects_exit_code": False,
        },
        "theory": {
            "input_tokens": theory.total_input_tokens,
            "hit_tokens": theory.total_hit_tokens,
            "groups": theory.group_stats,
            "dp": theory.dp_stats,
        },
        "warnings": warnings,
    }


def _build_prepared_manifest(
    *,
    scenario: Scenario,
    effective: dict[str, Any],
    corpus_cfg: dict[str, Any],
    tokenizer: Any,
    input_lengths: list[int],
    output_lengths: list[int],
    theory: TheorySummary,
    solve: SolveResult,
    canonical: dict[str, CanonicalPrefix],
    max_by_group: dict[str, int],
    minimum_non_shared_length: int,
    validation_status: str,
    signed_difference_pp: float,
    absolute_difference_pp: float,
    warmup_plan: list[dict[str, Any]],
    paths: ArtifactPaths,
) -> dict[str, Any]:
    """Build the auditable prepare-stage Manifest without persisting secrets."""
    manifest_effective = copy.deepcopy(effective)
    configured_api_key = bool(manifest_effective["service"].pop("api_key", ""))
    manifest_effective["service"]["api_key_configured"] = configured_api_key
    logger.info("[prepare] configured_api_key=%s", configured_api_key)
    row_seed_tokens = theory.rows[0].seed_tokens if theory.rows else 0
    return {
        "schema_version": "1.0",
        "plugin_version": __version__,
        "benchmark_mode": "text",
        "status": "prepared",
        "run_id": scenario.run_id,
        "scenario_path": str(scenario.source_path),
        "scenario_sha256": sha256_file(scenario.source_path),
        "effective_config": manifest_effective,
        "effective_config_sha256": _sha256_json(manifest_effective),
        "corpus_sha256": sha256_file(Path(corpus_cfg["path"])),
        "tokenizer": _tokenizer_manifest(tokenizer, effective, scenario.block_size),
        "requests": {
            "count": len(input_lengths),
            "total_input_tokens": theory.total_input_tokens,
            "input_length_summary": _length_summary(input_lengths),
            "output_length_summary": _length_summary(output_lengths),
        },
        "prefix_cache": {
            "mode": scenario.cache_mode,
            "requested_target_hit_rate": effective["prefix_cache"]["target_hit_rate"],
            "effective_target_hit_rate": solve.effective_hit_rate,
            "theoretical_hit_rate": theory.global_hit_rate,
            "reachable_min": solve.min_reachable_rate,
            "reachable_max": solve.max_reachable_rate,
            "target_reachable": solve.target_reachable,
            "minimum_non_shared_length": minimum_non_shared_length,
            "adjusted": solve.adjusted,
            "reason": solve.reason,
            "validation_status": validation_status,
            "target_signed_difference_pp": signed_difference_pp,
            "target_absolute_difference_pp": absolute_difference_pp,
            "trajectory": {
                "strategy": solve.strategy,
                "status": solve.trajectory_status,
                "issues": list(solve.trajectory_issues),
            },
        },
        "groups": {
            group: {
                "canonical_prefix_sha256": item.sha256,
                "canonical_prefix_tokens": len(item.token_ids),
                "max_shared_prefix_tokens": max_by_group[group],
                "gsm_indices": list(item.gsm_indices),
                "gsm_question_sha256": list(item.gsm_hashes),
                "reachable_min": solve.group_reachability[group]["min_reachable_rate"],
                "reachable_max": solve.group_reachability[group]["max_reachable_rate"],
                "theoretical_hit_rate": theory.group_stats[group]["hit_rate"],
                **({"boundary_repairs": list(item.boundary_repairs)} if item.boundary_repairs else {}),
            }
            for group, item in canonical.items()
        },
        "dp": {
            "size": scenario.dp_size,
            "cold_route_strategy": "group_round_robin" if scenario.cache_mode == "cold" else None,
        },
        "warmup": {
            "enabled": scenario.cache_mode == "warmup",
            "plan": warmup_plan,
        },
        "divergence": {
            "strategy": "globally_unique_seed_block" if row_seed_tokens else "none_full_prompt_shared",
            "unique_request_blocks": len({row.seed_sha256 for row in theory.rows}) if row_seed_tokens else 1,
            "request_count": len(input_lengths),
            "collision_status": "pass" if row_seed_tokens else "disabled",
        },
        "artifacts": {
            "full": {
                "name": paths.full.name,
                "path": str(paths.full.resolve()),
                "rows": len(input_lengths),
                "bytes": paths.full.stat().st_size,
                "sha256": sha256_file(paths.full),
            },
            "requests": {
                "name": paths.requests.name,
                "path": str(paths.requests.resolve()),
                "rows": len(input_lengths),
                "bytes": paths.requests.stat().st_size,
                "sha256": sha256_file(paths.requests),
            },
            "analysis": {
                "name": paths.analysis.name,
                "path": str(paths.analysis.resolve()),
                "bytes": paths.analysis.stat().st_size,
                "sha256_at_prepare": sha256_file(paths.analysis),
            },
        },
    }


def _write_prepared_manifest(
    paths: ArtifactPaths,
    manifest: dict[str, Any],
    overwrite: bool,
    scenario: Scenario,
) -> None:
    """Persist a Manifest, upgrading a matching inspect Manifest in place."""
    manifest_overwrite = overwrite
    if paths.manifest.is_file() and not overwrite:
        try:
            existing_manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_manifest = {}
        manifest_overwrite = (
            existing_manifest.get("status") == "inspected"
            and existing_manifest.get("run_id") == scenario.run_id
            and existing_manifest.get("scenario_sha256") == manifest["scenario_sha256"]
        )
        if manifest_overwrite:
            logger.info("[prepare] upgrading inspect Manifest in place: %s", paths.manifest)
    write_json(paths.manifest, manifest, manifest_overwrite)


def prepare_scenario(
    path: Path | str,
    overwrite: bool | None = None,
    tokenizer_loader: Callable[[Scenario], Any] | None = None,
    progress: Callable[[int, int], None] | None = None,
    execution_timestamp: str | None = None,
) -> ArtifactPaths:
    """准备阶段：从场景配置生成全部请求工件（full/requests/manifest/analysis）。

    流程：解析配置 → 生成输入/输出长度、分组 → 应用 group override → 排序 →
    cold 路由 → 求解共享前缀 → 构造 canonical 前缀与每条 prompt → 理论命中率模拟 →
    落盘工件并校验。整个过程不发任何网络请求。
    """
    logger.info("[prepare] prepare_scenario path=%s overwrite=%s tokenizer_loader=%s", path, overwrite, tokenizer_loader)
    scenario = with_execution_timestamp(load_scenario(path), execution_timestamp or new_execution_timestamp())
    logger.info("[prepare] scenario run_id=%s random_seed=%d cache_mode=%s dp_size=%d block_size=%d output_dir=%s source_path=%s", scenario.run_id, scenario.random_seed, scenario.cache_mode, scenario.dp_size, scenario.block_size, scenario.output_dir, scenario.source_path)
    effective = scenario.to_effective_dict()
    logger.info("[prepare] effective keys=%s", sorted(effective))
    overwrite = effective["run"].get("overwrite", False) if overwrite is None else overwrite
    request_cfg = effective["requests"]
    pc_cfg = effective["prefix_cache"]
    corpus_cfg = effective["corpus"]
    logger.info(
        "[prepare] overwrite=%s requests=%d input_mode=%s output_mode=%s cache_mode=%s corpus_path=%s corpus_field=%s selection_mode=%s",
        overwrite, request_cfg["count"], request_cfg["input_length"]["mode"],
        request_cfg["output_length"]["mode"], pc_cfg["mode"], corpus_cfg["path"],
        corpus_cfg["field"], corpus_cfg["selection"]["mode"],
    )
    count = request_cfg["count"]
    seed = scenario.random_seed
    logger.info("[prepare] count=%d seed=%d", count, seed)
    # 阶段1：生成长度、分组、顺序、cold 路由，并求解共享前缀。
    input_lengths, output_lengths, groups, ranks, lanes, solve = _plan_request_shape(scenario, effective)
    logger.info(
        "[prepare] planned requests=%d input_min=%d input_max=%d input_total=%d output_min=%d output_max=%d group_distribution=%s",
        count, min(input_lengths), max(input_lengths), sum(input_lengths), min(output_lengths), max(output_lengths),
        dict(Counter(groups)),
    )
    records = load_gsm8k(Path(corpus_cfg["path"]), corpus_cfg["field"])
    logger.info("[prepare] records=%d", len(records))
    # 阶段2：按每个组的 corpus override 构造独立语料池。
    overrides = pc_cfg["groups"].get("overrides", {})
    logger.info("[prepare] override_groups=%s", sorted(overrides))
    group_pools = _build_group_pools(
        records, groups, overrides, corpus_cfg["selection"], seed,
    )
    seed_length = scenario.block_size * pc_cfg["seed_blocks"]
    minimum_non_shared_length = pc_cfg["minimum_non_shared_length"]
    logger.info(
        "[prepare] seed_length=%d minimum_non_shared_length=%d solve "
        "prefixes_count=%d prefix_min=%d prefix_max=%d prefix_preview=%s (first 5) "
        "requested_hit_tokens=%d effective_hit_tokens=%d effective_hit_rate=%.4f "
        "min_reachable_rate=%.4f max_reachable_rate=%.4f target_reachable=%s "
        "adjusted=%s reason=%s",
        seed_length, minimum_non_shared_length, len(solve.shared_prefix_tokens),
        min(solve.shared_prefix_tokens), max(solve.shared_prefix_tokens),
        solve.shared_prefix_tokens[:5], solve.requested_hit_tokens, solve.effective_hit_tokens,
        solve.effective_hit_rate, solve.min_reachable_rate, solve.max_reachable_rate,
        solve.target_reachable, solve.adjusted, solve.reason,
    )
    prefix_lengths: dict[str, set[int]] = {}
    for group, prefix in zip(groups, solve.shared_prefix_tokens):
        prefix_lengths.setdefault(group, set()).add(prefix)
    max_by_group = {group: max(lengths) for group, lengths in prefix_lengths.items()}
    group_sources: dict[str, Sequence[GSMRecord]] = {
        group: group_pools[group] for group in sorted(set(groups))
    }
    logger.info(
        "[prepare] max_by_group=%s group_sources sizes=%s suffix_mode=%s",
        max_by_group, {group: len(pool) for group, pool in group_sources.items()},
        corpus_cfg.get("suffix_mode", "records"),
    )
    # 阶段6：加载 tokenizer，为每个组构造 canonical 前缀并选出边界安全的 seed token。
    tokenizer = (tokenizer_loader or _tokenizer_loader)(scenario)
    logger.info("[prepare] tokenizer=%s vocab_size=%d", f"{tokenizer.__class__.__module__}.{tokenizer.__class__.__qualname__}", len(tokenizer))
    safe_ids = find_boundary_safe_token_ids(tokenizer, max(2, min(64, len(tokenizer))))
    canonical = build_canonical_prefixes(
        tokenizer, group_sources, max_by_group, scenario.block_size,
        prefix_lengths={group: sorted(lengths) for group, lengths in prefix_lengths.items()},
        safe_ids=safe_ids,
    )
    logger.info("[prepare] canonical=%s", {group: {"sha256": item.sha256, "tokens": len(item.token_ids), "source_count": len(item.gsm_indices), "source_preview": item.gsm_indices[:5], "boundary_repairs": len(item.boundary_repairs)} for group, item in canonical.items()})
    source_case_tokens = (
        _source_case_tokens_by_group(tokenizer, canonical, group_pools)
        if corpus_cfg.get("suffix_mode") == "source_tail"
        else None
    )
    logger.info("[prepare] safe_ids count=%d safe_ids=%s", len(safe_ids), safe_ids)
    # 阶段7：为每条请求生成唯一 seed，再按 shared_prefix + seed + 自然后缀拼 prompt。
    request_ids, request_random_seeds, seeds = _build_request_seed_material(
        tokenizer, safe_ids, count, seed_length, seed,
    )
    plans, corpus_token_cache = _generate_request_plans(
        tokenizer, canonical, group_pools, solve, groups, ranks, lanes,
        input_lengths, output_lengths, request_ids, request_random_seeds,
        seeds, safe_ids, seed_length, progress, source_case_tokens,
    )
    warm_watermarks = max_by_group if scenario.cache_mode == "warmup" else None
    logger.info("[prepare] warm_watermarks=%s", warm_watermarks)
    # 阶段8：按缓存水位模拟理论命中率，并生成 full/requests 行。
    theory = simulate_theory(plans, scenario.cache_mode, warm_watermarks)
    logger.info(
        "[prepare] theory total_input_tokens=%d total_hit_tokens=%d "
        "global_hit_rate=%.4f group_stats=%s dp_stats=%s",
        theory.total_input_tokens, theory.total_hit_tokens,
        theory.global_hit_rate, theory.group_stats, theory.dp_stats,
    )
    full_rows = [
        row.to_dict() | {
            "theoretical_hit_rate": row.theoretical_hit_tokens / row.actual_input_tokens if row.actual_input_tokens else 0.0,
            "divergence_block_sha256": row.seed_sha256,
            "divergence_unique": seed_length > 0,
            "collision_status": "pass" if seed_length else "disabled",
        }
        for row in theory.rows
    ]
    request_output_key = effective["output"]["output_key"]
    request_rows = _minimal_request_rows(theory, request_output_key)
    logger.info(
        "[prepare] full_rows=%d request_rows=%d first_request_id=%s first_question_chars=%d token_cache_entries=%d",
        len(full_rows), len(request_rows), full_rows[0]["request_id"],
        len(full_rows[0]["question"]), len(corpus_token_cache),
    )
    paths = artifact_paths(scenario.output_dir, scenario.run_id)
    logger.info("[prepare] paths full=%s requests=%s manifest=%s analysis=%s", paths.full, paths.requests, paths.manifest, paths.analysis)
    # 阶段9：落盘 full/requests 工件，并在 warmup 模式下生成预热计划。
    write_jsonl(paths.full, full_rows, overwrite)
    write_jsonl(paths.requests, request_rows, overwrite)
    warmup_plan = _build_warmup_plan(
        scenario, tokenizer, canonical, max_by_group,
        safe_ids, seed_length, seed,
        input_lengths, groups, group_pools,
    )
    # 阶段10：生成告警（目标不可达 / 命中率偏差）并写 analysis.json。
    signed_difference_pp, absolute_difference_pp, warnings, validation_status = _prepare_validation(
        solve, theory, pc_cfg["target_hit_rate"],
        effective["validation"]["target_warning_pp"],
    )
    logger.info(
        "[prepare] signed_difference_pp=%.4f absolute_difference_pp=%.4f "
        "warnings=%s validation_status=%s",
        signed_difference_pp, absolute_difference_pp, warnings, validation_status,
    )
    analysis = _build_prepared_analysis(
        scenario, effective, solve, theory, signed_difference_pp,
        absolute_difference_pp, warnings, validation_status,
    )
    logger.info("[prepare] analysis status=%s theoretical_hit_rate=%.6f validation=%s path=%s", analysis["status"], theory.global_hit_rate, validation_status, paths.analysis)
    write_json(paths.analysis, analysis, overwrite)
    manifest = _build_prepared_manifest(
        scenario=scenario, effective=effective, corpus_cfg=corpus_cfg,
        tokenizer=tokenizer, input_lengths=input_lengths, output_lengths=output_lengths,
        theory=theory, solve=solve, canonical=canonical, max_by_group=max_by_group,
        minimum_non_shared_length=minimum_non_shared_length,
        validation_status=validation_status, signed_difference_pp=signed_difference_pp,
        absolute_difference_pp=absolute_difference_pp, warmup_plan=warmup_plan, paths=paths,
    )
    logger.info("[prepare] manifest status=%s requests=%d groups=%d path=%s", manifest["status"], count, len(canonical), paths.manifest)
    _write_prepared_manifest(paths, manifest, overwrite, scenario)
    validate_artifacts(paths.manifest)
    logger.info("[prepare] prepare_scenario done paths=%s", {key: str(value) for key, value in paths.__dict__.items()})
    return paths


def inspect_scenario(path: Path | str, tokenizer_loader: Callable[[Scenario], Any] | None = None) -> dict[str, Any]:
    """Return a tokenizer-free theoretical plan without generating prompts.

    Content selection, canonical-prefix round trips and artifact generation are
    intentionally deferred to ``prepare``.  Inspect still uses the exact same
    length/group/order/route solver, so its reachability numbers match prepare.
    ``tokenizer_loader`` is deprecated and ignored for source compatibility.
    """
    if tokenizer_loader is not None:
        python_warnings.warn(
            "inspect_scenario(tokenizer_loader=...) is deprecated and ignored; "
            "pass tokenizer_loader to prepare_scenario for content validation",
            DeprecationWarning,
            stacklevel=2,
        )
    logger.info("[inspect] inspect_scenario path=%s", path)
    scenario = load_scenario(path)
    logger.info("[inspect] scenario run_id=%s cache_mode=%s dp_size=%d block_size=%d source_path=%s", scenario.run_id, scenario.cache_mode, scenario.dp_size, scenario.block_size, scenario.source_path)
    effective = scenario.to_effective_dict()
    input_lengths, output_lengths, groups, ranks, _, solve = _plan_request_shape(scenario, effective)
    group_counts: dict[str, int] = {}
    dp_counts: dict[str, int] = {}
    for group, rank in zip(groups, ranks):
        group_counts[group] = group_counts.get(group, 0) + 1
        if rank is not None:
            key = str(rank)
            dp_counts[key] = dp_counts.get(key, 0) + 1
    result = {
        "run_id": scenario.run_id,
        "mode": scenario.cache_mode,
        "requested_target_hit_rate": effective["prefix_cache"]["target_hit_rate"],
        "effective_target_hit_rate": solve.effective_hit_rate,
        "theoretical_hit_rate": solve.effective_hit_rate,
        "reachable_min": solve.min_reachable_rate,
        "reachable_max": solve.max_reachable_rate,
        "target_reachable": solve.target_reachable,
        "trajectory": {
            "strategy": solve.strategy,
            "status": solve.trajectory_status,
            "issues": list(solve.trajectory_issues),
        },
        "group_reachability": {
            group: {
                "reachable_min": value["min_reachable_rate"],
                "reachable_max": value["max_reachable_rate"],
            }
            for group, value in solve.group_reachability.items()
        },
        "groups": group_counts,
        "input_tokens": _length_summary(input_lengths) | {"total": sum(input_lengths)},
        "output_tokens": _length_summary(output_lengths) | {"total": sum(output_lengths)},
        "dp_route_counts": dp_counts,
        "sends_requests": False,
        "planning_only": True,
        "content_validation_deferred_to_prepare": True,
    }
    logger.info("[inspect] result=%s", json.dumps(result, ensure_ascii=False))
    return result

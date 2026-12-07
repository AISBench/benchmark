#!/usr/bin/env python3
"""Assert offline Prefix Cache smoke artifacts (inspect/prepare/analyze/order/suffix)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def check_inspect(args, errors: list[str]) -> None:
    data = _json(Path(args.json))
    if data.get("planning_only") is not True:
        errors.append(f"inspect.planning_only={data.get('planning_only')!r}，预期 true")
    if data.get("sends_requests") is not False:
        errors.append(f"inspect.sends_requests={data.get('sends_requests')!r}，预期 false")
    if not (data.get("theoretical_hit_rate") or 0) > 0:
        errors.append("inspect.theoretical_hit_rate 必须大于 0")
    if args.dps:
        expected = {str(rank) for rank in range(args.dps)}
        counts = data.get("dp_route_counts") or {}
        if set(counts) != expected:
            errors.append(f"inspect.dp_route_counts={sorted(counts)}，预期 {sorted(expected)}")
    manifest = _json(Path(args.manifest))
    if manifest.get("status") != "inspected":
        errors.append(f"manifest.status={manifest.get('status')!r}，预期 inspected")


def check_prepare(args, errors: list[str]) -> None:
    manifest = _json(Path(args.manifest))
    if manifest.get("status") != "prepared":
        errors.append(f"manifest.status={manifest.get('status')!r}，预期 prepared")
    count = (manifest.get("requests") or {}).get("count")
    if args.rows is not None and count != args.rows:
        errors.append(f"manifest.requests.count={count}，预期 {args.rows}")
    if args.groups is not None and len(manifest.get("groups") or {}) != args.groups:
        errors.append(f"manifest.groups 数量={len(manifest.get('groups') or {})}，预期 {args.groups}")
    analysis = _json(Path(manifest["artifacts"]["analysis"]["path"]))
    if args.warning:
        codes = {item.get("code") for item in analysis.get("warnings") or []}
        if args.warning not in codes:
            errors.append(f"analysis.warnings 缺少 {args.warning}，实际 {sorted(codes)}")
    theory = analysis.get("theoretical_hit_rate")
    if args.min_theory is not None and not (theory or 0) >= args.min_theory:
        errors.append(f"theoretical_hit_rate={theory}，预期 >= {args.min_theory}")
    if args.max_theory is not None and not (theory or 0) <= args.max_theory:
        errors.append(f"theoretical_hit_rate={theory}，预期 <= {args.max_theory}")
    if args.output_key:
        rows = _rows(Path(manifest["artifacts"]["requests"]["path"]))
        expected_fields = ["question", "answer", args.output_key]
        for index, row in enumerate(rows):
            if list(row) != expected_fields:
                errors.append(f"requests 行 {index} 字段={list(row)}，预期 {expected_fields}")
                break
    if args.dual_corpus_tail:
        rows = _rows(Path(manifest["artifacts"]["full"]["path"]))
        for index, row in enumerate(rows):
            if row.get("natural_suffix_tokens", 0) <= 0:
                errors.append(f"full 行 {index} natural_suffix_tokens={row.get('natural_suffix_tokens')}")
                break
            if not row.get("gsm_indices"):
                errors.append(f"full 行 {index} 缺少 gsm_indices")
                break


def check_analyze(args, errors: list[str]) -> None:
    analysis = _json(Path(args.analysis))
    if analysis.get("status") != "analyzed":
        errors.append(f"analysis.status={analysis.get('status')!r}，预期 analyzed")
    actual = analysis.get("actual") or {}
    if (actual.get("global_queries") or 0) <= 0:
        errors.append("actual.global_queries 必须大于 0")
    rate = actual.get("global_hit_rate")
    if rate is None or not math.isclose(rate, args.hit_rate, abs_tol=1e-6):
        errors.append(f"actual.global_hit_rate={rate}，预期 {args.hit_rate}")


def check_negative(args, errors: list[str]) -> None:
    if args.exit_code != args.expect_exit:
        errors.append(f"退出码={args.exit_code}，预期 {args.expect_exit}")
    stderr = Path(args.stderr).read_text(encoding="utf-8", errors="ignore") if Path(args.stderr).is_file() else ""
    if args.expect_message not in stderr:
        errors.append(f"stderr 未包含 {args.expect_message!r}")


def check_order(args, errors: list[str]) -> None:
    """按 full.jsonl 原始行序逐 lane 校验，避免重排掩盖写出顺序错误。"""
    rows = _rows(Path(args.full))
    if not rows:
        errors.append("full.jsonl 为空")
        return
    lanes: dict[tuple, tuple[int, int]] = {}
    for index, row in enumerate(rows):
        lane = (row.get("group_id"), row.get("dp_rank"))
        last_seq, last_input = lanes.get(lane, (-1, -1))
        seq = row.get("lane_sequence")
        if seq is None or seq != last_seq + 1:
            errors.append(
                f"full 行 {index} lane {lane} lane_sequence={seq}，"
                f"预期按文件顺序为 {last_seq + 1}"
            )
            return
        input_tokens = row.get("target_input_tokens") or 0
        if input_tokens < last_input:
            errors.append(
                f"full 行 {index} lane {lane} target_input_tokens={input_tokens}，"
                f"小于前一条 {last_input}，违反 input_len_asc"
            )
            return
        lanes[lane] = (seq, input_tokens)


def check_groups(args, errors: list[str]) -> None:
    """校验 groups_overrides 用例：权重分配与组级覆盖确实生效。"""
    rows = _rows(Path(args.full))
    if not rows:
        errors.append("full.jsonl 为空")
        return
    counts = {"group-0": 3, "group-1": 2, "group-2": 1}
    seen = {group: 0 for group in counts}
    for index, row in enumerate(rows):
        group = row.get("group_id")
        if group not in counts:
            errors.append(f"full 行 {index} 出现未知 group_id={group!r}")
            continue
        seen[group] += 1
        if group == "group-0" and row.get("target_input_tokens") != 96:
            errors.append(
                f"group-0 覆盖未生效: target_input_tokens={row.get('target_input_tokens')}, 预期 96"
            )
        if group == "group-1" and row.get("max_tokens") != 12:
            errors.append(f"group-1 覆盖未生效: max_tokens={row.get('max_tokens')}, 预期 12")
        if group == "group-2":
            indices = set(row.get("gsm_indices") or [])
            if not indices or not indices.issubset({0, 1}):
                errors.append(f"group-2 corpus_selection 未生效: gsm_indices={sorted(indices)}")
    if seen != counts:
        errors.append(f"组权重分配不符: 实际 {seen}, 预期 {counts}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("inspect", "prepare", "analyze", "negative", "order", "suffix", "groups"))
    parser.add_argument("--json", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--dps", type=int, default=0)
    parser.add_argument("--rows", type=int, default=None)
    parser.add_argument("--groups", type=int, default=None)
    parser.add_argument("--output-key")
    parser.add_argument("--warning")
    parser.add_argument("--min-theory", type=float)
    parser.add_argument("--max-theory", type=float)
    parser.add_argument("--dual-corpus-tail", action="store_true")
    parser.add_argument("--hit-rate", type=float, default=0.5)
    parser.add_argument("--exit-code", type=int, default=0)
    parser.add_argument("--expect-exit", type=int, default=2)
    parser.add_argument("--stderr", type=Path)
    parser.add_argument("--expect-message", default="")
    args = parser.parse_args()

    errors: list[str] = []
    handler = {
        "inspect": check_inspect,
        "prepare": check_prepare,
        "analyze": check_analyze,
        "negative": check_negative,
        "order": check_order,
        "suffix": check_prepare,
        "groups": check_groups,
    }[args.kind]
    handler(args, errors)

    if errors:
        for message in errors:
            print(f"[ERROR] {message}")
        return 1
    print(f"[SUCCESS] offline prefix cache check passed: {args.kind}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

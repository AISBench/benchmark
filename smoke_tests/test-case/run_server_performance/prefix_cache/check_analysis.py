#!/usr/bin/env python3
"""Assert the Prefix Cache smoke run produced the expected analysis artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REQUIRED_PHASES = {"precheck", "reset", "baseline", "formal", "after"}
LOG_MARKERS = ("phase=reset", "query_delta=", "hit_delta=")


def _latest(root: Path, pattern: str) -> Path | None:
    matches = sorted(root.rglob(pattern), key=lambda path: path.stat().st_mtime)
    return matches[-1] if matches else None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--mode", required=True, choices=("cold", "warmup"))
    parser.add_argument("--warning-pp", type=float, default=20.0)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()

    errors: list[str] = []
    analysis_path = _latest(args.output_root, "*.analysis.json")
    if analysis_path is None:
        print("[ERROR] 未找到 analysis.json")
        return 1
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))

    if analysis.get("status") != "complete":
        errors.append(f"analysis.status={analysis.get('status')!r}，预期 complete")

    phases = set((analysis.get("runtime") or {}).get("phases") or [])
    required = set(REQUIRED_PHASES)
    if args.mode == "warmup":
        required.add("warmup")
    missing = sorted(required - phases)
    if missing:
        errors.append(f"runtime.phases 缺少阶段: {missing}")

    actual = analysis.get("actual") or {}
    queries = actual.get("global_queries") or 0
    hit_rate = actual.get("global_hit_rate")
    if queries <= 0:
        errors.append("actual.global_queries 必须大于 0")
    if args.mode == "cold" and not (hit_rate or 0) > 0:
        errors.append(f"cold 用例 actual.global_hit_rate={hit_rate}，预期大于 0")
    if args.mode == "warmup":
        signed = analysis.get("theory_actual_signed_difference_pp")
        if (hit_rate or 0) <= 0:
            errors.append(f"warmup 用例 actual.global_hit_rate={hit_rate}，预期大于 0")
        if signed is None:
            errors.append("warmup 用例缺少 theory_actual_signed_difference_pp")
        elif signed < -args.warning_pp:
            errors.append(
                "warmup 用例实际命中率低于理论值超过阈值: "
                f"signed_difference_pp={signed}, threshold_pp={args.warning_pp}"
            )

    if args.log is not None:
        log_text = args.log.read_text(encoding="utf-8", errors="ignore") if args.log.is_file() else ""
        if not log_text:
            errors.append(f"未找到运行日志: {args.log}")
        else:
            if "Traceback" in log_text:
                errors.append("运行日志出现 Traceback")
            for marker in LOG_MARKERS:
                if marker not in log_text:
                    errors.append(f"运行日志缺少标记: {marker}")

    if errors:
        for message in errors:
            print(f"[ERROR] {message}")
        return 1
    print(
        f"[SUCCESS] {args.mode} prefix cache case passed: "
        f"queries={queries}, hit_rate={hit_rate}, "
        f"analysis={analysis_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

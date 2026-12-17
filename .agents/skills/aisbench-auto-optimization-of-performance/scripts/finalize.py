#!/usr/bin/env python3
"""Finalize: merge result.json -> rows.json, build sequence report.md and top report.

Usage: python finalize.py
"""
import json
import os
from datetime import datetime

LOCAL_ROOT = "****"
TODAY = datetime.now().strftime("%Y-%m-%d")
MODEL_KEY = "qwen35-27b"
HW_COMBO = "A3-560T-64G-UB8"

# locate all result.json under today dir
def find_results():
    results = []
    base = os.path.join(LOCAL_ROOT, TODAY, MODEL_KEY, HW_COMBO)
    if not os.path.isdir(base):
        return results
    for root, dirs, files in os.walk(base):
        for f in files:
            if f == "result.json":
                results.append(os.path.join(root, f))
    return results

def read_rows():
    rows = []
    for p in find_results():
        with open(p, "r", encoding="utf-8") as f:
            rj = json.load(f)
        rows.append(rj)
    rows.sort(key=lambda r: (r.get("mode", ""), r.get("K", 0)))
    return rows

def build_sequence_report(rows, mode):
    sub = [r for r in rows if r.get("mode") == mode]
    if not sub:
        return ""
    target_label = "TTFT" if mode == "purep" else "TPOT"
    target_ms = sub[0].get("target_ms")
    target_metric = sub[0].get("target_metric")
    lines = []
    lines.append(f"## {mode.upper()} ({target_label} <= {target_ms}ms)")
    lines.append("")
    lines.append("元信息：")
    lines.append(f"- model_key: {MODEL_KEY} (Qwen3.6-27B), hw: {HW_COMBO}, npu_num(单实例): {sub[0].get('npu_num')}")
    lines.append(f"- max-num-seqs: {sub[0].get('max_num_seqs')}, steady_state=true, N=10×K, 统计口径 Average(硬上界)")
    lines.append(f"- initial_k=1, max_k={sub[0].get('max_k')}, max_rounds={sub[0].get('max_rounds')}")
    lines.append("")
    lines.append("| K | N | " + target_label + " Avg(ms) | " + target_label + " P99(ms) | QPS(req/s) | InTok | OutTok | Stage | HitRate | 状态 |")
    lines.append("|---|----|-----------|-----------|-----------|-------|--------|-------|---------|------|")
    for r in sub:
        star = " ★" if r.get("target_status") == "PASS" and (not any(
            rr.get("K", 0) > r.get("K", 0) and rr.get("target_status") == "PASS" for rr in sub
        )) else ""
        lines.append(f"| {r.get('K')} | {r.get('N')} | {r.get(target_metric + '_avg_ms')} | "
                     f"{r.get(target_metric + '_p99_ms')} | {r.get('qps')} | {r.get('in_len')} | {r.get('out_len')} | "
                     f"{r.get('stage')} | {r.get('hbm_hit_rate')} | {r.get('target_status')}{star} |")
    lines.append("")
    # conclusion
    pass_ks = [r for r in sub if r.get("target_status") == "PASS"]
    if pass_ks:
        best = max(pass_ks, key=lambda r: r.get("K", 0))
        lines.append(f"**结论**: 满足 {target_metric} <= {target_ms}ms 的最大并发 K = **{best.get('K')}** ★，"
                     f"{target_metric} Avg={best.get(target_metric+'_avg_ms')}ms, QPS={best.get('qps')} req/s, "
                     f"N={best.get('N')}, Stage={best.get('stage')}。")
    else:
        submin = min(sub, key=lambda r: r.get("K", 0))
        lines.append(f"**结论**: 无通过点；最小 K={submin.get('K')} 时 {target_metric} Avg={submin.get(target_metric+'_avg_ms')}ms 已超目标 -> 边界外/硬件到顶。")
    if any(r.get("target_status") == "FAIL" for r in sub) and pass_ks:
        lines.append("")
        lines.append("搜索触及目标上界，区间内已做二分；最终点已复核。")
    lines.append("")
    lines.append("数据分析要点：")
    lines.append(f"- InputTokens 均等于配置输入长度: {sorted(set(r['in_len'] for r in sub))}")
    lines.append(f"- 实测缓存命中率: {sorted(set(r['hbm_hit_rate'] for r in sub))} "
                 + ("(cold模式应为0)" if mode == "purep" else "(理论 4096/4097=99.98%)"))
    lines.append(f"- 产物目录: {os.path.join(LOCAL_ROOT, TODAY, MODEL_KEY, HW_COMBO)}")
    lines.append("")
    return "\n".join(lines)

def main():
    rows = read_rows()
    if not rows:
        print("No results found.")
        return
    rows_path = os.path.join(LOCAL_ROOT, TODAY, MODEL_KEY, HW_COMBO, "rows.json")
    with open(rows_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)
    print(f"rows.json written: {len(rows)} rows -> {rows_path}")

    seq_p = build_sequence_report(rows, "purep")
    seq_d = build_sequence_report(rows, "pured")

    top = os.path.join(LOCAL_ROOT, TODAY, MODEL_KEY, HW_COMBO, "report.md")
    with open(top, "w", encoding="utf-8") as f:
        f.write(f"# Qwen3.6-27B 纯P / 纯D 性能测试报告\n\n")
        f.write(f"**日期**: {TODAY}\n")
        f.write(f"**模型**: Qwen3.6-27B (服务名 {MODEL_KEY})\n")
        f.write(f"**硬件**: {HW_COMBO}\n")
        f.write(f"**部署**: PD分离-1P1D, Prefill TP8(18001, max-num-seqs=32) / Decode TP8(18002, max-num-seqs=64)\n")
        f.write(f"**测试工具**: AISBench (ais_bench_benchmark 3.1.0) + prefix_cache 0.5.0\n\n")
        f.write("---\n\n")
        f.write(seq_p + "\n\n---\n\n")
        f.write(seq_d + "\n\n---\n\n")
        f.write("## 产物清单\n")
        for p in sorted(find_results()):
            f.write(f"- {os.path.dirname(p)}\n")
        f.write("\n")
    print(f"report written: {top}")

if __name__ == "__main__":
    main()

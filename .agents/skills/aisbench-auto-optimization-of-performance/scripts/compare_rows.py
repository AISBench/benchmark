#!/usr/bin/env python3
"""Compare multiple rows.json / result.json sets into one diff table.

Usage:
  python compare_rows.py --rows <rows.json1> <rows.json2> ... --out compare.md
  python compare_rows.py --dirs <result_root1> <result_root2> ...   # each dir scanned for rows.json

Output: compare.md with per-mode tables; rows highlighted by model/date/kind.
"""
import argparse
import json
import os
import sys

def load_row_file(path):
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    # single result.json
    return [data]

def collect_rows(paths, dirs):
    rows = []
    for p in paths:
        src = os.path.basename(os.path.dirname(os.path.abspath(p)))
        for r in load_row_file(p):
            rows.append({"src": src, "row": r})
    for d in dirs:
        root_norm = os.path.normpath(d)
        root_name = os.path.basename(root_norm) or root_norm
        for dirpath, dirnames, filenames in os.walk(root_norm):
            dirnames.sort()
            rel = os.path.relpath(dirpath, root_norm)
            src = root_name if rel == "." else rel
            if "rows.json" in filenames:
                for r in load_row_file(os.path.join(dirpath, "rows.json")):
                    rows.append({"src": src, "row": r})
                # rows.json already summarizes child result.json files under this directory.
                dirnames[:] = []
                continue
            if "result.json" in filenames:
                for r in load_row_file(os.path.join(dirpath, "result.json")):
                    rows.append({"src": src, "row": r})
                dirnames[:] = []
    return rows

def fmt_hit(h):
    if h is None:
        return "-"
    if h == 0:
        return "0.00%"
    return f"{h*100:.2f}%"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="*", default=[])
    ap.add_argument("--dirs", nargs="*", default=[])
    ap.add_argument("--out", default="compare.md")
    args = ap.parse_args()

    rows = collect_rows(args.rows, args.dirs)
    if not rows:
        print("No rows found.")
        sys.exit(1)

    # group by mode then by source
    by_mode = {"purep": [], "pured": []}
    for item in rows:
        m = item["row"].get("mode", "?")
        by_mode.setdefault(m, []).append(item)

    lines = ["# 数据对比表", ""]
    for mode, meta_label in [("purep", "纯P (TTFT)"), ("pured", "纯D (TPOT)")]:
        items = by_mode.get(mode, [])
        if not items:
            continue
        lines.append(f"## {meta_label}")
        lines.append("")
        lines.append("| 来源 | K | N | Metric Avg(ms) | Metric P99(ms) | QPS | InTok | OutTok | Stage | HitRate | Status |")
        lines.append("|------|----|----|---------------|----------------|-----|-------|--------|-------|---------|--------|")
        for it in sorted(items, key=lambda x: (x["src"], x["row"].get("K", 0))):
            r = it["row"]
            metric = "TTFT" if mode == "purep" else "TPOT"
            lines.append(f"| {it['src']} | {r.get('K')} | {r.get('N')} | {r.get(metric+'_avg_ms')} | "
                         f"{r.get(metric+'_p99_ms')} | {r.get('qps')} | {r.get('in_len')} | {r.get('out_len')} | "
                         f"{r.get('stage')} | {fmt_hit(r.get('hbm_hit_rate'))} | {r.get('target_status')} |")
        lines.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"compare table written: {args.out}")

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Formal Qwen3.6-27B pure P / pure D test runner per skill.

Usage: python test_runner.py --mode purep|pured [--force-k N] [--block-size N]

- Pure P:  TTFT <= 5000ms, input 4096, output 1, cold cache, steady_state=true, N=10*K
- Pure D:  TPOT <= 20ms,  input 4097, output 2048, warmup cache 100%, steady_state=true, N=10*K
- Concurrent search: K from 1, x2 growth, max K = instance max-num-seqs (P:32, D:64),
  max rounds 12; binary search inside bracket; resumable via state file.
- Each K: run on remote container, fetch results, analyze locally, generate
  result.json + PNG + update report.md into fixed dir per skill 8.1.
"""
import argparse
import base64
import json
import os
import re
import shutil
import sys
import tarfile
import time
from datetime import datetime

HOST = "****"
PORT = 22
USER = "****"
PASSWORD = "****"
CONTAINER_NAME = "****"
BENCH_DIR = "****"
LOCAL_ROOT = "****"
TOKENIZER_PATH = "****"
CORPUS_PATH = "****"
MMMU_PARQUET_DIR = "****"
TODAY = datetime.now().strftime("%Y-%m-%d")

MODEL_KEY = "qwen35-27b"          # served model name (Qwen3.6-27B)
HW_COMBO = "A3-560T-64G-UB8"
CONTEXT_LEN = 133120
NPU_NUM = 8                        # single instance TP8
MAX_NUM_SEQS = {"purep": 32, "pured": 64}
TARGET_MS = {"purep": 5000.0, "pured": 20.0}
INPUT_LEN = {"purep": 4096, "pured": 4097}
OUTPUT_LEN = {"purep": 1, "pured": 2048}
STEADY = True
MAX_ROUNDS = 12
DEPLOY_SCRIPT = "****"
SERVICE_PORTS = {"purep": 18001, "pured": 18002}
DEFAULT_BLOCK_SIZE = 128
BLOCK_SIZE = None                  # explicit override if set; None = auto-detect from startup args -> default 128

import paramiko  # noqa: E402


def get_ssh():
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, PORT, USER, PASSWORD, look_for_keys=False, allow_agent=False)
    return ssh


def run_cmd(ssh, cmd, timeout=2400, desc="", quiet=False):
    if not quiet:
        print(f"\n=== {desc} ===", flush=True)
        print(f"$ {cmd[:200]}", flush=True)
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=timeout)
    rc = stdout.channel.recv_exit_status()
    out = stdout.read().decode("utf-8", errors="replace").strip()
    err = stderr.read().decode("utf-8", errors="replace").strip()
    if not quiet:
        if out:
            if len(out) > 4000:
                print(f"OUT:\n{out[:1500]}\n...\n{out[-1500:]}", flush=True)
            else:
                print(f"OUT:\n{out}", flush=True)
        if err:
            print(f"ERR:\n{err[:1000]}", flush=True)
    return rc, out, err


def write_json_to_container(ssh, data, container_path):
    json_str = json.dumps(data, indent=2)
    b64 = base64.b64encode(json_str.encode()).decode()
    cmd = f"docker exec {CONTAINER_NAME} bash -c 'echo {b64} | base64 -d > {container_path}'"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=30)
    rc = stdout.channel.recv_exit_status()
    return rc


def fetch_dir_tar(ssh, remote_dir, local_tar_path):
    """Stream container dir as tar into local file."""
    cmd = f"docker exec {CONTAINER_NAME} bash -c 'cd {remote_dir} && tar -cf - . 2>/dev/null'"
    stdin, stdout, stderr = ssh.exec_command(cmd, timeout=600)
    with open(local_tar_path, "wb") as f:
        while True:
            chunk = stdout.channel.recv(65536)
            if not chunk:
                break
            f.write(chunk)
    rc = stdout.channel.recv_exit_status()
    return rc


def extract_tar(local_tar_path, dest_dir):
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(local_tar_path, "r") as tf:
        tf.extractall(dest_dir)


def service_alive(ssh, mode):
    port = SERVICE_PORTS[mode]
    rc, out, _ = run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'curl -s -m 8 http://localhost:{port}/v1/models >/dev/null 2>&1 && echo OK || echo DOWN'",
        timeout=30, desc=f"Service check {port}", quiet=True)
    return "OK" in out


def restart_service(ssh, mode):
    print(f"!!! Service {SERVICE_PORTS[mode]} DOWN - restarting via {DEPLOY_SCRIPT}", flush=True)
    run_cmd(ssh, f"bash {DEPLOY_SCRIPT}", timeout=1800, desc="Restart deploy script")
    # wait for service ready
    for i in range(60):
        time.sleep(20)
        if service_alive(ssh, mode):
            # verify model id
            rc, out, _ = run_cmd(ssh,
                f"docker exec {CONTAINER_NAME} bash -c 'curl -s -m 8 http://localhost:{SERVICE_PORTS[mode]}/v1/models 2>/dev/null | head -c 300'",
                timeout=30, desc="Check model after restart", quiet=True)
            if "qwen35-27b" in out:
                print("Service restarted and ready.", flush=True)
                return True
    return False


def parse_block_size_from_cmdlines(cmdlines, port):
    """Extract --block-size from the cmdline of the instance listening on `port`."""
    port_pattern = re.compile(rf"(?:^|\s)--port(?:=|\s+){int(port)}(?:\s|$)")
    block_pattern = re.compile(r"(?:^|\s)--block-size(?:=|\s+)(\d+)(?:\s|$)")
    for raw in cmdlines:
        cmd = raw.replace("\x00", " ").strip()
        if not cmd or not port_pattern.search(cmd):
            continue
        match = block_pattern.search(cmd)
        if match:
            value = int(match.group(1))
            if value > 0:
                return value
    return None


def detect_block_size(ssh, mode):
    """Read --block-size from the target vLLM instance /proc/<pid>/cmdline inside container."""
    port = SERVICE_PORTS[mode]
    rc, out, _ = run_cmd(
        ssh,
        f"docker exec {CONTAINER_NAME} bash -c "
        "'for f in /proc/[0-9]*/cmdline; do tr \"\\0\" \" \" < \"$f\" 2>/dev/null; echo; done'",
        timeout=30,
        desc=f"Detect --block-size for {mode} (port {port})",
        quiet=True,
    )
    if rc != 0 or not out:
        return None
    return parse_block_size_from_cmdlines(out.splitlines(), port)


def resolve_block_size(ssh, mode, explicit_block_size=None):
    """Resolve block_size: explicit CLI > target startup args > explicit config > default 128."""
    if explicit_block_size is not None:
        if isinstance(explicit_block_size, bool) or not isinstance(explicit_block_size, int) or explicit_block_size <= 0:
            raise ValueError(f"--block-size must be a positive integer, got {explicit_block_size}")
        return explicit_block_size, "explicit_cli"
    detected = detect_block_size(ssh, mode)
    if detected is not None:
        return detected, "startup_args"
    if BLOCK_SIZE is not None:
        if isinstance(BLOCK_SIZE, bool) or not isinstance(BLOCK_SIZE, int) or BLOCK_SIZE <= 0:
            raise ValueError(f"BLOCK_SIZE must be a positive integer, got {BLOCK_SIZE}")
        return BLOCK_SIZE, "explicit_config"
    return DEFAULT_BLOCK_SIZE, "default_128"


def calc_theoretical_hit_rate(mode, input_len, block_size):
    """Compute theoretical token-level hit rate per skill §5.1."""
    if mode == "purep":
        return 0.0
    return ((input_len - 1) // block_size) * block_size / input_len


def make_scenario(mode, K, N, run_id, out_dir, block_size=DEFAULT_BLOCK_SIZE, random_seed=None):
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError(f"block_size must be a positive integer, got {block_size}")
    if random_seed is None:
        random_seed = int(time.time()) % 100000
    input_len = INPUT_LEN[mode]
    output_len = OUTPUT_LEN[mode]
    if mode == "purep":
        seed_blocks = input_len // block_size
        if seed_blocks < 1:
            raise ValueError(f"purep input_len={input_len} must be >= block_size={block_size}")
        return {
            "schema_version": "1.0",
            "run": {"run_id": run_id, "random_seed": random_seed, "output_dir": out_dir, "overwrite": True},
            "tokenizer": {"path": TOKENIZER_PATH, "block_size": block_size, "revision": None, "trust_remote_code": True},
            "corpus": {"path": CORPUS_PATH, "field": "question", "selection": {"mode": "random"}},
            "requests": {"count": N, "input_length": {"mode": "fixed", "value": input_len}, "output_length": {"mode": "fixed", "value": output_len}},
            "output": {"output_key": None},
            "prefix_cache": {
                "mode": "cold", "target_hit_rate": 0.0, "seed_blocks": seed_blocks,
                "minimum_non_shared_length": input_len,
                "groups": {"count": 1, "assignment": {"mode": "uniform"}, "overrides": {}},
                "order": {"strategy": "interleave"}
            },
            "service": {
                "inference_url": "http://localhost:18001/v1/completions",
                "metrics_url": "http://localhost:18001/metrics",
                "reset_url": "http://localhost:18001/reset_prefix_cache",
                "model": "qwen35-27b", "dp_size": 1, "assume_empty_cache": True,
                "engine_label_map": {}, "timeout_seconds": 600, "api_key": "", "poll_interval_seconds": 5.0
            },
            "validation": {"target_warning_pp": 1.0, "actual_warning_pp": 5.0},
            "aisbench": {
                "config": f"{BENCH_DIR}/plugins/prefix_cache/config_examples/prefix_cache_perf.py",
                "work_dir": f"{out_dir}/aisbench",
                "extra_args": {"--num-warmups": 0},
                "dataset": {"abbr": run_id, "input_columns": ["question", "max_out_len"], "output_column": "answer", "prompt_template": "{question}", "pred_role": "BOT"},
                "model": {"abbr": run_id, "attr": "service", "stream": True, "max_out_len": output_len, "retry": 2, "batch_size": K,
                          "generation_kwargs": {"temperature": 0, "ignore_eos": True}},
                "steady_state": True
            },
            "multimodal": {"mmmu_parquet_dir": MMMU_PARQUET_DIR}
        }
    else:
        return {
            "schema_version": "1.0",
            "run": {"run_id": run_id, "random_seed": random_seed, "output_dir": out_dir, "overwrite": True},
            "tokenizer": {"path": TOKENIZER_PATH, "block_size": block_size, "revision": None, "trust_remote_code": True},
            "corpus": {"path": CORPUS_PATH, "field": "question", "selection": {"mode": "random"}},
            "requests": {"count": N, "input_length": {"mode": "fixed", "value": input_len}, "output_length": {"mode": "fixed", "value": output_len}},
            "output": {"output_key": None},
            "prefix_cache": {
                "mode": "warmup", "target_hit_rate": 1.0, "seed_blocks": 0,
                "minimum_non_shared_length": 0,
                "groups": {"count": 1, "assignment": {"mode": "uniform"}, "overrides": {}},
                "order": {"strategy": "interleave"}
            },
            "service": {
                "inference_url": "http://localhost:18002/v1/completions",
                "metrics_url": "http://localhost:18002/metrics",
                "reset_url": "http://localhost:18002/reset_prefix_cache",
                "model": "qwen35-27b", "dp_size": 1, "assume_empty_cache": True,
                "engine_label_map": {}, "timeout_seconds": 600, "api_key": "", "poll_interval_seconds": 5.0
            },
            "validation": {"target_warning_pp": 1.0, "actual_warning_pp": 5.0},
            "aisbench": {
                "config": f"{BENCH_DIR}/plugins/prefix_cache/config_examples/prefix_cache_perf.py",
                "work_dir": f"{out_dir}/aisbench",
                "extra_args": {"--num-warmups": 0},
                "dataset": {"abbr": run_id, "input_columns": ["question", "max_out_len"], "output_column": "answer", "prompt_template": "{question}", "pred_role": "BOT"},
                "model": {"abbr": run_id, "attr": "service", "stream": True, "max_out_len": output_len, "retry": 2, "batch_size": K,
                          "generation_kwargs": {"temperature": 0, "ignore_eos": True}},
                "steady_state": True
            },
            "multimodal": {"mmmu_parquet_dir": MMMU_PARQUET_DIR}
        }


def parse_result(mode, out_dir):
    """Parse local fetched result dir -> dict of metrics. Returns None on invalid."""
    import glob as _glob
    # find analysis.json
    ana_files = _glob.glob(os.path.join(out_dir, "**", "*.analysis.json"), recursive=True)
    # perf csv/json: any performances/<abbr>/*.csv and *.json (skip tmp, db_data, details)
    perf_csvs = [p for p in _glob.glob(os.path.join(out_dir, "**", "performances", "*", "*.csv"), recursive=True)
                 if "tmp" not in p]
    perf_jsons = [p for p in _glob.glob(os.path.join(out_dir, "**", "performances", "*", "*.json"), recursive=True)
                  if "tmp" not in p and "details" not in os.path.basename(p)]

    if not perf_csvs or not perf_jsons:
        return None, "missing perf csv/json"
    perf_csv = perf_csvs[0]
    perf_json = perf_jsons[0]

    with open(perf_json, "r", encoding="utf-8") as f:
        pj = json.load(f)

    # CSV parse
    stage = None
    metrics = {}
    with open(perf_csv, "r", encoding="utf-8", errors="replace") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    header = lines[0].split(",")
    idx = {h.strip(): i for i, h in enumerate(header)}
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < len(header):
            continue
        pname = parts[0].strip()
        st = parts[1].strip()
        if pname == "TTFT" or pname == "TPOT" or pname == "E2EL" or pname == "InputTokens" or pname == "OutputTokens" or pname == "ITL":
            metrics[(pname, st)] = parts

    # choose stage: prefer stable, else total
    stages = set(st for (_, st) in metrics.keys())
    stage = "stable" if "stable" in stages else ("total" if "total" in stages else None)
    if stage is None or f"TTFT" not in [p for (p, _) in metrics.keys() if p == "TTFT"]:
        return None, "no metrics stage"

    def cell(pname, col):
        key = (pname, stage)
        if key not in metrics:
            return None
        line = metrics[key]
        if idx.get(col) is None or idx[col] >= len(line):
            return None
        v = line[idx[col]].strip()
        m = re.match(r"([-+]?\d*\.?\d+)", v)
        if not m:
            return None
        try:
            return float(m.group(1))
        except ValueError:
            return None

    # analysis
    ana = None
    if ana_files:
        with open(ana_files[0], "r", encoding="utf-8") as f:
            ana = json.load(f)

    hit_rate = ana.get("actual", {}).get("global_hit_rate") if ana else None
    ext_hit = None
    if ana and "actual" in ana and "global_external_hit_rate" in ana["actual"]:
        ext_hit = ana["actual"]["global_external_hit_rate"]

    def jget(*keys):
        cur = pj
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return None
        if isinstance(cur, dict) and stage in cur:
            return cur[stage]
        return cur

    res = {
        "mode": mode,
        "stage": stage,
        "TTFT_avg_ms": cell("TTFT", "Average"),
        "TTFT_p99_ms": cell("TTFT", "P99"),
        "TPOT_avg_ms": cell("TPOT", "Average"),
        "TPOT_p99_ms": cell("TPOT", "P99"),
        "E2EL_avg_ms": cell("E2EL", "Average"),
        "ITL_avg_ms": cell("ITL", "Average"),
        "in_len": cell("InputTokens", "Average"),
        "out_len": cell("OutputTokens", "Average"),
        "total_requests": jget("Total Requests"),
        "failed": jget("Failed Requests"),
        "max_cc": jget("Max Concurrency"),
        "actual_cc": jget("Concurrency"),
        "qps": jget("Request Throughput"),
        "input_token_throughput": jget("Input Token Throughput"),
        "out_throughput": jget("Output Token Throughput"),
        "total_throughput": jget("Total Token Throughput"),
        "hbm_hit_rate": hit_rate,
        "external_hit_rate": ext_hit,
    }
    # strip units
    for k in ["qps", "input_token_throughput", "out_throughput", "total_throughput"]:
        if isinstance(res[k], str):
            m = re.match(r"([\d.]+)", res[k])
            res[k] = float(m.group(1)) if m else None
    return res, None


RENDER_SCRIPT = r'''
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

mode = sys.argv[1]
perf_csv = sys.argv[2]
perf_json = sys.argv[3]
analysis_json = sys.argv[4]
out_dir = sys.argv[5]
K = int(sys.argv[6])
N = int(sys.argv[7])
target_ms = float(sys.argv[8])
context_len = int(sys.argv[9])
npu_num = int(sys.argv[10])

with open(perf_json) as f:
    pj = json.load(f)
stage = None
if isinstance(pj.get("Total Requests"), dict):
    stage = "stable" if "stable" in pj["Total Requests"] else ("total" if "total" in pj["Total Requests"] else None)

csv_rows = {}
with open(perf_csv) as f:
    lines = [l.rstrip("\n") for l in f if l.strip()]
header = lines[0].split(",")
idx = {h.strip(): i for i, h in enumerate(header)}
for line in lines[1:]:
    parts = line.split(",")
    if len(parts) < len(header):
        continue
    csv_rows[(parts[0].strip(), parts[1].strip())] = parts

def cell(pname):
    key = (pname, stage)
    if key not in csv_rows:
        return None
    parts = csv_rows[key]
    try:
        return float(parts[idx["Average"]])
    except Exception:
        return None

def cell_p99(pname):
    key = (pname, stage)
    if key not in csv_rows:
        return None
    parts = csv_rows[key]
    try:
        return float(parts[idx["P99"]])
    except Exception:
        return None

ana = {}
if analysis_json and os.path.exists(analysis_json):
    with open(analysis_json) as f:
        ana = json.load(f)
hit = ana.get("actual", {}).get("global_hit_rate") if ana else None

def jget(*keys):
    cur = pj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    if isinstance(cur, dict) and stage in cur:
        return cur[stage]
    return cur

def num(v):
    if isinstance(v, str):
        import re
        m = re.match(r"([\d.]+)", v)
        return float(m.group(1)) if m else None
    return v

res = {
    "stage": stage,
    "in_len": cell("InputTokens"),
    "out_len": cell("OutputTokens"),
    "TTFT_avg": cell("TTFT"),
    "TTFT_p99": cell_p99("TTFT"),
    "TPOT_avg": cell("TPOT"),
    "TPOT_p99": cell_p99("TPOT"),
    "E2EL_avg": cell("E2EL"),
    "qps": num(jget("Request Throughput")),
    "in_tok": num(jget("Input Token Throughput")),
    "out_tok": num(jget("Output Token Throughput")),
    "tot_tok": num(jget("Total Token Throughput")),
    "total_req": jget("Total Requests"),
    "failed": jget("Failed Requests"),
    "hit": hit,
}

target_label = "TTFT" if mode == "purep" else "TPOT"
target_key = target_label + "_avg"
target_val = res[target_key]
status = "UNVERIFIED"
if target_val is not None:
    status = "PASS" if target_val <= target_ms else "FAIL"

title = "Qwen3.6-27B %s K=%d N=%d" % (mode, K, N)
lines = [
    title, "",
    "K = %d    N = %d    Stage = %s" % (K, N, res["stage"]),
    "InputTokens = %s    OutputTokens = %s" % (res["in_len"], res["out_len"]),
    "%s Average = %s ms   (target <= %s ms)" % (target_label, target_val, target_ms),
    "%s P99 = %s ms" % (target_label, res[target_label + "_p99"]),
    "E2EL Average = %s ms" % res["E2EL_avg"],
    "QPS = %s req/s" % res["qps"],
    "Input Token Throughput = %s token/s" % res["in_tok"],
    "Output Token Throughput = %s token/s" % res["out_tok"],
    "Total Token Throughput = %s token/s" % res["tot_tok"],
    "Cache Hit Rate = %s" % res["hit"],
    "Total Requests = %s    Failed = %s" % (res["total_req"], res["failed"]),
    "target_status = %s" % status,
]
fig, ax = plt.subplots(figsize=(10, 6))
ax.axis("off")
ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes, fontsize=11,
        verticalalignment="top", family="monospace")
fig.tight_layout()
fig.savefig(os.path.join(out_dir, "aisbench_result.png"), dpi=120)
plt.close(fig)

fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].bar(["TTFT Avg", "TTFT P99", "E2EL Avg"],
            [res["TTFT_avg"] or 0, res["TTFT_p99"] or 0, res["E2EL_avg"] or 0],
            color=["#4C72B0", "#DD8452", "#55A868"])
axes[0].set_title("TTFT / E2EL (ms)")
axes[0].set_ylabel("ms")
if mode == "pured":
    axes[1].bar(["TPOT Avg", "TPOT P99"], [res["TPOT_avg"] or 0, res["TPOT_p99"] or 0], color=["#C44E52", "#8172B3"])
    axes[1].set_title("TPOT (ms)")
    axes[1].set_ylabel("ms")
else:
    axes[1].bar(["QPS", "Input Tok/s", "Total Tok/s"],
                [res["qps"] or 0, res["in_tok"] or 0, res["tot_tok"] or 0],
                color=["#C44E52", "#8172B3", "#CCB974"])
    axes[1].set_title("Throughput")
fig2.tight_layout()
fig2.savefig(os.path.join(out_dir, "aisbench_metrics.png"), dpi=120)
plt.close(fig2)
print("RENDER_OK")
'''


def render_png(ssh, mode, search_root, K, N, target_ms):
    """Run renderer inside container (matplotlib available there)."""
    # find perf csv/json/analysis inside search_root (includes timestampped run dir)
    rc, o, e = run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'PERF_CSV=$(find {search_root} -name \"*.csv\" ! -name \"*tmp*\" | grep performances | head -1); PERF_JSON=$(find {search_root} -name \"*.json\" ! -name \"*tmp*\" ! -name \"*details*\" ! -name \"*db_data*\" | grep performances | head -1); ANALYSIS=$(find {search_root} -name \"*.analysis.json\" | head -1); echo CSV=$PERF_CSV; echo JSON=$PERF_JSON; echo ANA=$ANALYSIS'",
        timeout=60, desc="Locate result files", quiet=True)
    files = {}
    for line in (o or "").splitlines():
        if line.startswith("CSV="):
            files["csv"] = line[4:].strip()
        elif line.startswith("JSON="):
            files["json"] = line[5:].strip()
        elif line.startswith("ANA="):
            files["ana"] = line[4:].strip()
    if not files.get("csv") or not files.get("json"):
        print(f"render: missing perf files: {files}", flush=True)
        return

    script_b64 = base64.b64encode(RENDER_SCRIPT.encode()).decode()
    render_path = f"/tmp/render_{mode}_k{K}.py"
    run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'echo {script_b64} | base64 -d > {render_path}'",
        timeout=30, desc="Write renderer", quiet=True)
    rc, o, e = run_cmd(ssh,
        "docker exec {container} bash -c 'mkdir -p {search_root}/render && python3 {render_path} {mode} {csv_p} {json_p} {ana_p} {search_root}/render {K} {N} {target_ms} {context_len} {npu_num} 2>&1 | tail -5'".format(
            container=CONTAINER_NAME, search_root=search_root, render_path=render_path, mode=mode,
            csv_p=files["csv"], json_p=files["json"], ana_p=files["ana"],
            K=K, N=N, target_ms=target_ms,
            context_len=CONTEXT_LEN, npu_num=NPU_NUM),
        timeout=300, desc=f"Render K={K}", quiet=True)
    print(f"render rc={rc} {o[:200]}", flush=True)


def save_raw(out_dir, res_source_dir):
    """Copy raw json/csv/analysis into out_dir as raw_*."""
    for root, dirs, files in os.walk(res_source_dir):
        for f in files:
            full = os.path.join(root, f)
            if f.endswith(".analysis.json"):
                shutil.copy(full, os.path.join(out_dir, "raw_analysis.json"))
            elif f.endswith(".json") and "performances" in root and "details" not in f:
                shutil.copy(full, os.path.join(out_dir, "raw_common_metric.json"))
            elif f.endswith(".csv") and "performances" in root:
                shutil.copy(full, os.path.join(out_dir, "raw_performance_parameters.csv"))
            elif f.endswith(".jsonl") and "details" in f:
                shutil.copy(full, os.path.join(out_dir, "raw_details.jsonl"))


def write_result_json(out_dir, res, K, N, mode, target_ms, block_size=DEFAULT_BLOCK_SIZE, block_size_source="default_128"):
    npu = NPU_NUM
    rj = {
        "context_len": CONTEXT_LEN,
        "in_len": res["in_len"],
        "out_len": res["out_len"],
        "hbm_hit_rate": res["hbm_hit_rate"],
        "external_hit_rate": res["external_hit_rate"],
        "total_requests": res["total_requests"],
        "max_cc": res["max_cc"],
        "actual_cc": res["actual_cc"],
        "qps": res["qps"],
        "TTFT_avg_ms": res["TTFT_avg_ms"],
        "TTFT_p99_ms": res["TTFT_p99_ms"],
        "TPOT_avg_ms": res["TPOT_avg_ms"],
        "TPOT_p99_ms": res["TPOT_p99_ms"],
        "E2EL_avg_ms": res["E2EL_avg_ms"],
        "input_token_throughput": res["input_token_throughput"],
        "single_input_throughput": (res["input_token_throughput"] / npu) if res["input_token_throughput"] else None,
        "out_throughput": res["out_throughput"],
        "single_out_throughput": (res["out_throughput"] / npu) if res["out_throughput"] else None,
        "total_throughput": res["total_throughput"],
        "single_E2E_throughput": (res["total_throughput"] / npu) if res["total_throughput"] else None,
        "mode": mode,
        "stage": res["stage"],
        "K": K,
        "N": N,
        "npu_num": npu,
        "model_key": MODEL_KEY,
        "hw_combo": HW_COMBO,
        "target_metric": ("TTFT" if mode == "purep" else "TPOT"),
        "target_ms": target_ms,
        "target_status": res.get("target_status"),
        "expected_input_len": INPUT_LEN[mode],
        "input_len_status": "PASS" if res["in_len"] == INPUT_LEN[mode] else "FAIL",
        "block_size": block_size,
        "block_size_source": block_size_source,
        "theoretical_hit_rate": calc_theoretical_hit_rate(mode, INPUT_LEN[mode], block_size),
        "max_num_seqs": MAX_NUM_SEQS[mode],
        "initial_k": 1,
        "max_k": MAX_NUM_SEQS[mode],
        "max_rounds": MAX_ROUNDS,
        "source_run_dir": "see raw files",
    }
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(rj, f, indent=2, ensure_ascii=False)
    return rj


def write_case_report(out_dir, res, K, N, mode, target_ms, note="", block_size=DEFAULT_BLOCK_SIZE, block_size_source="default_128"):
    target_label = "TTFT" if mode == "purep" else "TPOT"
    lines = [
        f"# CASE {mode.upper()} K={K}",
        "",
        f"- 日期: {TODAY}",
        f"- 模型: Qwen3.6-27B (服务名 {MODEL_KEY})",
        f"- 硬件: {HW_COMBO}",
        f"- Stage: {res['stage']}",
        f"- 并发 K={K}, N={N}, max-num-seqs={MAX_NUM_SEQS[mode]}",
        f"- InputTokens: {res['in_len']} (期望 {INPUT_LEN[mode]})",
        f"- OutputTokens: {res['out_len']}",
        f"- block_size: {block_size} (来源: {block_size_source})",
        f"- {target_label} Average: {res[f'{target_label}_avg_ms']} ms (目标 <= {target_ms} ms)",
        f"- {target_label} P99: {res[f'{target_label}_p99_ms']} ms",
        f"- E2EL Average: {res['E2EL_avg_ms']} ms",
        f"- QPS: {res['qps']} req/s",
        f"- Input Token Throughput: {res['input_token_throughput']} token/s",
        f"- Output Token Throughput: {res['out_throughput']} token/s",
        f"- Total Token Throughput: {res['total_throughput']} token/s",
        f"- 缓存命中率: {res['hbm_hit_rate']}",
        f"- Total Requests: {res['total_requests']}, Failed: {res['failed']}",
        f"- target_status: {res.get('target_status')}",
    ]
    if note:
        lines.append(f"- 备注: {note}")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_one_k(mode, K, N, ssh, state, block_size=DEFAULT_BLOCK_SIZE, block_size_source="default_128"):
    """Run single K. Returns (res, note) or (None, error_note)."""
    run_id = f"{mode}_k{K}_n{N}"
    parent_dir = f"/tmp/final_{mode}"
    case_parent = f"{parent_dir}/k{K}"
    remote_out = f"{case_parent}/cc{K}_reqs{N}"
    scenario_path = f"{parent_dir}/scenario_k{K}.json"

    run_cmd(ssh, f"docker exec {CONTAINER_NAME} bash -c 'mkdir -p {case_parent}'", timeout=15, desc="mkdir", quiet=True)
    scenario = make_scenario(mode, K, N, run_id, remote_out, block_size=block_size)
    rc = write_json_to_container(ssh, scenario, scenario_path)
    if rc != 0:
        return None, f"write scenario failed rc={rc}"

    rc, o, e = run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'cd {BENCH_DIR} && ais-bench-prefix-cache prepare --mode text --scenario {scenario_path} --overwrite 2>&1 | tail -20'",
        timeout=600, desc=f"[{mode}] K={K} prepare")
    if rc != 0:
        return None, f"prepare failed rc={rc}: {o[-300:]}"

    rc, o, e = run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'cd {BENCH_DIR} && ais-bench-prefix-cache inspect --scenario {scenario_path} 2>&1 | tail -30'",
        timeout=120, desc=f"[{mode}] K={K} inspect")
    if rc != 0:
        return None, f"inspect failed rc={rc}: {o[-300:]}"

    if mode == "pured":
        rc, o, e = run_cmd(ssh,
            f"docker exec {CONTAINER_NAME} bash -c 'cd {BENCH_DIR} && ais-bench-prefix-cache validate --scenario {scenario_path} 2>&1 | tail -25'",
            timeout=600, desc=f"[{mode}] K={K} validate")
        if rc != 0:
            return None, f"validate failed rc={rc}: {o[-300:]}"

    rc, o, e = run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'cd {BENCH_DIR} && ais-bench-prefix-cache run --scenario {scenario_path} 2>&1 | tail -40'",
        timeout=3600, desc=f"[{mode}] K={K} run")
    if rc != 0:
        # check service
        alive = service_alive(ssh, mode)
        return None, f"run failed rc={rc}, service_alive={alive}: {o[-400:]}"

    # Render PNGs inside container (matplotlib available there)
    render_png(ssh, mode, case_parent, K, N, TARGET_MS[mode])

    # Fetch results (includes render/ dir and timestampped plugin run dir)
    local_case_dir = os.path.join(LOCAL_ROOT, TODAY, MODEL_KEY, HW_COMBO,
        (f"pure_prefill_4k/5000ms_stable" if mode == "purep" else "pure_decode_4k_2k/20ms_stable"),
        f"cc{K}_reqs{N}")
    os.makedirs(local_case_dir, exist_ok=True)
    tar_path = os.path.join(local_case_dir, "_fetch.tar")
    rc = fetch_dir_tar(ssh, case_parent, tar_path)
    if rc != 0 or os.path.getsize(tar_path) == 0:
        return None, f"fetch tar failed rc={rc}"
    extract_tar(tar_path, os.path.join(local_case_dir, "source"))
    os.remove(tar_path)

    res, err = parse_result(mode, os.path.join(local_case_dir, "source"))
    if res is None:
        return None, f"parse failed: {err}"

    # target status
    target_label = "TTFT" if mode == "purep" else "TPOT"
    target_val = res[f"{target_label}_avg_ms"]
    if target_val is None:
        res["target_status"] = "UNVERIFIED"
    elif target_val <= TARGET_MS[mode]:
        res["target_status"] = "PASS"
    else:
        res["target_status"] = "FAIL"

    # input len check
    if res["in_len"] != INPUT_LEN[mode]:
        res["input_len_note"] = f"in_len={res['in_len']} != {INPUT_LEN[mode]}"

    # save raw
    save_raw(local_case_dir, os.path.join(local_case_dir, "source"))
    write_result_json(local_case_dir, res, K, N, mode, TARGET_MS[mode], block_size=block_size, block_size_source=block_size_source)
    # copy rendered PNGs (render dir lives under case_parent/k{K}/render)
    import glob as _glob
    render_srcs = _glob.glob(os.path.join(local_case_dir, "source", "k*", "render"))
    for render_src in render_srcs:
        for fn in ["aisbench_result.png", "aisbench_metrics.png"]:
            p = os.path.join(render_src, fn)
            if os.path.exists(p):
                shutil.copy(p, os.path.join(local_case_dir, fn))
    note = res.get("input_len_note", "")
    write_case_report(local_case_dir, res, K, N, mode, TARGET_MS[mode], note, block_size=block_size, block_size_source=block_size_source)
    return res, None


def load_state(mode):
    sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"state_{mode}.json")
    if os.path.exists(sp):
        with open(sp, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"done": {}, "lo": None, "hi": None, "status": "running", "log": [], "rounds": 0}


def save_state(mode, state):
    sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"state_{mode}.json")
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["purep", "pured"])
    ap.add_argument("--force-k", type=int, default=None)
    ap.add_argument("--block-size", type=int, default=None, help="Explicit Prefix Cache block_size (overrides startup args / default 128)")
    args = ap.parse_args()
    if args.block_size is not None and args.block_size <= 0:
        ap.error("--block-size must be a positive integer")
    mode = args.mode

    state = load_state(mode)
    if args.force_k:
        state["done"] = {}
        state["lo"] = None
        state["hi"] = None
        state["status"] = "running"
        state["rounds"] = 0

    ssh = get_ssh()
    print(f"[{datetime.now()}] Connected. Mode={mode}", flush=True)

    max_k = MAX_NUM_SEQS[mode]
    target_label = "TTFT" if mode == "purep" else "TPOT"

    # service alive before starting
    if not service_alive(ssh, mode):
        ok = restart_service(ssh, mode)
        if not ok:
            print("FATAL: service cannot start", flush=True)
            sys.exit(2)

    block_size, block_size_source = resolve_block_size(ssh, mode, args.block_size)
    print(f"[{datetime.now()}] Resolved block_size={block_size} (source={block_size_source})", flush=True)
    if block_size_source == "default_128":
        print(
            f"[{datetime.now()}] NOTE: --block-size not found in target startup args; "
            f"using default {block_size}. Pass --block-size <N> to override.",
            flush=True,
        )

    # search algorithm
    bracket = None
    while state["rounds"] < MAX_ROUNDS:
        done = state["done"]
        # determine next K
        if args.force_k is None:
            if bracket is None:
                # growth phase
                if len(done) == 0:
                    K = 1
                else:
                    last = max(int(k) for k in done.keys())
                    K = last * 2
                if K > max_k:
                    K = max_k
            else:
                lo, hi = bracket
                cands = [k for k in range(lo + 1, hi) if str(k) not in done]
                if not cands:
                    break
                K = cands[len(cands) // 2] if False else (cands[0] if len(cands) == 1 else cands[(len(cands) - 1) // 2])
        else:
            K = args.force_k

        if str(K) in done:
            if bracket is None and args.force_k is None:
                # all growth keys done without bracket? then finish growth
                if K >= max_k:
                    break
                K = K + 1  # fallback
                if str(K) in done or K > max_k:
                    break
            else:
                break

        N = 10 * K
        print(f"\n{'='*70}\n[{datetime.now()}] {mode} K={K} N={N}\n{'='*70}", flush=True)
        res, err = run_one_k(mode, K, N, ssh, state, block_size=block_size, block_size_source=block_size_source)
        state["rounds"] += 1
        state["log"].append({"K": K, "N": N, "time": str(datetime.now()), "res": (res or {}), "err": err})
        if res is None:
            print(f"K={K} FAILED: {err}", flush=True)
            # service may have crashed: restart, record fail, end sequence
            state["status"] = "failed:" + (err or "")
            save_state(mode, state)
            if not service_alive(ssh, mode):
                restart_service(ssh, mode)
            break

        done[str(K)] = res
        print(f"K={K}: {target_label}={res[f'{target_label}_avg_ms']}ms status={res['target_status']}", flush=True)
        save_state(mode, state)

        # search logic
        if bracket is None:
            if res["target_status"] == "FAIL":
                # high bound found; low bound = prev pass K (or None if K=1 fail)
                if K == 1:
                    state["status"] = "boundary_out_hardware_top"
                    print("K=1 already over target -> boundary out", flush=True)
                    save_state(mode, state)
                    break
                # binary search between lo and K
                lo = max(int(k) for k in done.keys() if done[k]["target_status"] == "PASS")
                hi = K
                bracket = (lo, hi)
                print(f"Bracket formed: ({lo}, {hi})", flush=True)
            else:
                if K >= max_k:
                    state["status"] = f"boundary_max_k_pass_K{K}"
                    print(f"Reached max K={K} still pass -> boundary max K", flush=True)
                    save_state(mode, state)
                    break
                # continue growth
        else:
            lo, hi = bracket
            if res["target_status"] == "PASS":
                bracket = (K, hi)
            else:
                bracket = (lo, K)
        save_state(mode, state)

    # final summary
    done = state["done"]
    print("\n\n===== FINAL SUMMARY =====", flush=True)
    for k in sorted(done.keys(), key=int):
        r = done[k]
        print(f"K={k}: {target_label} avg={r.get(f'{target_label}_avg_ms')}ms status={r.get('target_status')} hit={r.get('hbm_hit_rate')}", flush=True)
    print(f"State status: {state['status']}", flush=True)
    ssh.close()


if __name__ == "__main__":
    main()

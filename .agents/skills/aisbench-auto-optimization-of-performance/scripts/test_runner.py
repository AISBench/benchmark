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

def get_ssh():
    import paramiko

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


def _matches_run_id(name, run_id):
    if not run_id:
        return True
    return name == run_id or name.startswith(f"{run_id}_") or name.startswith(f"{run_id}-")


def _parse_duration_ms(val):
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if not isinstance(val, str):
        return None
    m = re.match(r"\s*([-+]?\d*\.?\d+)\s*(ms|s)?\b", val, re.IGNORECASE)
    if not m:
        return None
    num = float(m.group(1))
    unit = (m.group(2) or "ms").lower()
    return num * 1000.0 if unit == "s" else num


def locate_trial_artifacts(search_dir, run_id=None, aisbench_ts=None):
    """Locate one coherent set of perf CSV, perf JSON, optional details JSONL, and analysis JSON.

    Prevents mixing files across timestamped runs when a case directory is reused.
    """
    ana_files = []
    perf_bundles = []

    for root, dirs, files in os.walk(search_dir):
        dirs.sort()
        files.sort()
        rel_parts = set(os.path.relpath(root, search_dir).split(os.sep))
        if "tmp" in rel_parts or "db_data" in rel_parts:
            continue

        for fn in files:
            if fn.endswith(".analysis.json"):
                stem = fn[:-len(".analysis.json")]
                if _matches_run_id(stem, run_id):
                    ana_files.append(os.path.join(root, fn))

        parent_name = os.path.basename(os.path.dirname(root))
        if parent_name == "performances":
            ts_name = os.path.basename(os.path.dirname(os.path.dirname(root)))
            if aisbench_ts and ts_name != aisbench_ts:
                continue
            abbr = os.path.basename(root)
            csvs = [os.path.join(root, fn) for fn in files if fn.endswith(".csv") and "tmp" not in fn]
            jsons = [
                os.path.join(root, fn)
                for fn in files
                if fn.endswith(".json") and "tmp" not in fn and "details" not in fn
            ]
            details = [
                os.path.join(root, fn)
                for fn in files
                if fn.endswith(".jsonl") and "details" in fn
            ]
            if not csvs and not jsons:
                continue
            if run_id:
                stems = [os.path.splitext(os.path.basename(p))[0] for p in csvs + jsons]
                if not (_matches_run_id(abbr, run_id) or any(_matches_run_id(s, run_id) for s in stems)):
                    continue
            perf_bundles.append({
                "dir": root,
                "ts": ts_name,
                "abbr": abbr,
                "csvs": csvs,
                "jsons": jsons,
                "details": details,
            })

    if len(perf_bundles) != 1:
        return None, f"expected 1 perf output bundle, found {len(perf_bundles)}"
    bundle = perf_bundles[0]
    if len(bundle["csvs"]) != 1 or len(bundle["jsons"]) != 1:
        return None, (
            f"ambiguous perf files in {bundle['dir']}: "
            f"csv={len(bundle['csvs'])}, json={len(bundle['jsons'])}"
        )
    if len(ana_files) > 1:
        return None, f"ambiguous analysis.json files (found {len(ana_files)})"

    return {
        "perf_csv": bundle["csvs"][0],
        "perf_json": bundle["jsons"][0],
        "analysis_json": ana_files[0] if ana_files else None,
        "details_jsonl": bundle["details"][0] if len(bundle["details"]) == 1 else None,
        "aisbench_ts": bundle["ts"],
    }, None


def parse_result(mode, out_dir, steady_state=STEADY, run_id=None, aisbench_ts=None, artifacts=None):
    """Parse local fetched result dir -> dict of metrics. Returns (res, err)."""
    if artifacts is None:
        artifacts, err = locate_trial_artifacts(out_dir, run_id=run_id, aisbench_ts=aisbench_ts)
        if artifacts is None:
            return None, err

    perf_csv = artifacts.get("perf_csv")
    perf_json = artifacts.get("perf_json")
    ana_file = artifacts.get("analysis_json")
    if not perf_csv or not perf_json or not os.path.exists(perf_csv) or not os.path.exists(perf_json):
        return None, "missing perf csv/json"

    with open(perf_json, "r", encoding="utf-8") as f:
        pj = json.load(f)

    # CSV parse
    metrics = {}
    with open(perf_csv, "r", encoding="utf-8", errors="replace") as f:
        lines = [l.rstrip("\n") for l in f if l.strip()]
    if not lines:
        return None, "empty perf csv"
    header = lines[0].split(",")
    idx = {h.strip(): i for i, h in enumerate(header)}
    for line in lines[1:]:
        parts = line.split(",")
        if len(parts) < len(header):
            continue
        pname = parts[0].strip()
        st = parts[1].strip()
        if pname in ("TTFT", "TPOT", "E2EL", "InputTokens", "OutputTokens", "ITL"):
            metrics[(pname, st)] = parts

    # choose stage: prefer expected stage (stable for steady_state, else total), fallback to total
    stages = sorted({st for (_, st) in metrics.keys()})
    expected_stage = "stable" if steady_state else "total"
    stage = (
        expected_stage
        if expected_stage in stages
        else ("total" if "total" in stages else (stages[0] if stages else None))
    )
    if stage is None or not any(p == "TTFT" for (p, _) in metrics.keys()):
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
    if ana_file and os.path.exists(ana_file):
        with open(ana_file, "r", encoding="utf-8") as f:
            ana = json.load(f)

    hit_rate = ana.get("actual", {}).get("global_hit_rate") if ana else None
    ext_hit = None
    if ana and "actual" in ana and "global_external_hit_rate" in ana["actual"]:
        ext_hit = ana["actual"]["global_external_hit_rate"]
    analysis_by_dp = ana.get("actual", {}).get("by_dp") if ana else None

    def jget(*keys, target_stage=stage):
        cur = pj
        for k in keys:
            if isinstance(cur, dict) and k in cur:
                cur = cur[k]
            else:
                return None
        if isinstance(cur, dict):
            return cur.get(target_stage)
        return cur

    total_stage_requests = None
    total_stage_failed = None
    if isinstance(pj.get("Total Requests"), dict) and "total" in pj["Total Requests"]:
        total_stage_requests = pj["Total Requests"]["total"]
    if isinstance(pj.get("Failed Requests"), dict) and "total" in pj["Failed Requests"]:
        total_stage_failed = pj["Failed Requests"]["total"]

    res = {
        "mode": mode,
        "stage": stage,
        "available_stages": stages,
        "TTFT_avg_ms": cell("TTFT", "Average"),
        "TTFT_p99_ms": cell("TTFT", "P99"),
        "TPOT_avg_ms": cell("TPOT", "Average"),
        "TPOT_p99_ms": cell("TPOT", "P99"),
        "E2EL_avg_ms": cell("E2EL", "Average"),
        "E2EL_max_ms": cell("E2EL", "Max"),
        "ITL_avg_ms": cell("ITL", "Average"),
        "in_len": cell("InputTokens", "Average"),
        "out_len": cell("OutputTokens", "Average"),
        "total_requests": jget("Total Requests"),
        "failed": jget("Failed Requests"),
        "total_stage_requests": total_stage_requests,
        "total_stage_failed": total_stage_failed,
        "benchmark_duration_ms": _parse_duration_ms(jget("Benchmark Duration")),
        "max_cc": jget("Max Concurrency"),
        "actual_cc": jget("Concurrency"),
        "qps": jget("Request Throughput"),
        "input_token_throughput": jget("Input Token Throughput"),
        "out_throughput": jget("Output Token Throughput"),
        "total_throughput": jget("Total Token Throughput"),
        "hbm_hit_rate": hit_rate,
        "external_hit_rate": ext_hit,
        "analysis_by_dp": analysis_by_dp,
        "analysis_theoretical_hit_rate": ana.get("theoretical_hit_rate") if ana else None,
        "source_perf_csv": perf_csv,
        "source_perf_json": perf_json,
        "source_analysis_json": ana_file,
    }
    # strip units
    for k in ["qps", "input_token_throughput", "out_throughput", "total_throughput"]:
        if isinstance(res[k], str):
            m = re.match(r"([\d.]+)", res[k])
            res[k] = float(m.group(1)) if m else None
    return res, None


def evaluate_trial_result(
    res,
    mode,
    K,
    N,
    target_ms,
    block_size=DEFAULT_BLOCK_SIZE,
    steady_state=STEADY,
    expected_input_len=None,
):
    """Validate a parsed trial per Skill §6 before accepting it into search or selection."""
    expected_stage = "stable" if steady_state else "total"
    expected_in = INPUT_LEN[mode] if expected_input_len is None else expected_input_len
    invalid_reasons = []
    evidence_complete = True

    if res.get("stage") != expected_stage:
        invalid_reasons.append(f"missing required stage '{expected_stage}' (got '{res.get('stage')}')")

    target_label = "TTFT" if mode == "purep" else "TPOT"
    target_val = res.get(f"{target_label}_avg_ms")
    if target_val is None:
        evidence_complete = False
        invalid_reasons.append(f"missing {target_label}_avg_ms")

    in_len = res.get("in_len")
    if in_len is None or abs(float(in_len) - expected_in) > 1e-6:
        res["input_len_note"] = f"in_len={in_len} != {expected_in}"
        invalid_reasons.append(f"input length mismatch: {in_len} != {expected_in}")

    failed = res.get("failed")
    if failed is None:
        evidence_complete = False
        invalid_reasons.append("missing Failed Requests")
    elif float(failed) != 0.0:
        invalid_reasons.append(f"non-zero failed requests: {failed}")

    total_stage_failed = res.get("total_stage_failed")
    if total_stage_failed is not None and float(total_stage_failed) != 0.0:
        invalid_reasons.append(f"non-zero total stage failed requests: {total_stage_failed}")

    total_reqs = res.get("total_requests")
    if total_reqs is None or int(total_reqs) <= 0:
        evidence_complete = False
        invalid_reasons.append(f"invalid total_requests: {total_reqs}")
    elif expected_stage == "total" and int(total_reqs) != int(N):
        invalid_reasons.append(f"total_requests {total_reqs} != N {N}")
    elif expected_stage == "stable":
        if int(total_reqs) > int(N):
            invalid_reasons.append(f"stable requests {total_reqs} > N {N}")
        total_stage_reqs = res.get("total_stage_requests")
        if total_stage_reqs is not None and int(total_stage_reqs) != int(N):
            invalid_reasons.append(f"total stage requests {total_stage_reqs} != N {N}")

    if expected_stage == "stable":
        e2el_max = res.get("E2EL_max_ms")
        dur_ms = res.get("benchmark_duration_ms")
        if e2el_max is not None and dur_ms is not None and dur_ms > 0 and e2el_max >= dur_ms / 3.0:
            invalid_reasons.append(
                f"steady-state confidence insufficient: E2EL_max={e2el_max}ms >= duration/3={dur_ms / 3.0:.1f}ms"
            )

    hit_rate = res.get("hbm_hit_rate")
    theory_hit = calc_theoretical_hit_rate(mode, expected_in, block_size)
    if hit_rate is None:
        evidence_complete = False
        invalid_reasons.append("missing cache analysis evidence (hbm_hit_rate)")
    elif mode == "purep":
        if float(hit_rate) > 1e-9:
            invalid_reasons.append(f"purep cache hit rate {hit_rate} > 0")
    else:
        if float(hit_rate) < 0.9 or abs(float(hit_rate) - theory_hit) > 0.001 + 1e-9:
            invalid_reasons.append(
                f"pured cache hit rate {hit_rate:.6f} deviates from theory {theory_hit:.6f}"
            )

    by_dp = res.get("analysis_by_dp")
    if isinstance(by_dp, dict) and by_dp:
        for rank, dp_row in by_dp.items():
            dp_hit = dp_row.get("hit_rate") if isinstance(dp_row, dict) else None
            if dp_hit is None:
                evidence_complete = False
                invalid_reasons.append(f"missing dp rank {rank} hit_rate")
            elif mode == "purep" and float(dp_hit) > 1e-9:
                invalid_reasons.append(f"dp rank {rank} purep hit rate {dp_hit} > 0")
            elif mode == "pured" and (
                float(dp_hit) < 0.9 or abs(float(dp_hit) - theory_hit) > 0.001 + 1e-9
            ):
                invalid_reasons.append(
                    f"dp rank {rank} hit rate {float(dp_hit):.6f} deviates from theory {theory_hit:.6f}"
                )

    if K > MAX_NUM_SEQS[mode]:
        invalid_reasons.append(f"K={K} exceeds max_num_seqs={MAX_NUM_SEQS[mode]}")

    res["execution_status"] = "OK"
    res["evidence_status"] = "COMPLETE" if evidence_complete else "INCOMPLETE"
    res["invalid_reasons"] = invalid_reasons
    if not evidence_complete:
        res["performance_validity"] = "UNVERIFIED"
        res["target_status"] = "UNVERIFIED"
    elif invalid_reasons:
        res["performance_validity"] = "INVALID"
        res["target_status"] = "INVALID"
    else:
        res["performance_validity"] = "VALID"
        res["target_status"] = "PASS" if target_val <= target_ms else "FAIL"
    return res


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


def render_png(ssh, mode, search_root, K, N, target_ms, run_id=None):
    """Run renderer inside container (matplotlib available there)."""
    name_filter = f"-name '*{run_id}*'" if run_id else ""
    rc, o, e = run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c '"
        f"CSV_LIST=$(find {search_root} -path \"*/performances/*/*.csv\" ! -name \"*tmp*\" {name_filter}); "
        f"JSON_LIST=$(find {search_root} -path \"*/performances/*/*.json\" ! -name \"*tmp*\" ! -name \"*details*\" ! -name \"*db_data*\" {name_filter}); "
        f"ANA_LIST=$(find {search_root} -name \"*.analysis.json\" ! -path \"*tmp*\" {name_filter}); "
        f"echo CSV_CNT=$(printf \"%s\\n\" \"$CSV_LIST\" | sed \"/^$/d\" | wc -l); "
        f"echo JSON_CNT=$(printf \"%s\\n\" \"$JSON_LIST\" | sed \"/^$/d\" | wc -l); "
        f"echo ANA_CNT=$(printf \"%s\\n\" \"$ANA_LIST\" | sed \"/^$/d\" | wc -l); "
        f"echo CSV=$(printf \"%s\\n\" \"$CSV_LIST\" | head -1); "
        f"echo JSON=$(printf \"%s\\n\" \"$JSON_LIST\" | head -1); "
        f"echo ANA=$(printf \"%s\\n\" \"$ANA_LIST\" | head -1)'",
        timeout=60, desc="Locate result files", quiet=True)
    files = {}
    counts = {}
    for line in (o or "").splitlines():
        if line.startswith("CSV_CNT="):
            counts["csv"] = int(line.split("=", 1)[1].strip() or 0)
        elif line.startswith("JSON_CNT="):
            counts["json"] = int(line.split("=", 1)[1].strip() or 0)
        elif line.startswith("ANA_CNT="):
            counts["ana"] = int(line.split("=", 1)[1].strip() or 0)
        elif line.startswith("CSV="):
            files["csv"] = line[4:].strip()
        elif line.startswith("JSON="):
            files["json"] = line[5:].strip()
        elif line.startswith("ANA="):
            files["ana"] = line[4:].strip()
    if counts.get("csv", 0) != 1 or counts.get("json", 0) != 1 or counts.get("ana", 0) > 1 or not files.get("csv") or not files.get("json"):
        print(f"render: skipped due to missing/ambiguous perf files: counts={counts} files={files}", flush=True)
        return

    script_b64 = base64.b64encode(RENDER_SCRIPT.encode()).decode()
    render_path = f"/tmp/render_{mode}_k{K}.py"
    run_cmd(ssh,
        f"docker exec {CONTAINER_NAME} bash -c 'echo {script_b64} | base64 -d > {render_path}'",
        timeout=30, desc="Write renderer", quiet=True)
    rc, o, e = run_cmd(ssh,
        "docker exec {container} bash -c 'mkdir -p {search_root}/render && python3 {render_path} {mode} \"{csv_p}\" \"{json_p}\" \"{ana_p}\" {search_root}/render {K} {N} {target_ms} {context_len} {npu_num} 2>&1 | tail -5'".format(
            container=CONTAINER_NAME, search_root=search_root, render_path=render_path, mode=mode,
            csv_p=files["csv"], json_p=files["json"], ana_p=files.get("ana", ""),
            K=K, N=N, target_ms=target_ms,
            context_len=CONTEXT_LEN, npu_num=NPU_NUM),
        timeout=300, desc=f"Render K={K}", quiet=True)
    print(f"render rc={rc} {o[:200]}", flush=True)


def save_raw(out_dir, artifacts_or_dir, run_id=None, aisbench_ts=None):
    """Copy the locked raw json/csv/analysis/details into out_dir as raw_*."""
    if isinstance(artifacts_or_dir, dict):
        artifacts = artifacts_or_dir
    else:
        artifacts, err = locate_trial_artifacts(artifacts_or_dir, run_id=run_id, aisbench_ts=aisbench_ts)
        if artifacts is None:
            raise RuntimeError(f"cannot lock raw artifacts: {err}")

    for stale in ("raw_analysis.json", "raw_common_metric.json", "raw_performance_parameters.csv", "raw_details.jsonl"):
        sp = os.path.join(out_dir, stale)
        if os.path.exists(sp):
            os.remove(sp)

    mapping = [
        ("analysis_json", "raw_analysis.json"),
        ("perf_json", "raw_common_metric.json"),
        ("perf_csv", "raw_performance_parameters.csv"),
        ("details_jsonl", "raw_details.jsonl"),
    ]
    for src_key, dst_name in mapping:
        src = artifacts.get(src_key)
        if src and os.path.exists(src):
            shutil.copy(src, os.path.join(out_dir, dst_name))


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
        "execution_status": res.get("execution_status", "OK"),
        "evidence_status": res.get("evidence_status", "COMPLETE"),
        "performance_validity": res.get("performance_validity", "VALID"),
        "invalid_reasons": res.get("invalid_reasons", []),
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
        "source_perf_csv": res.get("source_perf_csv"),
        "source_perf_json": res.get("source_perf_json"),
        "source_analysis_json": res.get("source_analysis_json"),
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
        f"- execution_status: {res.get('execution_status', 'OK')}",
        f"- evidence_status: {res.get('evidence_status', 'COMPLETE')}",
        f"- performance_validity: {res.get('performance_validity', 'VALID')}",
        f"- target_status: {res.get('target_status')}",
    ]
    if res.get("invalid_reasons"):
        lines.append(f"- invalid_reasons: {'; '.join(res['invalid_reasons'])}")
    if note:
        lines.append(f"- 备注: {note}")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_one_k(mode, K, N, ssh, state, block_size=DEFAULT_BLOCK_SIZE, block_size_source="default_128"):
    """Run single K. Returns (res, note) or (None, error_note)."""
    trial_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{mode}_k{K}_n{N}_{trial_tag}"
    parent_dir = f"/tmp/final_{mode}"
    trial_parent = f"{parent_dir}/k{K}/run_{trial_tag}"
    remote_out = f"{trial_parent}/cc{K}_reqs{N}"
    scenario_path = f"{trial_parent}/scenario.json"

    run_cmd(ssh, f"docker exec {CONTAINER_NAME} bash -c 'mkdir -p {trial_parent}'", timeout=15, desc="mkdir", quiet=True)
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
    render_png(ssh, mode, trial_parent, K, N, TARGET_MS[mode], run_id=run_id)

    # Fetch results (includes render/ dir and timestampped plugin run dir)
    local_case_dir = os.path.join(LOCAL_ROOT, TODAY, MODEL_KEY, HW_COMBO,
        ("pure_prefill_4k/5000ms_stable" if mode == "purep" else "pure_decode_4k_2k/20ms_stable"),
        f"cc{K}_reqs{N}")
    os.makedirs(local_case_dir, exist_ok=True)
    local_source_dir = os.path.join(local_case_dir, "source")
    if os.path.exists(local_source_dir):
        shutil.rmtree(local_source_dir)
    tar_path = os.path.join(local_case_dir, "_fetch.tar")
    rc = fetch_dir_tar(ssh, trial_parent, tar_path)
    if rc != 0 or os.path.getsize(tar_path) == 0:
        return None, f"fetch tar failed rc={rc}"
    extract_tar(tar_path, local_source_dir)
    os.remove(tar_path)

    artifacts, err = locate_trial_artifacts(local_source_dir, run_id=run_id)
    if artifacts is None:
        return None, f"locate artifacts failed: {err}"

    res, err = parse_result(mode, local_source_dir, steady_state=STEADY, run_id=run_id, artifacts=artifacts)
    if res is None:
        return None, f"parse failed: {err}"

    evaluate_trial_result(res, mode, K, N, TARGET_MS[mode], block_size=block_size, steady_state=STEADY)

    # save raw from the locked artifact set only
    save_raw(local_case_dir, artifacts)
    write_result_json(local_case_dir, res, K, N, mode, TARGET_MS[mode], block_size=block_size, block_size_source=block_size_source)
    # copy rendered PNGs (render dir lives directly under trial_parent/render or source/k*/render)
    render_candidates = [os.path.join(local_source_dir, "render")]
    for root, dirs, _ in os.walk(local_source_dir):
        if "render" in dirs:
            render_candidates.append(os.path.join(root, "render"))
    for render_src in render_candidates:
        if not os.path.isdir(render_src):
            continue
        for fn in ["aisbench_result.png", "aisbench_metrics.png"]:
            p = os.path.join(render_src, fn)
            if os.path.exists(p):
                shutil.copy(p, os.path.join(local_case_dir, fn))
    note = res.get("input_len_note", "")
    if res.get("invalid_reasons"):
        note = "; ".join(filter(None, [note] + res["invalid_reasons"]))
    write_case_report(local_case_dir, res, K, N, mode, TARGET_MS[mode], note, block_size=block_size, block_size_source=block_size_source)
    return res, None


def is_valid_trial(row):
    return (
        isinstance(row, dict)
        and row.get("performance_validity", "VALID") == "VALID"
        and row.get("target_status") in ("PASS", "FAIL")
    )


def reconstruct_bracket(done, max_k, saved_lo=None, saved_hi=None):
    """Reconstruct (bracket, phase) from persisted search state and valid history."""
    valid = {str(k): r for k, r in (done or {}).items() if is_valid_trial(r)}
    pass_ks = sorted(int(k) for k, r in valid.items() if r["target_status"] == "PASS")
    fail_ks = sorted(int(k) for k, r in valid.items() if r["target_status"] == "FAIL")

    if 1 in fail_ks:
        return None, "boundary_out_hardware_top"

    if (
        saved_lo is not None
        and saved_hi is not None
        and saved_lo < saved_hi
        and str(saved_lo) in valid
        and valid[str(saved_lo)]["target_status"] == "PASS"
        and str(saved_hi) in valid
        and valid[str(saved_hi)]["target_status"] == "FAIL"
    ):
        lo = max([saved_lo] + [k for k in pass_ks if saved_lo < k < saved_hi])
        hi = min([saved_hi] + [k for k in fail_ks if lo < k < saved_hi])
        return (lo, hi), "binary_search"

    if pass_ks and fail_ks:
        lo = max(pass_ks)
        fails_above = [k for k in fail_ks if k > lo]
        if fails_above:
            return (lo, min(fails_above)), "binary_search"
        hi = min(fail_ks)
        passes_below = [k for k in pass_ks if k < hi]
        if passes_below:
            return (max(passes_below), hi), "binary_search"

    if max_k in pass_ks:
        return None, f"boundary_max_k_pass_K{max_k}"
    return None, "growth"


def select_next_k(done, bracket, max_k):
    """Select the next integer concurrency K to test, or None when search is complete."""
    if bracket is not None:
        lo, hi = bracket
        cands = [k for k in range(lo + 1, hi) if str(k) not in done]
        if not cands:
            return None
        return cands[(len(cands) - 1) // 2]

    if not done:
        return 1
    last = max(int(k) for k in done.keys())
    if last >= max_k:
        return None
    nxt = min(last * 2, max_k)
    if str(nxt) in done:
        return None
    return nxt


def advance_search_state(state, K, res, max_k):
    """Update state and bracket after one valid trial; return (bracket, should_stop)."""
    done = state.setdefault("done", {})
    done[str(K)] = res
    bracket = (
        (state["lo"], state["hi"])
        if state.get("lo") is not None and state.get("hi") is not None
        else None
    )

    if bracket is None:
        if res["target_status"] == "FAIL":
            if K == 1:
                state["lo"] = None
                state["hi"] = None
                state["phase"] = "boundary_out_hardware_top"
                state["status"] = "boundary_out_hardware_top"
                return None, True
            passes_below = [
                int(k) for k, row in done.items()
                if is_valid_trial(row) and row["target_status"] == "PASS" and int(k) < K
            ]
            if not passes_below:
                state["lo"] = None
                state["hi"] = K
                state["phase"] = "boundary_out_hardware_top"
                state["status"] = "boundary_out_hardware_top"
                return None, True
            lo = max(passes_below)
            hi = K
            state["lo"] = lo
            state["hi"] = hi
            state["phase"] = "binary_search"
            return (lo, hi), False
        if K >= max_k:
            state["lo"] = None
            state["hi"] = None
            state["phase"] = f"boundary_max_k_pass_K{K}"
            state["status"] = f"boundary_max_k_pass_K{K}"
            return None, True
        state["phase"] = "growth"
        return None, False

    lo, hi = bracket
    if res["target_status"] == "PASS":
        lo = K
    else:
        hi = K
    state["lo"] = lo
    state["hi"] = hi
    state["phase"] = "binary_search"
    cands = [k for k in range(lo + 1, hi) if str(k) not in done]
    if not cands:
        state["status"] = f"converged_K{lo}"
        return (lo, hi), True
    return (lo, hi), False


def run_search_loop(
    mode,
    state,
    run_fn,
    max_k,
    max_rounds=MAX_ROUNDS,
    block_size=DEFAULT_BLOCK_SIZE,
    block_size_source="default_128",
    on_save=None,
    on_service_check=None,
):
    """Execute or resume the concurrency search loop with explicit state persistence."""
    target_label = "TTFT" if mode == "purep" else "TPOT"
    bracket, phase = reconstruct_bracket(
        state.get("done", {}), max_k, state.get("lo"), state.get("hi")
    )
    state["phase"] = phase
    if bracket is not None:
        state["lo"], state["hi"] = bracket
    elif phase.startswith("boundary_"):
        state["lo"] = None
        state["hi"] = None
        state["status"] = phase
        if on_save:
            on_save(mode, state)
        return state

    while state.get("rounds", 0) < max_rounds:
        done = state.setdefault("done", {})
        K = select_next_k(done, bracket, max_k)
        if K is None:
            if bracket is not None:
                state["status"] = f"converged_K{bracket[0]}"
            elif max_k in {int(k) for k, r in done.items() if is_valid_trial(r) and r["target_status"] == "PASS"}:
                state["status"] = f"boundary_max_k_pass_K{max_k}"
            break

        N = 10 * K
        print(f"\n{'='*70}\n[{datetime.now()}] {mode} K={K} N={N}\n{'='*70}", flush=True)
        res, err = run_fn(mode, K, N, block_size=block_size, block_size_source=block_size_source)
        state["rounds"] = state.get("rounds", 0) + 1
        state.setdefault("log", []).append({
            "K": K, "N": N, "time": str(datetime.now()), "res": (res or {}), "err": err,
        })
        if res is None:
            print(f"K={K} FAILED: {err}", flush=True)
            state["status"] = "failed:" + (err or "")
            if on_save:
                on_save(mode, state)
            if on_service_check:
                on_service_check(mode)
            break

        if not is_valid_trial(res):
            reasons = "; ".join(res.get("invalid_reasons") or [res.get("performance_validity", "INVALID")])
            print(f"K={K} INVALID ({res.get('performance_validity')}): {reasons}", flush=True)
            state.setdefault("invalid", []).append({
                "K": K, "N": N, "time": str(datetime.now()), "res": res, "reasons": res.get("invalid_reasons", []),
            })
            state["status"] = f"invalid_K{K}:{reasons}"
            if on_save:
                on_save(mode, state)
            break

        print(f"K={K}: {target_label}={res[f'{target_label}_avg_ms']}ms status={res['target_status']}", flush=True)
        bracket, should_stop = advance_search_state(state, K, res, max_k)
        if bracket is not None:
            print(f"Bracket: {bracket}", flush=True)
        if on_save:
            on_save(mode, state)
        if should_stop:
            break

    return state


def run_reverify_k(
    mode,
    K,
    state,
    run_fn,
    block_size=DEFAULT_BLOCK_SIZE,
    block_size_source="default_128",
    on_save=None,
):
    """Re-verify a single explicit K without clearing or overwriting prior search history."""
    N = 10 * K
    target_label = "TTFT" if mode == "purep" else "TPOT"
    print(f"\n{'='*70}\n[{datetime.now()}] REVERIFY {mode} K={K} N={N}\n{'='*70}", flush=True)
    res, err = run_fn(mode, K, N, block_size=block_size, block_size_source=block_size_source)
    entry = {
        "K": K,
        "N": N,
        "time": str(datetime.now()),
        "err": err,
        "performance_validity": res.get("performance_validity") if res else "INVALID",
        "target_status": res.get("target_status") if res else "UNVERIFIED",
        "invalid_reasons": res.get("invalid_reasons", []) if res else ([err] if err else []),
        "res": res or {},
    }
    state.setdefault("reverify", []).append(entry)
    state.setdefault("log", []).append({"K": K, "N": N, "time": entry["time"], "reverify": True, "res": (res or {}), "err": err})
    if res is None:
        print(f"REVERIFY K={K} FAILED: {err}", flush=True)
    else:
        print(
            f"REVERIFY K={K}: {target_label}={res.get(f'{target_label}_avg_ms')}ms "
            f"validity={res.get('performance_validity')} status={res.get('target_status')} "
            f"reasons={res.get('invalid_reasons')}",
            flush=True,
        )
    if on_save:
        on_save(mode, state)
    return entry


def load_state(mode):
    sp = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"state_{mode}.json")
    if os.path.exists(sp):
        with open(sp, "r", encoding="utf-8") as f:
            state = json.load(f)
        state.setdefault("done", {})
        state.setdefault("lo", None)
        state.setdefault("hi", None)
        state.setdefault("phase", "growth")
        state.setdefault("status", "running")
        state.setdefault("log", [])
        state.setdefault("invalid", [])
        state.setdefault("reverify", [])
        state.setdefault("rounds", 0)
        return state
    return {
        "done": {},
        "lo": None,
        "hi": None,
        "phase": "growth",
        "status": "running",
        "log": [],
        "invalid": [],
        "reverify": [],
        "rounds": 0,
    }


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

    def _run_fn(m, k_val, n_val, block_size=DEFAULT_BLOCK_SIZE, block_size_source="default_128"):
        return run_one_k(m, k_val, n_val, ssh, state, block_size=block_size, block_size_source=block_size_source)

    def _service_check(m):
        if not service_alive(ssh, m):
            restart_service(ssh, m)

    if args.force_k is not None:
        run_reverify_k(
            mode,
            args.force_k,
            state,
            _run_fn,
            block_size=block_size,
            block_size_source=block_size_source,
            on_save=save_state,
        )
        ssh.close()
        return

    run_search_loop(
        mode,
        state,
        _run_fn,
        max_k=max_k,
        max_rounds=MAX_ROUNDS,
        block_size=block_size,
        block_size_source=block_size_source,
        on_save=save_state,
        on_service_check=_service_check,
    )

    # final summary
    done = state["done"]
    print("\n\n===== FINAL SUMMARY =====", flush=True)
    for k in sorted(done.keys(), key=int):
        r = done[k]
        print(
            f"K={k}: {target_label} avg={r.get(f'{target_label}_avg_ms')}ms "
            f"validity={r.get('performance_validity', 'VALID')} "
            f"status={r.get('target_status')} hit={r.get('hbm_hit_rate')}",
            flush=True,
        )
    print(f"State status: {state['status']}", flush=True)
    ssh.close()


if __name__ == "__main__":
    main()

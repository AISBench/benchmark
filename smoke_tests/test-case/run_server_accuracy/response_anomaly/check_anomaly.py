#!/usr/bin/env python3
"""Validate response anomaly detection smoke artifacts."""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
import sys

EXPECTED_METRICS = (
    "response_anomaly_total", "response_anomaly_normal",
    "response_anomaly_rare_character", "response_anomaly_garbled",
    "response_anomaly_repetition", "response_anomaly_nan_value",
    "response_anomaly_skipped", "response_anomaly_failed",
    "response_anomaly_unavailable", "response_anomaly_unknown",
    "response_anomaly_count", "response_anomaly_rate",
)


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise AssertionError(f"Missing JSONL file: {path}")
    records = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if raw.strip():
            item = json.loads(raw)
            if not isinstance(item, dict):
                raise AssertionError(f"{path}:{line_no} is not a JSON object")
            records.append(item)
    return records


def _iter_zstd_jsonl(path: Path) -> list[dict]:
    import zstandard

    with path.open("rb") as raw_file, zstandard.ZstdDecompressor().stream_reader(raw_file) as reader:
        return [json.loads(line) for line in io.TextIOWrapper(reader, encoding="utf-8") if line.strip()]


def _check_base_outputs(exp_dir: Path, model_abbr: str, dataset_abbr: str, expect_summary_count: int) -> Path:
    for rel in (
        f"logs/infer/{model_abbr}/{dataset_abbr}.out",
        f"logs/eval/{model_abbr}/{dataset_abbr}.out",
        f"logs/response_anomaly/{model_abbr}/{dataset_abbr}.out",
        f"predictions/{model_abbr}/{dataset_abbr}.jsonl",
        f"results/{model_abbr}/{dataset_abbr}.json",
        f"response_anomaly/{model_abbr}/{dataset_abbr}.jsonl",
    ):
        if not (exp_dir / rel).is_file():
            raise AssertionError(f"Missing required artifact: {exp_dir / rel}")
    summaries = sorted((exp_dir / "summary").glob("summary_*.csv"))
    if len(summaries) < expect_summary_count:
        raise AssertionError(f"Expected >= {expect_summary_count} summary CSV(s), found {len(summaries)}")
    return summaries[-1]


def _check_auto_config(exp_dir: Path, model_abbr: str) -> None:
    cfg_root = exp_dir / "response_anomaly_config" / model_abbr
    if not (cfg_root / "configs" / "config.yaml").is_file():
        raise AssertionError(f"Missing auto-generated config.yaml under {cfg_root}")
    mtype_json = cfg_root / "configs" / "mtype_config.json"
    if not mtype_json.is_file() or not json.loads(mtype_json.read_text(encoding="utf-8")):
        raise AssertionError(f"Missing or empty mtype_config.json: {mtype_json}")
    tk2cat_dir = cfg_root / "token2category"
    if not tk2cat_dir.is_dir() or not list(tk2cat_dir.glob("*.json")):
        raise AssertionError(f"Missing auto-generated token2category JSON under {tk2cat_dir}")


def _check_predictions(pred_path: Path, expect_total: int, expect_logprobs_omitted: bool) -> set[tuple]:
    records = _read_jsonl(pred_path)
    if len(records) != expect_total:
        raise AssertionError(f"Expected {expect_total} predictions, got {len(records)}")
    keys = set()
    for rec in records:
        if "origin_logprobs" in rec:
            raise AssertionError(f"origin_logprobs must be omitted from predictions: id={rec.get('id')}")
        if "response_anomaly_payload" in rec:
            raise AssertionError(f"response_anomaly_payload must not stay inline: id={rec.get('id')}")
        if expect_logprobs_omitted and rec.get("logprobs_omitted") is not True:
            raise AssertionError(f"Expected logprobs_omitted=True for id={rec.get('id')}")
        keys.add((rec.get("id"), rec.get("uuid")))
    return keys


def _check_anomaly_results(result_path: Path, pred_keys: set[tuple], args: argparse.Namespace) -> dict[tuple, dict]:
    dedup = {}
    for rec in _read_jsonl(result_path):
        if "id" not in rec or "uuid" not in rec:
            raise AssertionError(f"Anomaly record missing id/uuid: {rec}")
        dedup[(rec["id"], rec["uuid"])] = rec
    active = {k: v for k, v in dedup.items() if k in pred_keys}
    if len(active) != args.expect_total:
        raise AssertionError(f"Expected {args.expect_total} active anomaly results, got {len(active)}")

    statuses, types, anomaly_count = Counter(), Counter(), 0
    for rec in active.values():
        status = rec.get("detection_status")
        statuses[status] += 1
        if status == "completed":
            types[rec.get("anomaly_type_name")] += 1
            anomaly_count += int(bool(rec.get("is_anomaly")))
        elif rec.get("is_anomaly") is not False:
            raise AssertionError(f"Non-completed record must have is_anomaly=False: {rec}")

    for label, actual, expected in (
        ("normal", types["normal"], args.expect_normal),
        ("garbled", types["garbled"], args.expect_garbled),
        ("repetition", types["repetition"], args.expect_repetition),
        ("skipped", statuses["skipped"], args.expect_skipped),
        ("failed", statuses["failed"], args.expect_failed),
        ("unavailable", statuses["unavailable"], args.expect_unavailable),
        ("anomaly_count", anomaly_count, args.expect_anomaly_count),
    ):
        if actual != expected:
            raise AssertionError(f"{label} mismatch: expected {expected}, got {actual} ({dict(statuses)}, {dict(types)})")
    return active


def _check_payload_archive(
    exp_dir: Path, model_abbr: str, dataset_abbr: str,
    retention: str, expect_payload_rows: int, active_results: dict[tuple, dict],
) -> None:
    staging_dir = exp_dir / "response_anomaly" / model_abbr / "payload_staging"
    if staging_dir.exists():
        raise AssertionError(f"payload_staging should be cleaned up: {staging_dir}")
    payload_dir = exp_dir / "response_anomaly" / model_abbr / "payload" / dataset_abbr
    if retention == "none":
        if payload_dir.exists():
            raise AssertionError(f"payload_retention=none must not keep payload dir: {payload_dir}")
        return
    manifest_path = payload_dir / "payload_manifest.json"
    if not manifest_path.is_file():
        raise AssertionError(f"Missing payload_manifest.json: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("format"), manifest.get("compression"), manifest.get("payload_retention")) != (
        "jsonl", "zstd", retention
    ):
        raise AssertionError(f"Unexpected manifest metadata: {manifest}")
    if manifest.get("total_rows") != expect_payload_rows:
        raise AssertionError(f"Expected total_rows={expect_payload_rows}, got {manifest.get('total_rows')}")

    counted = 0
    archived_keys = set()
    for shard in manifest.get("shards", []):
        shard_path = payload_dir / shard["file"]
        if not shard_path.is_file() or shard_path.stat().st_size != shard["size_bytes"]:
            raise AssertionError(f"Shard missing or size mismatch: {shard_path}")
        if hashlib.sha256(shard_path.read_bytes()).hexdigest() != shard["sha256"]:
            raise AssertionError(f"Shard sha256 mismatch: {shard_path}")
        rows = _iter_zstd_jsonl(shard_path)
        if len(rows) != shard["rows"]:
            raise AssertionError(f"Shard row count mismatch for {shard_path}")
        counted += len(rows)
        for row in rows:
            payload = row.get("response_anomaly_payload")
            if not isinstance(payload, dict) or not payload.get("tokens") or not payload.get("topk_logprobs"):
                raise AssertionError(f"Archived payload missing tokens/topk_logprobs: {row}")
            key = (row.get("id"), row.get("uuid"))
            rec = active_results.get(key)
            if rec is None:
                raise AssertionError(f"Archived payload identity {key} not in active anomaly results")
            if key in archived_keys:
                raise AssertionError(f"Duplicate archived payload identity across shards: {key}")
            archived_keys.add(key)
            if retention == "anomalies" and rec.get("detection_status") == "completed" and not rec.get("is_anomaly"):
                raise AssertionError(f"Unexpected normal case archived under retention=anomalies: {key}")
    if counted != expect_payload_rows:
        raise AssertionError(f"Summed shard rows {counted} != expected {expect_payload_rows}")


def _check_summary_csv(summary_csv: Path, model_abbr: str, dataset_abbr: str, expected: dict[str, str]) -> None:
    with summary_csv.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    if not rows:
        raise AssertionError(f"Summary CSV is empty: {summary_csv}")
    header = rows[0]
    cols = [header.index(c) for c in ("dataset", "version", "metric", "mode", model_abbr)]
    ds_i, ver_i, met_i, mode_i, mod_i = cols
    anomaly_rows = [
        r for r in rows[1:] if len(r) > max(cols) and r[ds_i] == dataset_abbr and r[mode_i] == "response_anomaly"
    ]
    if tuple(r[met_i] for r in anomaly_rows) != EXPECTED_METRICS:
        raise AssertionError(f"Summary anomaly metric order mismatch in {summary_csv}")
    for r in anomaly_rows:
        if r[ver_i] != "-":
            raise AssertionError(f"Expected version='-' for anomaly summary row, got {r}")
        if r[mod_i] != expected[r[met_i]]:
            raise AssertionError(f"{r[met_i]} mismatch: expected {expected[r[met_i]]!r}, got {r[mod_i]!r}")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--exp-dir", "--model-abbr", "--dataset-abbr", "--expect-rate"):
        parser.add_argument(flag, required=True, type=Path if flag == "--exp-dir" else str)
    parser.add_argument("--retention", required=True, choices=("all", "anomalies", "none"))
    for flag in ("--expect-total", "--expect-anomaly-count", "--expect-payload-rows"):
        parser.add_argument(flag, required=True, type=int)
    for flag in ("--expect-normal", "--expect-garbled", "--expect-repetition",
                 "--expect-skipped", "--expect-failed", "--expect-unavailable"):
        parser.add_argument(flag, type=int, default=0)
    parser.add_argument("--expect-summary-count", type=int, default=1)
    parser.add_argument("--expect-logprobs-omitted", action="store_true")
    parser.add_argument("--check-auto-config", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    summary_csv = _check_base_outputs(args.exp_dir, args.model_abbr, args.dataset_abbr, args.expect_summary_count)
    if args.check_auto_config:
        _check_auto_config(args.exp_dir, args.model_abbr)
    pred_keys = _check_predictions(
        args.exp_dir / "predictions" / args.model_abbr / f"{args.dataset_abbr}.jsonl",
        args.expect_total,
        args.expect_logprobs_omitted,
    )
    active = _check_anomaly_results(
        args.exp_dir / "response_anomaly" / args.model_abbr / f"{args.dataset_abbr}.jsonl",
        pred_keys,
        args,
    )
    _check_payload_archive(
        args.exp_dir, args.model_abbr, args.dataset_abbr, args.retention, args.expect_payload_rows, active
    )
    _check_summary_csv(
        summary_csv,
        args.model_abbr,
        args.dataset_abbr,
        {
            "response_anomaly_total": str(args.expect_total),
            "response_anomaly_normal": str(args.expect_normal),
            "response_anomaly_rare_character": "0",
            "response_anomaly_garbled": str(args.expect_garbled),
            "response_anomaly_repetition": str(args.expect_repetition),
            "response_anomaly_nan_value": "0",
            "response_anomaly_skipped": str(args.expect_skipped),
            "response_anomaly_failed": str(args.expect_failed),
            "response_anomaly_unavailable": str(args.expect_unavailable),
            "response_anomaly_unknown": "0",
            "response_anomaly_count": str(args.expect_anomaly_count),
            "response_anomaly_rate": str(args.expect_rate),
        },
    )
    print(f"[PASS] response anomaly validation succeeded for {args.exp_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

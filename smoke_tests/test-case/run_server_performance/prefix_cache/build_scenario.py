#!/usr/bin/env python3
"""Fill a Prefix Cache smoke scenario template with runtime paths and service URLs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--base-url", required=True)
    args = parser.parse_args()

    scenario = json.loads(args.template.read_text(encoding="utf-8"))
    base_url = args.base_url.rstrip("/")
    scenario["tokenizer"]["path"] = args.tokenizer
    scenario["corpus"]["path"] = args.corpus
    scenario["run"]["output_dir"] = args.output_dir
    scenario["aisbench"]["config"] = args.config
    scenario["service"]["inference_url"] = f"{base_url}/v1/completions"
    scenario["service"]["metrics_url"] = f"{base_url}/metrics"
    scenario["service"]["reset_url"] = f"{base_url}/reset_prefix_cache"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scenario, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

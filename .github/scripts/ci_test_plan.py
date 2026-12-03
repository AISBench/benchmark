#!/usr/bin/env python3
"""Decide which CI test suites a pull request has to run.

The rule table lives in ``.github/ci/test_selection_map.json`` so that it can be
maintained without touching the workflow.  Paths that are not covered by the
table fall back to the full unit-test suite instead of being skipped silently.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

DEFAULT_MAP = Path(__file__).resolve().parents[1] / "ci" / "test_selection_map.json"

# Suite name in the map -> workflow output key.  The workflow relies on these
# exact keys, so they stay fixed even if the map gains new entries.
SUITE_OUTPUTS: Dict[str, str] = {
    "core": "run_core",
    "prefix_cache": "run_prefix_cache",
    "ascend_skill": "run_ascend_skill",
    "devflow_skill": "run_devflow_skill",
}


def normalize_path(path: str) -> str:
    """Normalize a path reported by git into a repository-relative POSIX path."""
    normalized = path.strip().lstrip("\ufeff").replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    return normalized.lstrip("/")


def matches(path: str, pattern: str) -> bool:
    """Match ``path`` against a glob pattern with ``**`` support."""
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        return path == prefix or path.startswith(prefix + "/")
    if pattern.startswith("**/"):
        return fnmatch.fnmatchcase(path, pattern) or fnmatch.fnmatchcase(path, pattern[3:])
    return fnmatch.fnmatchcase(path, pattern)


def match_any(path: str, patterns: Sequence[str]) -> bool:
    return any(matches(path, pattern) for pattern in patterns)


def load_mapping(map_path: Path | str = DEFAULT_MAP) -> Dict:
    """Load and validate the rule table."""
    with open(map_path, encoding="utf-8") as handle:
        mapping = json.load(handle)

    suites = mapping.get("suites")
    if not isinstance(suites, dict):
        raise ValueError(f"invalid test selection map {map_path}: missing 'suites' object")
    unknown = sorted(set(suites) - set(SUITE_OUTPUTS))
    if unknown:
        raise ValueError(
            f"invalid test selection map {map_path}: unknown suite(s) {', '.join(unknown)}; "
            f"expected a subset of {', '.join(sorted(SUITE_OUTPUTS))}"
        )
    for name, patterns in suites.items():
        if not isinstance(patterns, list) or not all(isinstance(item, str) for item in patterns):
            raise ValueError(f"invalid test selection map {map_path}: suite '{name}' must be a list of glob strings")
    ignore = mapping.get("ignore", [])
    if not isinstance(ignore, list) or not all(isinstance(item, str) for item in ignore):
        raise ValueError(f"invalid test selection map {map_path}: 'ignore' must be a list of glob strings")
    return mapping


def plan(changed_files: Iterable[str], mapping: Dict, full: bool = False) -> Dict:
    """Return the suites to run for ``changed_files``.

    Unknown paths and an empty change list fall back to ``core`` (the full unit
    test suite) because a silent skip would lose coverage.
    """
    results = {output: False for output in SUITE_OUTPUTS.values()}
    changed = [normalize_path(item) for item in changed_files]
    changed = [item for item in changed if item]

    if full:
        for output in results:
            results[output] = True
        return {
            **results,
            "mode": "full",
            "matched_suites": sorted(SUITE_OUTPUTS),
            "ignored": [],
            "unmapped": [],
            "reason": "full run requested (schedule, workflow_dispatch or force-full-ut label)",
        }

    ignored: List[str] = []
    unmapped: List[str] = []
    matched_suites = set()

    for path in changed:
        if match_any(path, mapping.get("ignore", [])):
            ignored.append(path)
            continue
        hit = False
        for suite, patterns in mapping["suites"].items():
            if match_any(path, patterns):
                results[SUITE_OUTPUTS[suite]] = True
                matched_suites.add(suite)
                hit = True
        if not hit:
            unmapped.append(path)

    fallback = bool(unmapped) or not changed
    if fallback:
        results["run_core"] = True

    if fallback and unmapped:
        reason = "unmapped paths fall back to the full unit-test suite: " + ", ".join(unmapped)
    elif fallback:
        reason = "no changed file detected, fall back to the full unit-test suite"
    elif not matched_suites:
        reason = "docs or non-code resources only, unit tests are skipped"
    else:
        reason = "matched suites: " + ", ".join(sorted(matched_suites))

    return {
        **results,
        "mode": "diff",
        "matched_suites": sorted(matched_suites),
        "ignored": ignored,
        "unmapped": unmapped,
        "reason": reason,
    }


def write_github_output(result: Dict, output_path: str) -> None:
    """Append the plan to ``$GITHUB_OUTPUT``."""
    reason = result["reason"].replace("\n", " ")
    with open(output_path, "a", encoding="utf-8") as handle:
        for output in SUITE_OUTPUTS.values():
            handle.write(f"{output}={str(result[output]).lower()}\n")
        handle.write(f"plan_mode={result['mode']}\n")
        handle.write(f"reason={reason}\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select AISBench CI test suites from changed files")
    parser.add_argument("--changed-files", help="file containing one changed path per line")
    parser.add_argument("--map", dest="map_path", default=str(DEFAULT_MAP), help="path to the rule table")
    parser.add_argument("--full", action="store_true", help="force every suite to run")
    parser.add_argument("--github-output", help="append the result to this $GITHUB_OUTPUT file")
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    args = parser.parse_args(argv)

    if args.changed_files:
        with open(args.changed_files, encoding="utf-8") as handle:
            changed_files = [line for line in handle.read().splitlines() if line.strip()]
    else:
        changed_files = []

    result = plan(changed_files, load_mapping(args.map_path), full=args.full)

    if args.github_output:
        write_github_output(result, args.github_output)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"mode: {result['mode']}")
        print(f"reason: {result['reason']}")
        for output in SUITE_OUTPUTS.values():
            print(f"{output}: {str(result[output]).lower()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

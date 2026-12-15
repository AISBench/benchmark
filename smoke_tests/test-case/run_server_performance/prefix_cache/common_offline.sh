#!/bin/bash
# 离线 Prefix Cache 用例共享逻辑：只构建 Scenario 并执行 inspect/prepare/validate/analyze，
# 不启动模拟器、不运行 AISBench，便于低成本的原子化用例并行执行。

PREFIX_CACHE_GROUP_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
PREFIX_CACHE_BASE_SCENARIO="${PREFIX_CACHE_GROUP_DIR}/scenarios/base_text.json"
PREFIX_CACHE_CORPUS="${PREFIX_CACHE_CORPUS:-${PREFIX_CACHE_GROUP_DIR}/corpus/gsm8k_smoke.jsonl}"

: "${AISBENCH_SMOKE_MODEL_PATH:?请通过 smoke_tests/scripts/run_steps.sh 运行，或显式导出 AISBENCH_SMOKE_MODEL_PATH}"

build_scenario_file() {
    # 用法：build_scenario_file <out> <output_dir> [--set PATH=JSON ...]
    local out=$1
    local output_dir=$2
    shift 2
    python3 "${PREFIX_CACHE_GROUP_DIR}/build_scenario.py" \
        --template "${PREFIX_CACHE_BASE_SCENARIO}" \
        --out "${out}" \
        --tokenizer "${AISBENCH_SMOKE_MODEL_PATH}" \
        --corpus "${PREFIX_CACHE_CORPUS}" \
        --output-dir "${output_dir}" \
        --config "$(realpath "${PROJECT_PATH}/../plugins/prefix_cache/config_examples/prefix_cache_perf.py")" \
        --base-url "http://127.0.0.1:1" \
        "$@"
}

latest_artifact() {
    find "$1" -name "$2" | sort | tail -n 1
}

prepare_offline() {
    # 用法：prepare_offline <scenario> <case_output>，成功时在 stdout 输出 manifest 路径
    local scenario=$1
    local case_output=$2
    python3 -m ais_bench_prefix_cache.cli prepare --scenario "${scenario}" --mode text \
        >"${case_output}/prepare.json" || return 1
    local manifest
    manifest=$(latest_artifact "${case_output}/outputs" '*.manifest.json')
    if [ -z "${manifest}" ]; then
        echo "[ERROR] 未找到 prepare 生成的 manifest" >&2
        return 1
    fi
    python3 -m ais_bench_prefix_cache.cli validate --manifest "${manifest}" \
        >"${case_output}/validate.json" || return 1
    echo "${manifest}"
}

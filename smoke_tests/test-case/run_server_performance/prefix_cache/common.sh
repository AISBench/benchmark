#!/bin/bash
# 共享逻辑：为每个 Prefix Cache 冒烟用例启动独占的单进程模拟器，
# 依次执行 inspect -> prepare -> validate -> run，并断言 analysis 产物与运行日志。

PREFIX_CACHE_SIM_DIR=$(realpath "${PROJECT_PATH}/../tools/infer_serve_simulator")
PREFIX_CACHE_GROUP_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
PREFIX_CACHE_SIM_PID=""
PREFIX_CACHE_SIM_PORT=""

# 用例前置：模型词表路径由 run_steps.sh 导出；直接跑 run.sh 时给出显式提示，
# 避免把空串传给 AutoTokenizer.from_pretrained 后报难以定位的错误。
: "${AISBENCH_SMOKE_MODEL_PATH:?请通过 smoke_tests/scripts/run_steps.sh 运行，或显式导出 AISBENCH_SMOKE_MODEL_PATH}"
if [ -z "${AISBENCH_SIM_PREFIX_CACHE_CONFIG:-}" ]; then
    export AISBENCH_SIM_PREFIX_CACHE_CONFIG='{"enabled":true}'
fi

_find_free_port() {
    python3 - <<'PY'
import socket

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
print(sock.getsockname()[1])
sock.close()
PY
}

start_prefix_cache_simulator() {
    # Prefix Cache 统计状态保存在进程内，必须单 worker 启动才能得到全局一致指标。
    # bind->close->gunicorn 之间存在端口竞态，失败时换端口重试。
    local log_file=$1
    : >"${log_file}"
    local attempt wait
    for attempt in 1 2 3; do
        PREFIX_CACHE_SIM_PORT=$(_find_free_port) || return 1
        PYTHONPATH="${PREFIX_CACHE_SIM_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
            gunicorn -w=1 -b="127.0.0.1:${PREFIX_CACHE_SIM_PORT}" \
            flask_service:app --worker-class gevent --chdir "${PREFIX_CACHE_SIM_DIR}" \
            >>"${log_file}" 2>&1 &
        PREFIX_CACHE_SIM_PID=$!
        local probe probe_code probe_body worker_pid
        for wait in $(seq 1 30); do
            probe=$(curl -s --noproxy '*' --max-time 2 -w '\n%{http_code}' \
                "http://127.0.0.1:${PREFIX_CACHE_SIM_PORT}/active_connections")
            probe_code=${probe##*$'\n'}
            probe_body=${probe%$'\n'*}
            if [ "${probe_code}" = "200" ] && kill -0 "${PREFIX_CACHE_SIM_PID}" 2>/dev/null; then
                worker_pid=$(printf '%s' "${probe_body}" | python3 -c \
                    'import json,sys; print(str(json.load(sys.stdin).get("active_connections", "")).split(":")[0].strip())' \
                    2>/dev/null)
                if [ -n "${worker_pid}" ] && \
                   [ "$(ps -o ppid= -p "${worker_pid}" 2>/dev/null | tr -d ' ')" = "${PREFIX_CACHE_SIM_PID}" ]; then
                    return 0
                fi
            fi
            if ! kill -0 "${PREFIX_CACHE_SIM_PID}" 2>/dev/null; then
                echo "[WARNING] 模拟器在端口 ${PREFIX_CACHE_SIM_PORT} 提前退出，重试 ${attempt}/3"
                break
            fi
            sleep 0.5
        done
        if kill -0 "${PREFIX_CACHE_SIM_PID}" 2>/dev/null; then
            echo "[WARNING] 模拟器在端口 ${PREFIX_CACHE_SIM_PORT} 启动超时，重试 ${attempt}/3"
            kill "${PREFIX_CACHE_SIM_PID}" 2>/dev/null
            wait "${PREFIX_CACHE_SIM_PID}" 2>/dev/null
        fi
        PREFIX_CACHE_SIM_PID=""
        sleep 0.2
    done
    echo "[ERROR] 模拟器启动失败，日志：${log_file}"
    echo "[ERROR] 若日志为 JSONDecodeError，请检查 AISBENCH_SIM_PREFIX_CACHE_CONFIG 是否为合法 JSON"
    tail -n 5 "${log_file}" 2>/dev/null
    return 1
}

stop_prefix_cache_simulator() {
    if [ -n "${PREFIX_CACHE_SIM_PID}" ] && kill -0 "${PREFIX_CACHE_SIM_PID}" 2>/dev/null; then
        kill "${PREFIX_CACHE_SIM_PID}" 2>/dev/null
        wait "${PREFIX_CACHE_SIM_PID}" 2>/dev/null
    fi
    PREFIX_CACHE_SIM_PID=""
}

run_prefix_cache_case() {
    local case_dir=$1
    local case_output=$2
    local mode=$3
    shift 3
    local check_args=("$@")
    local run_id
    run_id=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["run"]["run_id"])' \
        "${case_dir}/scenario.json") || return 1
    local warning_pp
    warning_pp=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["validation"]["actual_warning_pp"])' \
        "${case_dir}/scenario.json") || return 1

    rm -rf "${case_output}"
    mkdir -p "${case_output}"

    echo -e "\033[1;32m[1/4]\033[0m Start dedicated simulator for ${run_id}"
    start_prefix_cache_simulator "${case_output}/simulator.log" || return 1

    local runtime_scenario="${case_output}/scenario.runtime.json"
    local output_dir="${case_output}/outputs/${run_id}"
    python3 "${PREFIX_CACHE_GROUP_DIR}/build_scenario.py" \
        --template "${case_dir}/scenario.json" \
        --out "${runtime_scenario}" \
        --tokenizer "${AISBENCH_SMOKE_MODEL_PATH}" \
        --corpus "${PREFIX_CACHE_GROUP_DIR}/corpus/gsm8k_smoke.jsonl" \
        --output-dir "${output_dir}" \
        --config "$(realpath "${PROJECT_PATH}/../plugins/prefix_cache/config_examples/prefix_cache_perf.py")" \
        --base-url "http://127.0.0.1:${PREFIX_CACHE_SIM_PORT}" || return 1

    echo -e "\033[1;32m[2/4]\033[0m inspect / prepare / validate"
    python3 -m ais_bench_prefix_cache.cli inspect --scenario "${runtime_scenario}" \
        >"${case_output}/inspect.json" || return 1
    python3 -m ais_bench_prefix_cache.cli prepare --scenario "${runtime_scenario}" --mode text || return 1
    local manifest
    manifest=$(find "${case_output}/outputs" -name '*.manifest.json' | sort | tail -n 1)
    if [ -z "${manifest}" ]; then
        echo "[ERROR] 未找到 prepare 生成的 manifest"
        return 1
    fi
    python3 -m ais_bench_prefix_cache.cli validate --manifest "${manifest}" || return 1

    echo -e "\033[1;32m[3/4]\033[0m run"
    python3 -m ais_bench_prefix_cache.cli run --scenario "${runtime_scenario}" || return 1

    echo -e "\033[1;32m[4/4]\033[0m verify analysis"
    local run_log
    run_log=$(find "${case_output}/outputs" -path '*/log/*.run.log' | sort | tail -n 1)
    python3 "${PREFIX_CACHE_GROUP_DIR}/check_analysis.py" \
        --output-root "${case_output}/outputs" --mode "${mode}" \
        --warning-pp "${warning_pp}" --log "${run_log}" "${check_args[@]}" || return 1
    return 0
}

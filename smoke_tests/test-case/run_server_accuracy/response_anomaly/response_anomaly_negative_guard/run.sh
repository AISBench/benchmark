#!/bin/bash
source "$(dirname "$(readlink -f "$0")")/../common.sh"
init_anomaly_case "$0"

CONFIG_DIR="${CASE_OUTPUT_PATH}/configs"
CORPUS="${GROUP_DIR}/corpus/anomaly_small.jsonl"
write_anomaly_model_config "${CONFIG_DIR}" "${CASE_NAME}_chat" "general_chat" "aisbench-smoke-anomaly/mixed" 16 2
write_anomaly_model_config "${CONFIG_DIR}" "${CASE_NAME}_general" "general" "qwen" 16 2

expect_rejected() {
    local cfg_name="$1" work_dir="$2" expected="$3" log_file="$4"
    shift 4
    if ais_bench --models "${cfg_name}" --custom-dataset-path "${CORPUS}" --custom-dataset-data-type qa \
        --config-dir "${CONFIG_DIR}" --work-dir "${work_dir}" --response-anomaly "$@" > "${log_file}" 2>&1; then
        cat "${log_file}"; echo "[ERROR] Expected rejection (${expected}) but command succeeded"; exit $ret_failed
    fi
    cat "${log_file}" >> "${TMPLOG_PATH}"
    grep -q "${expected}" "${log_file}" || { cat "${log_file}"; echo "[ERROR] Missing expected error: ${expected}"; exit $ret_failed; }
}

echo -e "\033[1;32m[1/2]\033[0m Test case - ${CASE_NAME} (reject perf mode)"
expect_rejected "${CASE_NAME}_chat" "${CASE_OUTPUT_PATH}/perf_work" "not supported in mode 'perf'" "${CASE_OUTPUT_PATH}/reject_perf.log" --mode perf
echo -e "\033[1;32m[2/2]\033[0m Test case - ${CASE_NAME} (reject non-chat model)"
expect_rejected "${CASE_NAME}_general" "${CASE_OUTPUT_PATH}/model_work" "not supported for model type 'VLLMCustomAPI'" "${CASE_OUTPUT_PATH}/reject_model.log"
exit $ret_ok

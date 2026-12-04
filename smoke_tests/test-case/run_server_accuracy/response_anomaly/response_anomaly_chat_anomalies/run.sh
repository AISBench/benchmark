#!/bin/bash
set -o pipefail
source "$(dirname "$(readlink -f "$0")")/../common.sh"
init_anomaly_case "$0"

CONFIG_DIR="${CASE_OUTPUT_PATH}/configs"
write_anomaly_model_config "${CONFIG_DIR}" "${CASE_NAME}" "general_chat" "aisbench-smoke-anomaly/mixed" 192 4

echo -e "\033[1;32m[1/1]\033[0m Test case - ${CASE_NAME}"
run_anomaly_eval "${CASE_NAME}" "${GROUP_DIR}/corpus/anomaly_mixed.jsonl" "${CONFIG_DIR}" "${CASE_OUTPUT_PATH}" || exit $ret_failed
TIMESTAMP=$(extract_exp_timestamp "${TMPLOG_PATH}") || exit $ret_failed

python3 "${GROUP_DIR}/check_anomaly.py" \
    --exp-dir "${CASE_OUTPUT_PATH}/${TIMESTAMP}" --model-abbr "vllm-api-general-chat" --dataset-abbr "anomaly_mixed" \
    --retention "anomalies" --expect-total 4 --expect-normal 2 --expect-garbled 1 --expect-repetition 1 \
    --expect-anomaly-count 2 --expect-rate "50.00" --expect-payload-rows 2 --expect-logprobs-omitted --check-auto-config || exit $ret_failed
exit $ret_ok

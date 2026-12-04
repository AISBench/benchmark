#!/bin/bash
set -o pipefail
source "$(dirname "$(readlink -f "$0")")/../common.sh"
init_anomaly_case "$0"

CONFIG_DIR="${CASE_OUTPUT_PATH}/configs"
write_anomaly_model_config "${CONFIG_DIR}" "${CASE_NAME}" "general_chat" "aisbench-smoke-anomaly/no-logprobs" 16 2

echo -e "\033[1;32m[1/1]\033[0m Test case - ${CASE_NAME}"
run_anomaly_eval "${CASE_NAME}" "${GROUP_DIR}/corpus/anomaly_small.jsonl" "${CONFIG_DIR}" "${CASE_OUTPUT_PATH}" || exit $ret_failed
TIMESTAMP=$(extract_exp_timestamp "${TMPLOG_PATH}") || exit $ret_failed

python3 "${GROUP_DIR}/check_anomaly.py" \
    --exp-dir "${CASE_OUTPUT_PATH}/${TIMESTAMP}" --model-abbr "vllm-api-general-chat" --dataset-abbr "anomaly_small" \
    --retention "anomalies" --expect-total 2 --expect-skipped 2 --expect-anomaly-count 0 --expect-rate "-" --expect-payload-rows 0 || exit $ret_failed
exit $ret_ok

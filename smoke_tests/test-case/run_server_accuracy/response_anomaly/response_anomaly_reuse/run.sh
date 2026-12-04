#!/bin/bash
set -o pipefail
source "$(dirname "$(readlink -f "$0")")/../common.sh"
init_anomaly_case "$0"

CONFIG_DIR="${CASE_OUTPUT_PATH}/configs"
CORPUS="${GROUP_DIR}/corpus/anomaly_small.jsonl"
write_anomaly_model_config "${CONFIG_DIR}" "${CASE_NAME}" "general_chat" "aisbench-smoke-anomaly/mixed" 160 2

echo -e "\033[1;32m[1/2]\033[0m Test case - ${CASE_NAME} (initial run)"
run_anomaly_eval "${CASE_NAME}" "${CORPUS}" "${CONFIG_DIR}" "${CASE_OUTPUT_PATH}" --response-anomaly-payload-retention anomalies || exit $ret_failed
TIMESTAMP=$(extract_exp_timestamp "${TMPLOG_PATH}") || exit $ret_failed
python3 "${GROUP_DIR}/check_anomaly.py" \
    --exp-dir "${CASE_OUTPUT_PATH}/${TIMESTAMP}" --model-abbr "vllm-api-general-chat" --dataset-abbr "anomaly_small" \
    --retention "anomalies" --expect-total 2 --expect-normal 1 --expect-garbled 1 \
    --expect-anomaly-count 1 --expect-rate "50.00" --expect-payload-rows 1 --expect-logprobs-omitted --check-auto-config || exit $ret_failed

sleep 1
echo -e "\033[1;32m[2/2]\033[0m Test case - ${CASE_NAME} (reuse run)"
run_anomaly_eval "${CASE_NAME}" "${CORPUS}" "${CONFIG_DIR}" "${CASE_OUTPUT_PATH}" --reuse "${TIMESTAMP}" --response-anomaly-payload-retention anomalies || exit $ret_failed
python3 "${GROUP_DIR}/check_anomaly.py" \
    --exp-dir "${CASE_OUTPUT_PATH}/${TIMESTAMP}" --model-abbr "vllm-api-general-chat" --dataset-abbr "anomaly_small" \
    --retention "anomalies" --expect-total 2 --expect-normal 1 --expect-garbled 1 \
    --expect-anomaly-count 1 --expect-rate "50.00" --expect-payload-rows 1 --expect-summary-count 2 --expect-logprobs-omitted --check-auto-config || exit $ret_failed

ANOMALY_LOG="${CASE_OUTPUT_PATH}/${TIMESTAMP}/logs/response_anomaly/vllm-api-general-chat/anomaly_small.out"
grep -q "Found 2 completed response anomaly results in cache" "${ANOMALY_LOG}" || { echo "[ERROR] Missing cache-hit log"; exit $ret_failed; }
exit $ret_ok

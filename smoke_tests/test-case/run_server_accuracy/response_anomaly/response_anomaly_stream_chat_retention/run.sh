#!/bin/bash
set -o pipefail
source "$(dirname "$(readlink -f "$0")")/../common.sh"
init_anomaly_case "$0"

CONFIG_DIR="${CASE_OUTPUT_PATH}/configs"
CORPUS="${GROUP_DIR}/corpus/anomaly_small.jsonl"
write_anomaly_model_config "${CONFIG_DIR}" "${CASE_NAME}" "stream_chat" "aisbench-smoke-anomaly/mixed" 160 2
WORK_ALL="${CASE_OUTPUT_PATH}/retention_all"
WORK_NONE="${CASE_OUTPUT_PATH}/retention_none"
mkdir -p "${WORK_ALL}" "${WORK_NONE}"

echo -e "\033[1;32m[1/2]\033[0m Test case - ${CASE_NAME} (stream + payload_retention=all)"
run_anomaly_eval "${CASE_NAME}" "${CORPUS}" "${CONFIG_DIR}" "${WORK_ALL}" --response-anomaly-payload-retention all || exit $ret_failed
TS_ALL=$(extract_exp_timestamp "${TMPLOG_PATH}") || exit $ret_failed
python3 "${GROUP_DIR}/check_anomaly.py" \
    --exp-dir "${WORK_ALL}/${TS_ALL}" --model-abbr "vllm-api-stream-chat" --dataset-abbr "anomaly_small" \
    --retention "all" --expect-total 2 --expect-normal 1 --expect-garbled 1 \
    --expect-anomaly-count 1 --expect-rate "50.00" --expect-payload-rows 2 --check-auto-config || exit $ret_failed

echo -e "\033[1;32m[2/2]\033[0m Test case - ${CASE_NAME} (stream + payload_retention=none)"
run_anomaly_eval "${CASE_NAME}" "${CORPUS}" "${CONFIG_DIR}" "${WORK_NONE}" --response-anomaly-payload-retention none || exit $ret_failed
TS_NONE=$(extract_exp_timestamp "${TMPLOG_PATH}") || exit $ret_failed
python3 "${GROUP_DIR}/check_anomaly.py" \
    --exp-dir "${WORK_NONE}/${TS_NONE}" --model-abbr "vllm-api-stream-chat" --dataset-abbr "anomaly_small" \
    --retention "none" --expect-total 2 --expect-normal 1 --expect-garbled 1 \
    --expect-anomaly-count 1 --expect-rate "50.00" --expect-payload-rows 0 || exit $ret_failed
exit $ret_ok

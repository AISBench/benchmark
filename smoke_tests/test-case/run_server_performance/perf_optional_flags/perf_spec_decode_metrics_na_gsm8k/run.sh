#!/bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

CUR_DIR=$(dirname $(readlink -f $0))
CASE_NAME=$(basename "$CUR_DIR")
LAST_3_DIRNAME=$(echo $CUR_DIR | rev | cut -d'/' -f1-3 | rev)
CASE_OUTPUT_PATH=${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}
AIS_BENCH_CODE_CONFIGS_DIR=${PROJECT_PATH}/../ais_bench/benchmark/configs
TMPLOG=${CUR_DIR}/tmplog.txt

mkdir -p ${CASE_OUTPUT_PATH}
rm -rf ${CASE_OUTPUT_PATH}/*

cp -r ${CUR_DIR}/ais_bench_configs/* ${AIS_BENCH_CODE_CONFIGS_DIR}/

{
    echo ""
    echo "models[0]['host_ip'] = '${AISBENCH_SMOKE_SERVICE_IP}'"
    echo "models[0]['host_port'] = ${AISBENCH_SMOKE_SERVICE_PORT}"
    echo "models[0]['path'] = '${AISBENCH_SMOKE_MODEL_PATH}'"
} >> "${AIS_BENCH_CODE_CONFIGS_DIR}/models/vllm_api/${CASE_NAME}.py"

echo -e "\033[1;32m[1/1]\033[0m Test case - ${CASE_NAME}"
rm -f ${TMPLOG}

# The simulator ships /metrics with metrics.mode=static_counters by default, so the
# before/after snapshots are identical and the spec-decode collector takes the N/A
# branch (workers.py: "No spec decode activity detected during benchmark window").
set -o pipefail
ais_bench --models ${CASE_NAME} --datasets ${CASE_NAME} --work-dir ${CASE_OUTPUT_PATH} \
    --mode perf --spec-decode --num-warmups 0 --num-prompts 8 2>&1 | tee ${TMPLOG}
if [ $? -ne 0 ]; then
    echo "Perf run with --spec-decode: Failed"
    exit $ret_failed
fi

WORK_DIR_INFO=$(grep 'Current exp folder: ' ${TMPLOG})
TIMESTAMP="${WORK_DIR_INFO##*/}"
CURR_OUTPUT_PATH=${CASE_OUTPUT_PATH}/${TIMESTAMP}
SPEC_RESULT_PATH=$(ls ${CURR_OUTPUT_PATH}/performances/spec_decode_*.json 2>/dev/null | head -n 1)

if [ -z "${SPEC_RESULT_PATH}" ]; then
    echo "Can't find spec_decode_*.json under ${CURR_OUTPUT_PATH}/performances"
    exit $ret_failed
fi

python3 - "${SPEC_RESULT_PATH}" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as f:
    result = json.load(f)
assert result.get("status") == "na", f"expected status=na, got {result.get('status')}"
err = result.get("error") or ""
assert "No spec decode activity detected during benchmark window" in err, f"unexpected error: {err}"
print(f"spec decode N/A result verified: {sys.argv[1]}")
PY
if [ $? -ne 0 ]; then
    exit $ret_failed
fi

if grep -q "Traceback" ${TMPLOG}; then
    echo "Traceback found in ${TMPLOG}"
    exit $ret_failed
fi

exit $ret_ok

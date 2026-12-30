#!/bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

CUR_DIR=$(dirname $(readlink -f $0))
CASE_NAME=$(basename "$CUR_DIR")
LAST_3_DIRNAME=$(echo $CUR_DIR | rev | cut -d'/' -f1-3 | rev)
CASE_OUTPUT_PATH=${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}
AIS_BENCH_CODE_CONFIGS_DIR=${PROJECT_PATH}/../ais_bench/benchmark/configs
LOG_0=${CUR_DIR}/tmplog_warmup_0.txt
LOG_4=${CUR_DIR}/tmplog_warmup_4.txt

mkdir -p ${CASE_OUTPUT_PATH}
rm -rf ${CASE_OUTPUT_PATH}/*

cp -r ${CUR_DIR}/ais_bench_configs/* ${AIS_BENCH_CODE_CONFIGS_DIR}/

{
    echo ""
    echo "models[0]['host_ip'] = '${AISBENCH_SMOKE_SERVICE_IP}'"
    echo "models[0]['host_port'] = ${AISBENCH_SMOKE_SERVICE_PORT}"
    echo "models[0]['path'] = '${AISBENCH_SMOKE_MODEL_PATH}'"
} >> "${AIS_BENCH_CODE_CONFIGS_DIR}/models/vllm_api/${CASE_NAME}.py"

echo -e "\033[1;32m[1/2]\033[0m Test case - ${CASE_NAME} (--num-warmups 0)"
rm -f ${LOG_0}

# --debug keeps infer subprocess output on this stdout so the warmup summary line
# is visible; warm_up() prints "Warmup size is 0, skip..." when the count is 0.
set -o pipefail
ais_bench --models ${CASE_NAME} --datasets ${CASE_NAME} --work-dir ${CASE_OUTPUT_PATH}/warmup_0 \
    --mode perf --debug --num-warmups 0 --num-prompts 4 2>&1 | tee ${LOG_0}
if [ $? -ne 0 ]; then
    echo "Perf run with --num-warmups 0: Failed"
    exit $ret_failed
fi

if ! grep -q "Warmup size is 0, skip" ${LOG_0}; then
    echo "Can't find 'Warmup size is 0, skip' in ${LOG_0}"
    exit $ret_failed
fi

echo -e "\033[1;32m[2/2]\033[0m Test case - ${CASE_NAME} (--num-warmups 4)"
rm -f ${LOG_4}

ais_bench --models ${CASE_NAME} --datasets ${CASE_NAME} --work-dir ${CASE_OUTPUT_PATH}/warmup_4 \
    --mode perf --debug --num-warmups 4 --num-prompts 4 2>&1 | tee ${LOG_4}
if [ $? -ne 0 ]; then
    echo "Perf run with --num-warmups 4: Failed"
    exit $ret_failed
fi

if ! grep -q "Warmup finished" ${LOG_4}; then
    echo "Can't find 'Warmup finished' in ${LOG_4}"
    exit $ret_failed
fi

# Assert the warmup summary reports the configured count AND that all
# warmup requests actually succeeded. Checking only "Total Count: 4" would
# still pass if a run reported "Success Count: 3, Failed Count: 0".
if ! grep -q "Total Count: 4" ${LOG_4}; then
    echo "Can't find 'Total Count: 4' in ${LOG_4}"
    exit $ret_failed
fi

if ! grep -q "Success Count: 4" ${LOG_4}; then
    echo "Can't find 'Success Count: 4' in ${LOG_4}"
    exit $ret_failed
fi

if ! grep -q "Failed Count: 0" ${LOG_4}; then
    echo "Can't find 'Failed Count: 0' in ${LOG_4}"
    exit $ret_failed
fi

if grep -q "Traceback" ${LOG_0} ${LOG_4}; then
    echo "Traceback found in warmup logs"
    exit $ret_failed
fi

exit $ret_ok

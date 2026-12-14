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

# Multi-value sweep: --batch-size 8 16 --num-prompts 32 64 expands into two
# combinations ({bs8,np32},{bs16,np64}); each combination gets a `-bs{N}` model
# abbr suffix and the run writes combos_manifest.json + batch_perf_summary.csv.
set -o pipefail
ais_bench --models ${CASE_NAME} --datasets ${CASE_NAME} --work-dir ${CASE_OUTPUT_PATH} \
    --mode perf --num-warmups 0 --batch-size 8 16 --num-prompts 32 64 2>&1 | tee ${TMPLOG}
if [ $? -ne 0 ]; then
    echo "Perf run with multi-value --batch-size/--num-prompts: Failed"
    exit $ret_failed
fi

WORK_DIR_INFO=$(grep 'Current exp folder: ' ${TMPLOG})
TIMESTAMP="${WORK_DIR_INFO##*/}"
CURR_OUTPUT_PATH=${CASE_OUTPUT_PATH}/${TIMESTAMP}
MANIFEST_PATH=${CURR_OUTPUT_PATH}/combos_manifest.json
SUMMARY_CSV_PATH=${CURR_OUTPUT_PATH}/batch_perf_summary.csv

if [ ! -f ${MANIFEST_PATH} ]; then
    echo "Can't find ${MANIFEST_PATH}"
    exit $ret_failed
fi
if [ ! -f ${SUMMARY_CSV_PATH} ]; then
    echo "Can't find ${SUMMARY_CSV_PATH}"
    exit $ret_failed
fi

python3 - "${MANIFEST_PATH}" <<'PY'
import json, os, sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    manifest = json.load(f)
combos = manifest.get("combos") or []
assert len(combos) == 2, f"expected 2 combos, got {len(combos)}"
batch_sizes = sorted(c.get("batch_size") for c in combos)
assert batch_sizes == [8, 16], f"unexpected batch sizes: {batch_sizes}"
abbrs = {c.get("model_abbr") for c in combos}
expected = {"vllm-api-stream-chat-bs8", "vllm-api-stream-chat-bs16"}
assert abbrs == expected, f"unexpected model abbrs: {abbrs}"
# Verify the (batch_size, num_prompts) pairing so a swapped or duplicated
# num-prompts value cannot sneak through the batch_size/abbr checks alone.
pairs = sorted((c.get("batch_size"), c.get("num_prompts")) for c in combos)
assert pairs == [(8, 32), (16, 64)], f"unexpected (batch_size, num_prompts) pairs: {pairs}"
# Each combo should have written its own gsm8k result json.
work_dir = os.path.dirname(path)
for suffix in ("bs8", "bs16"):
    result_path = os.path.join(work_dir, "performances", f"vllm-api-stream-chat-{suffix}", "gsm8k.json")
    with open(result_path, encoding="utf-8") as f:
        json.load(f)
print(f"batch sweep manifest verified: {path}")
PY
if [ $? -ne 0 ]; then
    exit $ret_failed
fi

if ! grep -q -- "-bs8" ${SUMMARY_CSV_PATH} || ! grep -q -- "-bs16" ${SUMMARY_CSV_PATH}; then
    echo "Summary CSV missing -bs8/-bs16 combos: ${SUMMARY_CSV_PATH}"
    exit $ret_failed
fi

if grep -q "Traceback" ${TMPLOG}; then
    echo "Traceback found in ${TMPLOG}"
    exit $ret_failed
fi

exit $ret_ok

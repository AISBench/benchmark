#!bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

CUR_DIR=$(dirname $(readlink -f $0))
LAST_3_DIRNAME=$(echo  $CUR_DIR | rev | cut -d'/' -f1-3 | rev)
CASE_OUTPUT_PATH=${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}
GROUP_DIR=$(dirname "$CUR_DIR")
source "${GROUP_DIR}/common_offline.sh"

CASE_OUT="${CASE_OUTPUT_PATH}"
rm -rf "${CASE_OUT}"
mkdir -p "${CASE_OUT}"
SCENARIO="${CASE_OUT}/scenario.runtime.json"

build_scenario_file "${SCENARIO}" "${CASE_OUT}/outputs/run" \
    --set 'requests.input_length={"mode":"fixed","value":16}' \
    --set 'prefix_cache.minimum_non_shared_length=32' || exit $ret_failed
python3 -m ais_bench_prefix_cache.cli prepare --scenario "${SCENARIO}" --mode text \
    >"${CASE_OUT}/stdout.txt" 2>"${CASE_OUT}/stderr.txt"
code=$?
python3 "${GROUP_DIR}/check_offline.py" negative \
    --exit-code "${code}" --expect-exit 2 \
    --stderr "${CASE_OUT}/stderr.txt" \
    --expect-message "must be at least 32 tokens" || exit $ret_failed
exit $ret_ok

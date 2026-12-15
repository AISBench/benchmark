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

build_scenario_file "${SCENARIO}" "${CASE_OUT}/outputs/run" || exit $ret_failed
python3 -m ais_bench_prefix_cache.cli inspect --scenario "${SCENARIO}" >"${CASE_OUT}/inspect.json" || exit $ret_failed
python3 "${GROUP_DIR}/check_offline.py" inspect \
    --json "${CASE_OUT}/inspect.json" \
    --manifest "$(latest_artifact "${CASE_OUT}/outputs" '*.manifest.json')" \
    --dps 1 || exit $ret_failed
exit $ret_ok

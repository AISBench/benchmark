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
    --set 'requests.count=6' \
    --set 'requests.input_length={"mode":"range","ranges":[{"min":64,"max":128,"count":6}]}' \
    --set 'prefix_cache.mode="cold"' \
    --set 'prefix_cache.order.strategy="input_len_asc"' || exit $ret_failed
MANIFEST=$(prepare_offline "${SCENARIO}" "${CASE_OUT}") || exit $ret_failed
python3 "${GROUP_DIR}/check_offline.py" order \
    --full "$(latest_artifact "${CASE_OUT}/outputs" '*.full.jsonl')" || exit $ret_failed
exit $ret_ok

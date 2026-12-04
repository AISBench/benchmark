#!bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

CUR_DIR=$(dirname $(readlink -f $0))
LAST_3_DIRNAME=$(echo  $CUR_DIR | rev | cut -d'/' -f1-3 | rev)
CASE_OUTPUT_PATH=${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}
GROUP_DIR=$(dirname "$CUR_DIR")
source "${GROUP_DIR}/common.sh"
trap stop_prefix_cache_simulator EXIT

run_prefix_cache_case "$CUR_DIR" "$CASE_OUTPUT_PATH" cold \
    --expect-warning ASSUME_EMPTY_CACHE || exit $ret_failed
exit $ret_ok

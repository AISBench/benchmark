#!bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

CUR_DIR=$(dirname $(readlink -f $0))
LAST_3_DIRNAME=$(echo  $CUR_DIR | rev | cut -d'/' -f1-3 | rev)
CASE_OUTPUT_PATH=${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}
GROUP_DIR=$(dirname "$CUR_DIR")
source "${GROUP_DIR}/common.sh"
trap stop_prefix_cache_simulator EXIT

# 双 DP 场景需要模拟器按 engine-0/engine-1 两个标签输出指标。
export AISBENCH_SIM_PREFIX_CACHE_CONFIG='{"enabled":true,"engine_labels":["engine-0","engine-1"]}'
run_prefix_cache_case "$CUR_DIR" "$CASE_OUTPUT_PATH" cold --expect-dps 2 || exit $ret_failed
exit $ret_ok

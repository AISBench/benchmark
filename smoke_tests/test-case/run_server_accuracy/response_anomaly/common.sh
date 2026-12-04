#!/bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

init_anomaly_case() {
    CUR_DIR=$(dirname "$(readlink -f "$1")")
    CASE_NAME=$(basename "${CUR_DIR}")
    GROUP_DIR=$(dirname "${CUR_DIR}")
    LAST_3_DIRNAME=$(echo "${CUR_DIR}" | rev | cut -d'/' -f1-3 | rev)
    CASE_OUTPUT_PATH="${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}"
    TMPLOG_PATH="${CUR_DIR}/tmplog.txt"
    mkdir -p "${CASE_OUTPUT_PATH}"
    rm -rf "${CASE_OUTPUT_PATH:?}"/*
    rm -f "${TMPLOG_PATH}"
}

clean_anomaly_case() {
    local cur_dir last_3
    cur_dir=$(dirname "$(readlink -f "$1")")
    last_3=$(echo "${cur_dir}" | rev | cut -d'/' -f1-3 | rev)
    rm -rf "${PROJECT_OUTPUT_PATH:?}/${last_3:?}"/*
    rm -f "${cur_dir}/tmplog.txt"
}

write_anomaly_model_config() {
    local config_dir="$1" cfg_name="$2" api_kind="$3" model_name="$4" max_out_len="$5" batch_size="${6:-4}"
    local model_dir="${config_dir}/models/vllm_api"
    mkdir -p "${model_dir}"
    local cls="VLLMCustomAPIChat" abbr="vllm-api-general-chat" stream_flag="False" post_import="" post_entry=""
    if [ "${api_kind}" = "general" ]; then
        cls="VLLMCustomAPI"; abbr="vllm-api-general"
    else
        post_import="from ais_bench.benchmark.utils.postprocess.model_postprocessors import extract_non_reasoning_content"
        post_entry="        pred_postprocessor=dict(type=extract_non_reasoning_content),"
        [ "${api_kind}" = "stream_chat" ] && abbr="vllm-api-stream-chat" && stream_flag="True"
    fi
    cat > "${model_dir}/${cfg_name}.py" <<EOF
from ais_bench.benchmark.models import ${cls}
${post_import}

models = [
    dict(
        attr="service", type=${cls}, abbr="${abbr}",
        path="${AISBENCH_SMOKE_MODEL_PATH}", model="${model_name}",
        stream=${stream_flag}, request_rate=50, use_timestamp=False, retry=2, api_key="",
        host_ip="${AISBENCH_SMOKE_SERVICE_IP}", host_port=${AISBENCH_SMOKE_SERVICE_PORT}, url="",
        max_out_len=${max_out_len}, batch_size=${batch_size}, trust_remote_code=False,
        generation_kwargs=dict(ignore_eos=True),
${post_entry}
    )
]
EOF
}

run_anomaly_eval() {
    local cfg_name="$1" corpus="$2" cfg_dir="$3" work_dir="$4"
    shift 4
    ais_bench --models "${cfg_name}" --custom-dataset-path "${corpus}" --custom-dataset-data-type qa \
        --config-dir "${cfg_dir}" --work-dir "${work_dir}" --response-anomaly "$@" 2>&1 | tee -a "${TMPLOG_PATH}"
}

extract_exp_timestamp() {
    local line
    line=$(grep 'Current exp folder: ' "$1" | tail -n 1 || true)
    [ -n "${line}" ] || return 1
    echo "${line##*/}"
}

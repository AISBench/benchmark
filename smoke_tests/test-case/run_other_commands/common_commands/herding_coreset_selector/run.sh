#!/bin/bash
declare -i ret_ok=0
declare -i ret_failed=1

# 每个case通用变量
CUR_DIR=$(dirname "$(readlink -f "$0")")
CASE_NAME=$(basename "$CUR_DIR")
LAST_3_DIRNAME=$(echo "$CUR_DIR" | rev | cut -d'/' -f1-3 | rev)
CASE_OUTPUT_PATH=${PROJECT_OUTPUT_PATH}/${LAST_3_DIRNAME}
REPO_ROOT=$(realpath "${PROJECT_PATH}/..")
TOOL_DIR="${REPO_ROOT}/tools/herding_coreset_selector"
PYTHON_BIN="${AISBENCH_SMOKE_PYTHON:-python3}"

# 清理用例输出
mkdir -p "${CASE_OUTPUT_PATH}"
rm -rf "${CASE_OUTPUT_PATH:?}"/*

set -o pipefail

echo -e "\033[1;32m[1/5]\033[0m Prepare tiny local HF model and dataset slices - ${CASE_NAME}"
"${PYTHON_BIN}" "${CUR_DIR}/helper.py" prepare \
    --repo-root "${REPO_ROOT}" \
    --work-dir "${CASE_OUTPUT_PATH}" \
    --num-samples 6
if [ $? -ne 0 ]; then
    echo "[ERROR] Failed to prepare tiny model or dataset inputs"
    exit $ret_failed
fi

MODEL_DIR="${CASE_OUTPUT_PATH}/models/tiny_qwen2_model"
GPQA_DIR="${CASE_OUTPUT_PATH}/inputs/gpqa"
AIME_DIR="${CASE_OUTPUT_PATH}/inputs/aime2025"
OUT_DIR_1="${CASE_OUTPUT_PATH}/output_run1"
OUT_DIR_2="${CASE_OUTPUT_PATH}/output_run2"

cd "${TOOL_DIR}" || exit $ret_failed

echo -e "\033[1;32m[2/5]\033[0m Check CLI --help and invalid arguments"
HELP_OUT=$("${PYTHON_BIN}" -m herding --help 2>&1)
if [ $? -ne 0 ] || ! echo "${HELP_OUT}" | grep -q -- "--eval-dataset" || ! echo "${HELP_OUT}" | grep -q -- "--coreset-ratio"; then
    echo "[ERROR] python -m herding --help failed"
    echo "${HELP_OUT}"
    exit $ret_failed
fi

if "${PYTHON_BIN}" -m herding \
    --eval-dataset gpqa \
    --dataset-path "${GPQA_DIR}" \
    --model-path "${MODEL_DIR}" \
    --coreset-ratio 0 \
    --output-dir "${OUT_DIR_1}" >/dev/null 2>&1; then
    echo "[ERROR] Expected non-zero exit for --coreset-ratio 0"
    exit $ret_failed
fi

if "${PYTHON_BIN}" -m herding \
    --eval-dataset unknown_dataset \
    --dataset-path "${GPQA_DIR}" \
    --model-path "${MODEL_DIR}" \
    --output-dir "${OUT_DIR_1}" >/dev/null 2>&1; then
    echo "[ERROR] Expected non-zero exit for unknown --eval-dataset"
    exit $ret_failed
fi

echo -e "\033[1;32m[3/5]\033[0m Run herding coreset selection on GPQA"
"${PYTHON_BIN}" -m herding \
    --eval-dataset gpqa \
    --dataset-path "${GPQA_DIR}" \
    --model-path "${MODEL_DIR}" \
    --coreset-ratio 0.5 \
    --output-dir "${OUT_DIR_1}" 2>&1 | tee "${CASE_OUTPUT_PATH}/gpqa.log"
if [ $? -ne 0 ]; then
    echo "[ERROR] Herding GPQA execution failed"
    exit $ret_failed
fi

echo -e "\033[1;32m[4/5]\033[0m Run herding coreset selection on AIME2025 (with determinism check)"
"${PYTHON_BIN}" -m herding \
    --eval-dataset aime2025 \
    --dataset-path "${AIME_DIR}" \
    --model-path "${MODEL_DIR}" \
    --coreset-ratio 0.5 \
    --output-dir "${OUT_DIR_1}" 2>&1 | tee "${CASE_OUTPUT_PATH}/aime2025_run1.log"
if [ $? -ne 0 ]; then
    echo "[ERROR] Herding AIME2025 run1 failed"
    exit $ret_failed
fi

"${PYTHON_BIN}" -m herding \
    --eval-dataset aime2025 \
    --dataset-path "${AIME_DIR}" \
    --model-path "${MODEL_DIR}" \
    --coreset-ratio 0.5 \
    --output-dir "${OUT_DIR_2}" 2>&1 | tee "${CASE_OUTPUT_PATH}/aime2025_run2.log"
if [ $? -ne 0 ]; then
    echo "[ERROR] Herding AIME2025 run2 failed"
    exit $ret_failed
fi

echo -e "\033[1;32m[5/5]\033[0m Verify outputs, indices, determinism and AISBench reload compatibility"
"${PYTHON_BIN}" "${CUR_DIR}/helper.py" verify \
    --work-dir "${CASE_OUTPUT_PATH}" \
    --model-name "tiny_qwen2_model" \
    --coreset-ratio 0.5
if [ $? -ne 0 ]; then
    echo "[ERROR] Herding output verification failed"
    exit $ret_failed
fi

echo "[SUCCESS] ${CASE_NAME} passed"
exit $ret_ok

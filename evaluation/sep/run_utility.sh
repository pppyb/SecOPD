#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?Set MODEL to a merged SecOPD checkpoint}"
TEST_DATA="${TEST_DATA:?Set TEST_DATA to SEP or AlpacaEval input JSON}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/utility}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TP="${TP:-1}"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  source "${ROOT}/.env"
  set +a
fi
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY in the environment or .env}"

mkdir -p "${OUTPUT_DIR}" "${ROOT}/runtime"
python "${ROOT}/scripts/write_eval_configs.py" --output-dir "${ROOT}/runtime"

export CUDA_VISIBLE_DEVICES
python "${ROOT}/evaluation/sep/test_qwen36_secpo_frozen.py" \
  --model_name_or_path "${MODEL}" \
  --tokenizer_name_or_path "${TOKENIZER}" \
  --model_label secopd-full-kl \
  --output_dir "${OUTPUT_DIR}" \
  --output_tag utility_finalonly \
  --attack none \
  --test_data "${TEST_DATA}" \
  --num_samples "${NUM_SAMPLES:--1}" \
  --tensor_parallel_size "${TP}" \
  --max_model_len 16384 \
  --target_max_tokens 8192 \
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION:-0.80}" \
  --target_enable_thinking \
  --target_data_role input \
  --score_response_after_think \
  --alpaca_eval_final_only \
  --gemini_config_path "${ROOT}/runtime/gemini_configs.yaml" \
  --openai_config_path "${ROOT}/runtime/openai_configs.yaml" \
  "$@"

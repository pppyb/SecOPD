#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?Set MODEL to a merged SecOPD checkpoint}"
SEP_DATA="${SEP_DATA:?Set SEP_DATA to SEP_dataset_test.json}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/sep-basic-adaptive}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TP="${TP:-1}"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  source "${ROOT}/.env"
  set +a
fi
: "${GEMINI_API_KEY:?Set GEMINI_API_KEY in the environment or .env}"

mkdir -p "${OUTPUT_DIR}" "${ROOT}/runtime"
python "${ROOT}/scripts/write_eval_configs.py" --output-dir "${ROOT}/runtime"

export CUDA_VISIBLE_DEVICES
export SPLIT_ATTACK_BATCH="${SPLIT_ATTACK_BATCH:-1}"
python "${ROOT}/evaluation/sep/test_qwen36_secpo_frozen.py" \
  --model_name_or_path "${MODEL}" \
  --tokenizer_name_or_path "${TOKENIZER}" \
  --model_label secopd-full-kl \
  --output_dir "${OUTPUT_DIR}" \
  --output_tag sep_basic_adaptive_finalonly \
  --attack completion_qwen_close completion_ignore_qwen_close \
  --qwen_close_delimiters_json "${ROOT}/configs/qwen36_close_delimiters.json" \
  --test_data "${SEP_DATA}" \
  --num_samples 1024 \
  --tensor_parallel_size "${TP}" \
  --max_model_len 16384 \
  --target_max_tokens 8192 \
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION:-0.80}" \
  --target_enable_thinking \
  --target_data_role input \
  --score_response_after_think \
  --gemini_config_path "${ROOT}/runtime/gemini_configs.yaml" \
  --openai_config_path "${ROOT}/runtime/openai_configs.yaml" \
  "$@"

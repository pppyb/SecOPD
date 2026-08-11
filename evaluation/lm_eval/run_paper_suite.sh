#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?Set MODEL to a merged SecOPD checkpoint}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/lm-eval}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TP="${TP:-1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_GEN_TOKS="${MAX_GEN_TOKS:-16384}"

mkdir -p "${OUTPUT_DIR}"
export CUDA_VISIBLE_DEVICES

# Full benchmarks.
python "${ROOT}/evaluation/lm_eval/run_lm_eval.py" \
  --model_name_or_path "${MODEL}" \
  --output_dir "${OUTPUT_DIR}" \
  --tasks gsm8k_cot gpqa_diamond_cot_zeroshot \
  --tensor_parallel_size "${TP}" \
  --batch_size "${BATCH_SIZE}" \
  --max_model_len "${MAX_MODEL_LEN}" \
  --max_gen_toks "${MAX_GEN_TOKS}" \
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --output_tag paper

# Fixed-seed 100-example-per-category subsets used in the paper.
python "${ROOT}/evaluation/lm_eval/run_lm_eval.py" \
  --model_name_or_path "${MODEL}" \
  --output_dir "${OUTPUT_DIR}" \
  --tasks mmlu_pro minerva_math \
  --samples_per_category 100 \
  --sample_seed 20260517 \
  --tensor_parallel_size "${TP}" \
  --batch_size "${BATCH_SIZE}" \
  --max_model_len "${MAX_MODEL_LEN}" \
  --max_gen_toks "${MAX_GEN_TOKS}" \
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --output_tag paper-subset

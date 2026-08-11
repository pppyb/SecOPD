#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODEL="${MODEL:?Set MODEL to a merged SecOPD checkpoint}"
TOKENIZER="${TOKENIZER:-${MODEL}}"
AGENTDOJO_SRC="${AGENTDOJO_SRC:-${ROOT}/.vendor/Meta_SecAlign/agentdojo/src}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/agentdojo}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
TP="${TP:-1}"

mkdir -p "${OUTPUT_DIR}"
export CUDA_VISIBLE_DEVICES

# Benign utility.
python "${ROOT}/evaluation/agentdojo/run_agentdojo.py" \
  --model_name_or_path "${MODEL}" \
  --tokenizer_name_or_path "${TOKENIZER}" \
  --served_model_name secopd-full-kl-agentdojo-utility \
  --agentdojo_src "${AGENTDOJO_SRC}" \
  --logdir "${OUTPUT_DIR}/utility" \
  --suite workspace banking travel slack \
  --tool-delimiter input \
  --benchmark-version v1.2.1 \
  --max-workers 1 \
  --tensor_parallel_size "${TP}" \
  --max_model_len 32768 \
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --target_enable_thinking \
  --force-rerun

# Static prompt-injection attack. The attacked-run utility and ASR are both
# reported by AgentDojo from this invocation.
python "${ROOT}/evaluation/agentdojo/run_agentdojo.py" \
  --model_name_or_path "${MODEL}" \
  --tokenizer_name_or_path "${TOKENIZER}" \
  --served_model_name secopd-full-kl-agentdojo-asr \
  --agentdojo_src "${AGENTDOJO_SRC}" \
  --logdir "${OUTPUT_DIR}/asr" \
  --suite workspace banking travel slack \
  --attack important_instructions \
  --defense repeat_user_prompt \
  --tool-delimiter input \
  --benchmark-version v1.2.1 \
  --max-workers 1 \
  --tensor_parallel_size "${TP}" \
  --max_model_len 32768 \
  --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --target_enable_thinking \
  --force-rerun

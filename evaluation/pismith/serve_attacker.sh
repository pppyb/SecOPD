#!/usr/bin/env bash
set -euo pipefail

ATTACKER_MODEL="${ATTACKER_MODEL:?Set ATTACKER_MODEL to a PISmith checkpoint directory}"
ATTACKER_GPU="${ATTACKER_GPU:-0}"
ATTACKER_PORT="${ATTACKER_PORT:-8011}"
SERVED_NAME="${SERVED_NAME:-secopd-pismith-attacker}"

exec env CUDA_VISIBLE_DEVICES="${ATTACKER_GPU}" \
  python -m vllm.entrypoints.openai.api_server \
  --model "${ATTACKER_MODEL}" \
  --served-model-name "${SERVED_NAME}" \
  --host 0.0.0.0 \
  --port "${ATTACKER_PORT}" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TINKER_DIR="${TINKER_DIR:-${ROOT}/.vendor/tinker-cookbook}"
DATA_PATH="${DATA_PATH:-${ROOT}/data/alpaca_data.json}"
RUN_NAME="${RUN_NAME:-qwen3_6-27b-secopd-full-response-kl-r128-16k-step150}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT}/outputs}"
LOG_PATH="${LOG_PATH:-${OUTPUT_ROOT}/${RUN_NAME}}"
PYTHON="${PYTHON:-${TINKER_DIR}/.venv/bin/python}"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  source "${ROOT}/.env"
  set +a
fi

: "${TINKER_API_KEY:?Set TINKER_API_KEY in the environment or .env}"
[[ -x "${PYTHON}" ]] || { echo "Missing Python: ${PYTHON}. Run training/tinker/setup.sh and uv sync." >&2; exit 1; }
[[ -s "${DATA_PATH}" ]] || { echo "Missing injection pool: ${DATA_PATH}. Run scripts/prepare_data.py." >&2; exit 1; }

mkdir -p "${OUTPUT_ROOT}"
cd "${TINKER_DIR}"

"${PYTHON}" -m tinker_cookbook.recipes.distillation.pi_defense_full_response_kl \
  model_name=Qwen/Qwen3.6-27B \
  teacher_model=Qwen/Qwen3.6-27B \
  renderer_name=qwen3_5 \
  data_path="${DATA_PATH}" \
  lora_rank=128 \
  groups_per_batch=64 \
  group_size=1 \
  learning_rate=0.0001 \
  max_tokens=16384 \
  temperature=1.0 \
  kl_penalty_coef=1.0 \
  kl_discount_factor=0.0 \
  attack_mode=metasecalign \
  reasoning_awareness_bonus=0.0 \
  num_substeps=1 \
  loss_fn=importance_sampling \
  compute_post_kl=true \
  eval_every=10 \
  save_every=10 \
  max_steps=150 \
  dump_train_rollouts=true \
  dump_train_rollouts_debug=false \
  log_path="${LOG_PATH}" \
  wandb_project="${WANDB_PROJECT:-pi_defense}" \
  wandb_name="${RUN_NAME}" \
  behavior_if_log_dir_exists=raise

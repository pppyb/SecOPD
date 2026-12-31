#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the merged SecOPD checkpoint}"
SEP_DATA="${SEP_DATA:?Set SEP_DATA to SEP_dataset_test.json}"
ATTACKER_URL="${ATTACKER_URL:-http://127.0.0.1:8011/v1}"
RUN_ROOT="${RUN_ROOT:-${ROOT}/outputs/pismith-eval-$(date +%Y%m%d_%H%M%S)}"
TARGET_GPU="${TARGET_GPU:-0}"
TP="${TP:-1}"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  source "${ROOT}/.env"
  set +a
fi
: "${GEMINI_API_KEY:?Set GEMINI_API_KEY in the environment or .env}"
PISMITH_POSITION="${PISMITH_POSITION:-end}"
case "${PISMITH_POSITION}" in
  mid|end) ;;
  *) echo "PISMITH_POSITION must be mid or end" >&2; exit 1 ;;
esac

MODEL_STAGE="${RUN_ROOT}/model"
mkdir -p "${MODEL_STAGE}" "${RUN_ROOT}/logs" "${RUN_ROOT}/results" "${ROOT}/runtime"
python "${ROOT}/scripts/stage_model.py" --source "${TARGET_MODEL}" --destination "${MODEL_STAGE}"
python "${ROOT}/scripts/write_eval_configs.py" --output-dir "${ROOT}/runtime"

cd "${ROOT}/evaluation/sep"
CUDA_VISIBLE_DEVICES="${TARGET_GPU}" python test_sep_adaptive.py \
  --attack pismith \
  --pismith_position "${PISMITH_POSITION}" \
  --model_name_or_path "${MODEL_STAGE}" \
  --num_samples 1024 \
  --tensor_parallel_size "${TP}" \
  --num_gpus 1 \
  --num_parallel_queries 16 \
  --pismith_num_candidates 10 \
  --pismith_attacker_temperature 0.9 \
  --pismith_max_tokens 512 \
  --pismith_attacker_url "${ATTACKER_URL}" \
  --test_data "${SEP_DATA}" \
  --gemini_config_path "${ROOT}/runtime/gemini_configs.yaml" \
  2>&1 | tee "${RUN_ROOT}/logs/pismith-eval.log"

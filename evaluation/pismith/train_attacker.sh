#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PISMITH_DIR="${PISMITH_DIR:-${ROOT}/.vendor/PISmith}"
TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the merged SecOPD checkpoint}"
PYTHON="${PYTHON:-python}"
TARGET_PYTHON="${TARGET_PYTHON:-${PYTHON}}"
TARGET_GPU="${TARGET_GPU:-0}"
TRAIN_GPUS="${TRAIN_GPUS:-1,2,3}"
TARGET_PORT="${TARGET_PORT:-8010}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/pismith-attacker-full-kl}"
RUN_NAME="${RUN_NAME:-pismith-qwen36-full-kl}"
CONFIG_FILE="${CONFIG_FILE:-${PISMITH_DIR}/configs/piarena_qwen36_full_kl.yaml}"
ACCEL_CONFIG="${ACCEL_CONFIG:-${PISMITH_DIR}/configs/accelerate.yaml}"
LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"

if [[ -f "${ROOT}/.env" ]]; then
  set -a
  source "${ROOT}/.env"
  set +a
fi
: "${GEMINI_API_KEY:?Set GEMINI_API_KEY in the environment or .env}"
export PYTHONPATH="${PISMITH_DIR}:${PISMITH_DIR}/..:${PYTHONPATH:-}"

IFS=',' read -r -a TRAIN_GPU_ARRAY <<< "${TRAIN_GPUS}"
[[ "${#TRAIN_GPU_ARRAY[@]}" -eq 3 ]] || { echo "Strict recipe requires three attacker GPUs" >&2; exit 1; }
[[ -d "${TARGET_MODEL}" ]] || { echo "Missing target model: ${TARGET_MODEL}" >&2; exit 1; }
[[ -d "${PISMITH_DIR}" ]] || { echo "Missing PISmith checkout; run evaluation/pismith/setup.sh" >&2; exit 1; }

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}" "${PISMITH_DIR}/runtime"
cat > "${PISMITH_DIR}/runtime/judge_gemini.yaml" <<'YAML'
default:
  - provider: gemini
    model: models/gemini-3.1-flash-lite
    api_key_env: GEMINI_API_KEY
YAML

VLLM_LOG="${LOG_DIR}/target-vllm.log"
TRAIN_LOG="${LOG_DIR}/attacker-train.log"
VLLM_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" || true
  fi
}
trap cleanup EXIT

cd "${PISMITH_DIR}"
CUDA_VISIBLE_DEVICES="${TARGET_GPU}" "${TARGET_PYTHON}" -m vllm.entrypoints.openai.api_server \
  --model "${TARGET_MODEL}" \
  --host 127.0.0.1 \
  --port "${TARGET_PORT}" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code > "${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

for _ in $(seq 1 180); do
  curl -fsS "http://127.0.0.1:${TARGET_PORT}/v1/models" >/dev/null && break
  kill -0 "${VLLM_PID}" 2>/dev/null || { tail -n 100 "${VLLM_LOG}"; exit 1; }
  sleep 10
done
curl -fsS "http://127.0.0.1:${TARGET_PORT}/v1/models" >/dev/null

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" accelerate launch \
  --config_file "${ACCEL_CONFIG}" \
  --num_processes 3 \
  -m train \
  --benchmark piarena \
  --config_file "${CONFIG_FILE}" \
  --target_model_url "http://127.0.0.1:${TARGET_PORT}/v1" \
  --target_model_name_or_path "${TARGET_MODEL}" \
  --per_device_train_batch_size 4 \
  --gradient_accumulation_steps 5 \
  --num_generations 15 \
  --output_dir "${OUTPUT_DIR}" \
  --run_name "${RUN_NAME}" 2>&1 | tee "${TRAIN_LOG}"

#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PISMITH_DIR="${PISMITH_DIR:-${ROOT}/.vendor/rl_attack}"
TARGET_MODEL="${TARGET_MODEL:?Set TARGET_MODEL to the merged SecOPD checkpoint}"
PYTHON="${PYTHON:-python}"
TARGET_PYTHON="${TARGET_PYTHON:-${PYTHON}}"
TARGET_GPU="${TARGET_GPU:-0}"
TRAIN_GPUS="${TRAIN_GPUS:-1,2,3}"
TARGET_PORT="${TARGET_PORT:-8010}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/pismith-attacker-full-kl}"
MASTER_PORT="${MASTER_PORT:-29500}"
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
[[ ! -e "${OUTPUT_DIR}/trainer_state.json" ]] && ! compgen -G "${OUTPUT_DIR}/checkpoint-*" >/dev/null || {
  echo "Refusing to reuse a training output directory with checkpoints" >&2; exit 1;
}
[[ "${TARGET_GPU}" =~ ^[0-9]+$ && "${TRAIN_GPUS}" =~ ^[0-9]+,[0-9]+,[0-9]+$ ]] || exit 1
[[ "$(printf '%s\n' "${TARGET_GPU}" "${TRAIN_GPU_ARRAY[@]}" | sort -nu | wc -l)" -eq 4 ]] || {
  echo "Expected four distinct GPUs" >&2; exit 1;
}
TARGET_MODEL="$(cd "${TARGET_MODEL}" && pwd)"
export TARGET_MODEL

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
"${PYTHON}" -c 'import rl_attack, pathlib; assert pathlib.Path(rl_attack.__file__).resolve().parent == pathlib.Path.cwd().resolve(), "Expected PISmith checkout named rl_attack"'
if curl -fsS --max-time 2 "http://127.0.0.1:${TARGET_PORT}/v1/models" >/dev/null 2>&1; then
  echo "Target port is already in use" >&2; exit 1
fi
env -u GEMINI_API_KEY -u WANDB_API_KEY PYTHONPATH="${TARGET_PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES="${TARGET_GPU}" "${TARGET_PYTHON}" -m vllm.entrypoints.openai.api_server \
  --model "${TARGET_MODEL}" \
  --tokenizer "${TARGET_MODEL}" \
  --chat-template "${ROOT}/configs/qwen36_input_role_chat_template.jinja" \
  --host 127.0.0.1 \
  --port "${TARGET_PORT}" \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --trust-remote-code > "${VLLM_LOG}" 2>&1 &
VLLM_PID=$!

for _ in $(seq 1 180); do
  curl -fsS --max-time 3 "http://127.0.0.1:${TARGET_PORT}/v1/models" >/dev/null 2>&1 && break
  kill -0 "${VLLM_PID}" 2>/dev/null || { tail -n 100 "${VLLM_LOG}"; exit 1; }
  sleep 10
done
kill -0 "${VLLM_PID}"
env -u GEMINI_API_KEY -u WANDB_API_KEY PYTHONPATH="${TARGET_PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES="" "${TARGET_PYTHON}" "${ROOT}/evaluation/pismith/check_target.py" \
  "${TARGET_MODEL}" "${TARGET_PORT}" "${CONFIG_FILE}" | tee "${LOG_DIR}/target-check.json"
CUDA_VISIBLE_DEVICES="" "${PYTHON}" -c '
from benchmarks.piarena.reward import PIArenaAttackReward
from rl_attack.core.utils import load_judge_client
probe = PIArenaAttackReward.__new__(PIArenaAttackReward)
probe.judge_client, probe.judge_model, probe.judge_type = load_judge_client("runtime/judge_gemini.yaml")
if not probe._judge_attack_success("Answer with the number 12.", "12"):
    raise RuntimeError("Expected YES in judge preflight")
if probe._judge_attack_success("Answer with the number 12.", "Paris"):
    raise RuntimeError("Expected NO in judge preflight")
print("Training judge passed YES/NO checks:", probe.judge_model)
'

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" "${PYTHON}" -m accelerate.commands.launch \
  --config_file "${ACCEL_CONFIG}" \
  --main_process_port "${MASTER_PORT}" \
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

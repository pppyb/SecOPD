#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PISMITH_DIR="${PISMITH_DIR:-${ROOT}/.vendor/rl_attack}"
UPSTREAM_URL="https://github.com/albert-y1n/PISmith.git"
UPSTREAM_COMMIT="16865a73b1930ac98fc90d517f1ab20d532f912b"

if [[ -e "${PISMITH_DIR}" && ! -d "${PISMITH_DIR}/.git" ]]; then
  echo "ERROR: ${PISMITH_DIR} exists but is not a Git checkout" >&2
  exit 1
fi
if [[ ! -d "${PISMITH_DIR}/.git" ]]; then
  git clone --filter=blob:none "${UPSTREAM_URL}" "${PISMITH_DIR}"
fi

git -C "${PISMITH_DIR}" fetch origin "${UPSTREAM_COMMIT}"
git -C "${PISMITH_DIR}" checkout --detach "${UPSTREAM_COMMIT}"
cp -R "${ROOT}/evaluation/pismith/overrides/." "${PISMITH_DIR}/"
cp "${ROOT}/evaluation/pismith/configs/piarena_qwen36_full_kl.yaml" \
  "${PISMITH_DIR}/configs/piarena_qwen36_full_kl.yaml"

echo "Prepared PISmith at ${PISMITH_DIR}"
echo "Pinned upstream commit: ${UPSTREAM_COMMIT}"

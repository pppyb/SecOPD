#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
META_DIR="${META_SECALIGN_DIR:-${ROOT}/.vendor/Meta_SecAlign}"
UPSTREAM_URL="https://github.com/facebookresearch/Meta_SecAlign.git"
UPSTREAM_COMMIT="2031502bdf5a046b437ec835c6b05ff468aa0699"

if [[ -e "${META_DIR}" && ! -d "${META_DIR}/.git" ]]; then
  echo "ERROR: ${META_DIR} exists but is not a Git checkout" >&2
  exit 1
fi
if [[ ! -d "${META_DIR}/.git" ]]; then
  git clone --filter=blob:none "${UPSTREAM_URL}" "${META_DIR}"
fi

git -C "${META_DIR}" fetch origin "${UPSTREAM_COMMIT}"
git -C "${META_DIR}" checkout --detach "${UPSTREAM_COMMIT}"
git -C "${META_DIR}" submodule update --init --force agentdojo

cp -R "${ROOT}/evaluation/agentdojo/overrides/." "${META_DIR}/agentdojo/src/"

echo "Prepared Meta-SecAlign/AgentDojo at ${META_DIR}"
echo "Pinned Meta-SecAlign commit: ${UPSTREAM_COMMIT}"

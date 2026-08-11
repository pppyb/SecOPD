#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TINKER_DIR="${TINKER_DIR:-${ROOT}/.vendor/tinker-cookbook}"
UPSTREAM_URL="https://github.com/thinking-machines-lab/tinker-cookbook.git"
UPSTREAM_COMMIT="e5e78d99598c316c77bbbf1f6d71079755e0a1c4"

if [[ -e "${TINKER_DIR}" && ! -d "${TINKER_DIR}/.git" ]]; then
  echo "ERROR: ${TINKER_DIR} exists but is not a Git checkout" >&2
  exit 1
fi

if [[ ! -d "${TINKER_DIR}/.git" ]]; then
  git clone --filter=blob:none "${UPSTREAM_URL}" "${TINKER_DIR}"
fi

git -C "${TINKER_DIR}" fetch origin "${UPSTREAM_COMMIT}"
git -C "${TINKER_DIR}" checkout --detach "${UPSTREAM_COMMIT}"

cp -R "${ROOT}/training/tinker/overrides/." "${TINKER_DIR}/"

echo "Prepared Tinker Cookbook at ${TINKER_DIR}"
echo "Pinned upstream commit: ${UPSTREAM_COMMIT}"
echo "Install with: cd ${TINKER_DIR} && uv sync"

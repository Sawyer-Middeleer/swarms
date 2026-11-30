#!/usr/bin/env bash
set -euo pipefail

# Bootstrap upstream Hugging Face `legion` (with our Modal backend + HTTP 303 patch)
# and `msgboard` checkouts at pinned commits for local dev or issue-dispatch sandboxes.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEGION_BASE_SHA="6c11b4c"
MSGBOARD_SHA="f4a33aeae6965e7826d6c4b1410d05f312dfb5b2"

LEGION_TMP="${ROOT}/.legion.bootstrap.$$"
MSGBOARD_TMP="${ROOT}/.msgboard.bootstrap.$$"
cleanup() {
  rm -rf "${LEGION_TMP}" "${MSGBOARD_TMP}"
}
trap cleanup EXIT

if [[ -d "${ROOT}/legion/.git/rebase-apply" ]]; then
  echo "Detected incomplete git am in legion/; removing partial checkout before retry..."
  rm -rf "${ROOT}/legion"
fi

if [[ ! -d "${ROOT}/legion/.git" ]]; then
  echo "Cloning huggingface/legion @ ${LEGION_BASE_SHA}..."
  git clone https://github.com/huggingface/legion.git "${LEGION_TMP}"
  git -C "${LEGION_TMP}" checkout -b feat/modal-backend "${LEGION_BASE_SHA}"
  git -C "${LEGION_TMP}" -c user.name="swarms-bootstrap" -c user.email="bootstrap@swarms.local" am "${ROOT}/patches/legion-modal-backend.patch"
  if [[ -e "${ROOT}/legion" || -L "${ROOT}/legion" ]]; then
    echo "Removing incomplete non-git legion/ directory before moving bootstrap checkout..."
    rm -rf "${ROOT}/legion"
  fi
  mv "${LEGION_TMP}" "${ROOT}/legion"
else
  echo "legion/ already present; skipping clone."
fi

if [[ ! -d "${ROOT}/msgboard/.git" ]]; then
  echo "Cloning huggingface/msgboard @ ${MSGBOARD_SHA}..."
  git clone https://github.com/huggingface/msgboard.git "${MSGBOARD_TMP}"
  git -C "${MSGBOARD_TMP}" checkout "${MSGBOARD_SHA}"
  if [[ -e "${ROOT}/msgboard" || -L "${ROOT}/msgboard" ]]; then
    echo "Removing incomplete non-git msgboard/ directory before moving bootstrap checkout..."
    rm -rf "${ROOT}/msgboard"
  fi
  mv "${MSGBOARD_TMP}" "${ROOT}/msgboard"
else
  echo "msgboard/ already present; skipping clone."
fi

echo "Bootstrap complete."

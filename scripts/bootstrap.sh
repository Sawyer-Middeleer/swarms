#!/usr/bin/env bash
set -euo pipefail

# Bootstrap upstream Hugging Face `legion` (with our Modal backend + HTTP 303 patch)
# and `msgboard` checkouts at pinned commits for local dev or issue-dispatch sandboxes.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LEGION_BASE_SHA="6c11b4c"
MSGBOARD_SHA="f4a33aeae6965e7826d6c4b1410d05f312dfb5b2"

if [[ ! -d "${ROOT}/legion/.git" ]]; then
  echo "Cloning huggingface/legion @ ${LEGION_BASE_SHA}..."
  git clone https://github.com/huggingface/legion.git "${ROOT}/legion"
  git -C "${ROOT}/legion" checkout -b feat/modal-backend "${LEGION_BASE_SHA}"
  git -C "${ROOT}/legion" am "${ROOT}/patches/legion-modal-backend.patch"
else
  echo "legion/ already present; skipping clone."
fi

if [[ ! -d "${ROOT}/msgboard/.git" ]]; then
  echo "Cloning huggingface/msgboard @ ${MSGBOARD_SHA}..."
  git clone https://github.com/huggingface/msgboard.git "${ROOT}/msgboard"
  git -C "${ROOT}/msgboard" checkout "${MSGBOARD_SHA}"
else
  echo "msgboard/ already present; skipping clone."
fi

echo "Bootstrap complete."

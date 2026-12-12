#!/usr/bin/env bash
# Phase 0: build the training env inside WSL2 (Ubuntu). Run from Windows:
#   wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/setup_env.sh [cuda_tag]
# The venv and HF cache live on WSL's native ext4 (fast model loads), not on /mnt/c.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"   # uv; wsl.exe runs a non-login shell
CUDA_TAG="${1:-cu130}"
VENV="${FITDISTILL_VENV:-$HOME/.venvs/fitdistill}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"

[ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"

uv pip install torch --index-url "https://download.pytorch.org/whl/${CUDA_TAG}"
uv pip install -r "$REPO/phase0/requirements-train.txt"
python "$REPO/phase0/check_env.py"

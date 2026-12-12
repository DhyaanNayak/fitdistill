#!/usr/bin/env bash
# Run a Phase 0 script in the WSL venv. From Windows:
#   wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/run.sh phase0/smoke_lora.py --steps 50
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck disable=SC1091
source "${FITDISTILL_VENV:-$HOME/.venvs/fitdistill}/bin/activate"
cd "$REPO"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
exec python "$@"

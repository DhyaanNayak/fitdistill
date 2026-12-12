#!/usr/bin/env bash
# Like run.sh, but exports ANTHROPIC_API_KEY from the repo's git-ignored .env for this process only.
# The key is never copied into WSL dotfiles or printed. From Windows:
#   wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/run_api.sh baselines/claude_api.py --model claude-haiku-5-5
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
line="$(grep -E '^[[:space:]]*ANTHROPIC_API_KEY[[:space:]]*=' "$REPO/.env" | tail -n 1 | tr -d '\r')" || {
  echo "ANTHROPIC_API_KEY not found in $REPO/.env" >&2; exit 2; }
val="${line#*=}"; val="${val#"${val%%[![:space:]]*}"}"; val="${val%"${val##*[![:space:]]}"}"
val="${val%\"}"; val="${val#\"}"; val="${val%\'}"; val="${val#\'}"
[ -n "$val" ] || { echo "ANTHROPIC_API_KEY in .env is empty" >&2; exit 2; }
export ANTHROPIC_API_KEY="$val"
exec bash "$REPO/phase0/run.sh" "$@"

#!/usr/bin/env bash
# Queue 1 of 2: prediction files for ModernBERT, the seed-0 rank-32 LoRA model and the untrained Qwen systems
# (strict and lenient parsing). Run gpu_queue_extras.sh afterwards: one GPU job at a time.
# Strictly sequential and resumable: a step is skipped when its prediction file exists; a killed lenient system resumes
# from its .raw.jsonl. Does not run eval/run.py (use `make eval`). Needs the trained adapter for run
# final-r32-lr0.0002 (see train/train_lora.py).
# Generation uses expandable_segments:False and batch 4: with expandable segments on, WSL failed with
# "CUDA driver error: device not ready / Failed to create GPU mapping".
#   wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/eval/gpu_queue.sh [batch]
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$HOME/fitdistill-outputs/logs"; mkdir -p "$LOGS"
RUN="$REPO/phase0/run.sh"
FINAL="final-r32-lr0.0002"
B="${1:-4}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"

step() {  # step <system> <script> [args...]
  local sys="$1"; shift
  if [ -f "$REPO/results/preds/$sys.jsonl" ]; then echo "$(date +%H:%M) skip $sys (done)"; return 0; fi
  echo "$(date +%H:%M) start $sys (batch $B)"
  if bash "$RUN" "$@" --batch "$B" >> "$LOGS/q_$sys.log" 2>&1; then echo "$(date +%H:%M) done $sys"; else echo "$(date +%H:%M) FAILED $sys (see $LOGS/q_$sys.log; rerun to resume)"; fi
}

# modernbert.py takes no --batch, so it runs outside step()
if [ -f "$REPO/results/preds/modernbert.jsonl" ]; then echo "$(date +%H:%M) skip modernbert (done)"; else
  echo "$(date +%H:%M) start modernbert"
  if bash "$RUN" baselines/modernbert.py >> "$LOGS/q_modernbert.log" 2>&1; then echo "$(date +%H:%M) done modernbert"; else echo "$(date +%H:%M) FAILED modernbert (see $LOGS/q_modernbert.log)"; fi
fi

step "qwen3-1.7b-lora-$FINAL" eval/gen_preds.py --run-name "$FINAL" --system "qwen3-1.7b-lora-$FINAL"

# untrained systems, strict parser
step qwen3-1.7b-zeroshot eval/gen_preds.py --model Qwen/Qwen3-1.7B --system qwen3-1.7b-zeroshot
step qwen3-1.7b-5shot    eval/gen_preds.py --model Qwen/Qwen3-1.7B --shots 5 --system qwen3-1.7b-5shot
step qwen3-0.6b-zeroshot eval/gen_preds.py --model Qwen/Qwen3-0.6B --system qwen3-0.6b-zeroshot
step qwen3-0.6b-5shot    eval/gen_preds.py --model Qwen/Qwen3-0.6B --shots 5 --system qwen3-0.6b-5shot

# untrained systems again, raw text stored and parsed leniently (new system names; strict files untouched)
step qwen3-1.7b-5shot-lenient    eval/gen_preds.py --model Qwen/Qwen3-1.7B --shots 5 --lenient --system qwen3-1.7b-5shot-lenient
step qwen3-0.6b-5shot-lenient    eval/gen_preds.py --model Qwen/Qwen3-0.6B --shots 5 --lenient --system qwen3-0.6b-5shot-lenient
step qwen3-1.7b-zeroshot-lenient eval/gen_preds.py --model Qwen/Qwen3-1.7B --lenient --system qwen3-1.7b-zeroshot-lenient
step qwen3-0.6b-zeroshot-lenient eval/gen_preds.py --model Qwen/Qwen3-0.6B --lenient --system qwen3-0.6b-zeroshot-lenient
echo "$(date +%H:%M) queue finished"

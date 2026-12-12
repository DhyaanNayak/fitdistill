#!/usr/bin/env bash
# Queue 2 of 2 (run after gpu_queue.sh has finished: one GPU job at a time).
#   a  p_yes on valid for modernbert and the LoRA final run (+ tfidf_lr export on CPU if missing)  -> results/preds/valid/
#   b  latency harness, 4 local systems, fresh process per measurement                             -> results/latency.json
#   c  LoRA rank 64 (final-r64-lr0.0002): train, val_f1, gen_preds on gold
#   d  LoRA rank 32 second seed (final-r32-lr0.0002-s2): train, val_f1, gen_preds on gold
#   e  Qwen3-4B QLoRA (qwen3-4b-qlora-r32): capped train, gen_preds on gold
# Resumable at every level: a finished step is skipped (its output file exists); a killed training run resumes from its newest
# checkpoint (--resume); a killed gen_preds / valid_p_yes run resumes from its partial file; each command is retried up to
# MAX_TRIES times (the low-memory guard has killed jobs at model-load spikes). If the guard kills this queue itself, just rerun it.
# Training, val_f1 and generation are separate processes (reloading a model in the training process fails on WSL).
# Training uses expandable_segments:True; everything that generates or loads for inference uses expandable_segments:False, batch 4.
# Does NOT run eval/run.py.
#   wsl -d Ubuntu -- bash /mnt/c/SN/fitdistill/eval/gpu_queue_extras.sh [--from a|b|c|d|e] [--skip-e]
# Step e knobs (env): QLORA_MAX_STEPS (default 750 = 0.73 epoch; cosine schedule runs over this many steps), QLORA_BUDGET_MIN (default 160 min; hard
# wall-clock stop, cumulative across resumes). Defaults from the 2026-12-09 smoke: 4B nf4 trains at ~650 tok/s (~7070 tokens/step) -> ~10.9 s/step; 750 steps ~ 140 min incl. evals.
set -uo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$HOME/fitdistill-outputs/logs"; mkdir -p "$LOGS"
RUN="$REPO/phase0/run.sh"
B=4
MAX_TRIES=3
QLORA_MAX_STEPS="${QLORA_MAX_STEPS:-750}"
QLORA_BUDGET_MIN="${QLORA_BUDGET_MIN:-160}"
FROM=a; SKIP_E=0
while [ $# -gt 0 ]; do
  case "$1" in
    --from) FROM="${2:?--from needs a step letter}"; shift 2 ;;
    --skip-e) SKIP_E=1; shift ;;
    *) echo "usage: $0 [--from a|b|c|d|e] [--skip-e]"; exit 2 ;;
  esac
done
case "$FROM" in a|b|c|d|e) ;; *) echo "--from must be one of a b c d e"; exit 2 ;; esac
TRAIN_ALLOC="expandable_segments:True"
GEN_ALLOC="expandable_segments:False"

wanted() { [[ ! "$1" < "$FROM" ]] && { [ "$1" != e ] || [ "$SKIP_E" = 0 ]; }; }

# try <label> <alloc conf> <script and args...>: up to MAX_TRIES attempts, details appended to $LOGS/extras_<label>.log
try() {
  local label="$1" alloc="$2"; shift 2
  local n
  for n in $(seq 1 "$MAX_TRIES"); do
    echo "$(date +%H:%M) start $label (attempt $n/$MAX_TRIES, $alloc)"
    if PYTORCH_CUDA_ALLOC_CONF="$alloc" bash "$RUN" "$@" >> "$LOGS/extras_$label.log" 2>&1; then
      echo "$(date +%H:%M) done $label"; return 0
    fi
    echo "$(date +%H:%M) FAILED $label attempt $n (see $LOGS/extras_$label.log)"
    sleep 30
  done
  return 1
}

# step_file <label> <done-file> <alloc> <cmd...>: skip when <done-file> exists
step_file() {
  local label="$1" done_file="$2"; shift 2
  if [ -f "$done_file" ]; then echo "$(date +%H:%M) skip $label (done)"; return 0; fi
  try "$label" "$@"
}

# lora_run <run-name> <gen system name> <train args...>: train -> val_f1 -> gen_preds on gold
lora_run() {
  local run="$1" sys="$2" res="$REPO/results/train_$1.json"; shift 2
  if [ -f "$res" ]; then echo "$(date +%H:%M) skip train $run (done)"; else
    try "train_$run" "$TRAIN_ALLOC" train/train_lora.py --run-name "$run" --resume --val-rows 0 "$@" || return 1
  fi
  if grep -q '"val":' "$res"; then echo "$(date +%H:%M) skip val_f1 $run (done)"; else
    try "val_$run" "$GEN_ALLOC" train/val_f1.py --run-name "$run" --rows 600 --batch "$B" || return 1
  fi
  step_file "gen_$run" "$REPO/results/preds/$sys.jsonl" "$GEN_ALLOC" eval/gen_preds.py --run-name "$run" --system "$sys" --batch "$B"
}

echo "$(date +%H:%M) extras queue start (from $FROM, skip-e=$SKIP_E)"

if wanted a; then
  step_file tfidf_export "$REPO/results/preds/valid/tfidf_lr.jsonl" "$GEN_ALLOC" baselines/tfidf_lr.py --export
  step_file valid_modernbert "$REPO/results/preds/valid/modernbert.jsonl" "$GEN_ALLOC" eval/valid_p_yes.py --system modernbert
  step_file valid_lora "$REPO/results/preds/valid/qwen3-1.7b-lora-final-r32-lr0.0002.jsonl" "$GEN_ALLOC" eval/valid_p_yes.py --system lora --run-name final-r32-lr0.0002 --batch "$B"
fi

if wanted b; then
  step_file latency "$REPO/results/latency.json" "$GEN_ALLOC" eval/latency.py
fi

if wanted c; then
  lora_run final-r64-lr0.0002 qwen3-1.7b-lora-final-r64-lr0.0002 --rank 64 --lr 0.0002 --epochs 1.0 --seed 0 --save-steps 50
fi

if wanted d; then
  lora_run final-r32-lr0.0002-s2 qwen3-1.7b-lora-final-r32-lr0.0002-s2 --rank 32 --lr 0.0002 --epochs 1.0 --seed 1 --save-steps 50
fi

if wanted e; then
  RES_E="$REPO/results/train_qwen3-4b-qlora-r32.json"
  if [ -f "$RES_E" ]; then echo "$(date +%H:%M) skip train qwen3-4b-qlora-r32 (done)"; else
    try train_qwen3-4b-qlora-r32 "$TRAIN_ALLOC" train/train_lora.py --run-name qwen3-4b-qlora-r32 --model Qwen/Qwen3-4B --load-4bit --resume \
      --rank 32 --lr 0.0002 --seed 0 --max-steps "$QLORA_MAX_STEPS" --time-budget-min "$QLORA_BUDGET_MIN" --save-steps 25 --eval-rows 200 --val-rows 0
  fi
  [ -f "$RES_E" ] && step_file gen_qwen3-4b-qlora-r32 "$REPO/results/preds/qwen3-4b-qlora-r32.jsonl" "$GEN_ALLOC" eval/gen_preds.py --run-name qwen3-4b-qlora-r32 --system qwen3-4b-qlora-r32 --batch "$B"
fi

echo "$(date +%H:%M) extras queue finished"

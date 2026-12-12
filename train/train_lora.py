"""LoRA SFT on the built training file (bf16, all-linear, completion-only loss, gradient checkpointing).

    python train/train_lora.py --run-name r16-lr2e-4 --rank 16 --lr 2e-4 [--epochs 1.0 | --max-steps N]
    python train/train_lora.py --run-name qwen3-4b-qlora-r32 --model Qwen/Qwen3-4B --load-4bit --rank 32 --max-steps 500 --time-budget-min 160 --save-steps 25 --resume

--load-4bit: nf4 base (bitsandbytes, bf16 compute), LoRA adapter on top (QLoRA). --max-steps N makes the cosine schedule run over N steps
(a truncated epoch with a complete schedule); --time-budget-min is a hard wall-clock stop (cumulative across resumes, evals included)
that ends the run mid-schedule if the steps would not fit. The result file records the fraction of an epoch actually trained.
--save-steps N writes a resumable checkpoint every N steps (last 2 kept, in the run's output dir); --resume continues from the newest
one (a fresh start when there is none). train_seconds then sums the segments up to each checkpoint plus the final one, so steps lost to a kill
and redone are counted once; peak VRAM covers the last process only.

Run in WSL (phase0/run.sh). Adapter -> ~/fitdistill-outputs/<run_name>/adapter; metrics (no data rows) ->
results/train_<run_name>.json; then train/val_f1.py runs in a fresh process and merges its metrics under "val".

Length grouping: transformers 5 replaced `group_by_length` with train_sampling_strategy="group_by_length"
(LengthGroupedSampler: shuffled megabatches of up to 50 optimizer batches, sorted by length within, lengths from
input_ids). On by default; --no-group-by-length turns it off. Caveat: sorted megabatches make consecutive optimizer
steps length-homogeneous (title-only steps, then posting-heavy steps).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PINNED_REVISIONS, nf4_config  # noqa: E402
from train.val_f1 import select_rows  # noqa: E402

OUT_ROOT = Path(os.environ.get("FITDISTILL_OUTPUTS", Path.home() / "fitdistill-outputs"))
BATCH, ACCUM, MAX_LEN, N_EVALS = 2, 8, 2048, 4


def load(path: Path, drop_synthetic: bool = False) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return [r for r in rows if not (drop_synthetic and r["meta"]["synthetic"])]


class WallClock(TrainerCallback):
    """Cumulative wall-clock across resumes (sidecar written at every checkpoint) and an optional wall-clock stop."""

    def __init__(self, path: Path, prior_s: float, budget_s: float | None):
        self.path, self.prior_s, self.budget_s = path, prior_s, budget_s
        self.t0 = time.perf_counter()
        self.stopped = False

    def elapsed(self) -> float:
        return self.prior_s + time.perf_counter() - self.t0

    def on_save(self, args, state, control, **kwargs):
        self.path.write_text(json.dumps({"seconds": self.elapsed()}))

    def on_step_end(self, args, state, control, **kwargs):
        if self.budget_s and self.elapsed() > self.budget_s:
            control.should_training_stop = self.stopped = True


def dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows])  # meta dropped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B", choices=sorted(PINNED_REVISIONS), help="revision comes from eval.common.PINNED_REVISIONS")
    ap.add_argument("--load-4bit", action="store_true", help="nf4 base, bf16 compute (QLoRA)")
    ap.add_argument("--time-budget-min", type=float, default=None, help="stop training once cumulative wall-clock exceeds this")
    ap.add_argument("--save-steps", type=int, default=0, help="checkpoint every N steps (0 = none)")
    ap.add_argument("--resume", action="store_true", help="continue from the newest checkpoint in the run's output dir, if any")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=None, help="default 2*rank")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    ap.add_argument("--train-file", default="data/build/train.jsonl")
    ap.add_argument("--valid-file", default="data/build/valid.jsonl")
    ap.add_argument("--eval-rows", type=int, default=400)
    ap.add_argument("--val-rows", type=int, default=600, help="rows for the generative val_f1 run (0 = skip it)")
    ap.add_argument("--no-synthetic", action="store_true")
    ap.add_argument("--no-group-by-length", dest="group_by_length", action="store_false")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    alpha = args.alpha or 2 * args.rank

    train_path, valid_path = REPO / args.train_file, REPO / args.valid_file
    train_rows = load(train_path, args.no_synthetic)
    eval_rows = select_rows(load(valid_path), args.eval_rows)
    steps_per_epoch = math.ceil(len(train_rows) / (BATCH * ACCUM))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(steps_per_epoch * args.epochs)
    out_dir = OUT_ROOT / args.run_name

    revision = PINNED_REVISIONS[args.model]
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    init_kwargs = {"revision": revision, "dtype": torch.bfloat16, "device_map": {"": 0}}
    if args.load_4bit:
        init_kwargs["quantization_config"] = nf4_config()
    cfg = SFTConfig(
        output_dir=str(out_dir),
        max_steps=total_steps,
        per_device_train_batch_size=BATCH,
        per_device_eval_batch_size=BATCH,
        gradient_accumulation_steps=ACCUM,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.03 * total_steps)),
        logging_steps=max(1, total_steps // 20),
        eval_strategy="steps",
        eval_steps=max(1, total_steps // N_EVALS),
        bf16=True,
        max_length=MAX_LEN,
        gradient_checkpointing=True,
        completion_only_loss=True,
        train_sampling_strategy="group_by_length" if args.group_by_length else "random",
        include_num_input_tokens_seen="non_padding",
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        save_total_limit=2,
        report_to="none",
        seed=args.seed,
        model_init_kwargs=init_kwargs,
    )
    lora = LoraConfig(r=args.rank, lora_alpha=alpha, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=args.model, args=cfg, train_dataset=dataset(train_rows), eval_dataset=dataset(eval_rows), processing_class=tok, peft_config=lora)
    ckpt = get_last_checkpoint(str(out_dir)) if args.resume and out_dir.is_dir() else None
    clock_path = out_dir / "wallclock.json"
    clock = WallClock(clock_path, json.loads(clock_path.read_text())["seconds"] if ckpt else 0.0, args.time_budget_min * 60 if args.time_budget_min else None)
    trainer.add_callback(clock)
    print(f"resuming from {ckpt}" if ckpt else "starting from scratch", flush=True)
    dataset_tokens = sum(len(x) for x in trainer.train_dataset["input_ids"])

    torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train(resume_from_checkpoint=ckpt)
    wall_s = clock.elapsed()
    log = trainer.state.log_history
    eval_s = sum(h["eval_runtime"] for h in log if "eval_runtime" in h)
    train_s = wall_s - eval_s
    manifest = json.loads((REPO / "data" / "MANIFEST.json").read_text())

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)
    result = {
        "run_name": args.run_name,
        "args": vars(args) | {"alpha": alpha, "batch": BATCH, "grad_accum": ACCUM, "max_length": MAX_LEN},
        "model": args.model,
        "revision": revision,
        "build_version": manifest["build_version"],
        "manifest_train_sha256": manifest["files"]["train.jsonl"]["sha256"],
        "train_file_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "train_rows": len(train_rows),
        "train_dataset_tokens": dataset_tokens,
        "eval_rows": len(eval_rows),
        "steps": trainer.state.global_step,
        "steps_per_epoch": steps_per_epoch,
        "planned_steps": total_steps,
        "epoch_fraction_trained": trainer.state.global_step / steps_per_epoch,
        "stopped_by": "time_budget" if clock.stopped else "planned_steps",
        "resumed_from": ckpt,
        "train_seconds": round(train_s, 1),
        "eval_seconds": round(eval_s, 1),
        "train_tokens_seen": trainer.state.num_input_tokens_seen,
        "train_tokens_per_s": round(trainer.state.num_input_tokens_seen / train_s, 1),
        "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2),
        "train_loss": train_out.training_loss,
        "train_loss_curve": [[h["step"], h["loss"]] for h in log if "loss" in h],
        "eval_losses": [[h["step"], h["eval_loss"]] for h in log if "eval_loss" in h],
        "adapter_dir": str(adapter_dir),
    }
    path = REPO / "results" / f"train_{args.run_name}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")  # before the val subprocess, so a val crash loses nothing
    print(json.dumps({k: v for k, v in result.items() if k != "train_loss_curve"}, indent=2))

    # Fresh process for generation: reloading a model in the training process fails on WSL.
    del trainer
    if args.val_rows:
        subprocess.run([sys.executable, str(REPO / "train" / "val_f1.py"), "--run-name", args.run_name, "--rows", str(args.val_rows)], check=True)


if __name__ == "__main__":
    main()

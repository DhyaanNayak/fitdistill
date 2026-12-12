"""Phase 0 smoke LoRA (week 0.5, laptop).

Trains a short LoRA (or QLoRA) on toy data in the real data format, then proves the adapter saves, reloads and
generates. Records training tokens/s, decode tokens/s at batch 1, and peak VRAM to
results/phase0_smoke_<tag>.json.

Toy data only: invented titles and filler postings, nothing from the private corpus. The format mirrors
section 5: chat prompt -> assistant turn holding the compact JSON label, loss on the completion only.

Run inside WSL:
    python phase0/smoke_lora.py --model Qwen/Qwen3-1.7B --steps 50
    python phase0/smoke_lora.py --model Qwen/Qwen3-4B --qlora --steps 20 --tag qwen3-4b-qlora
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# Hub commits verified with phase0/verify_models.py (docs/phase0.md).
PINNED = {"Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"}

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = Path(os.environ.get("FITDISTILL_OUTPUTS", Path.home() / "fitdistill-outputs"))

SYSTEM = "You classify job postings for a candidate. Answer with compact JSON only."
YES = [
    ("AI Engineer", "Member of Technical Staff"),
    ("AI Engineer", "Applied Scientist, LLMs"),
    ("AI Engineer", "Software Engineer, Agents"),
    ("AI Engineer", "Research Engineer, Post-training"),
    ("AI Engineer", "Senior ML Engineer"),
    ("AI Engineer", "AI Security Engineer"),
    ("GTM Engineer", "GTM Engineer"),
    ("GTM Engineer", "Founding Growth Engineer"),
    ("GTM Engineer", "Forward Deployed Engineer"),
    ("AI Engineer", "Founding Engineer (AI)"),
]
NO = [
    ("AI Engineer", "QA Analyst", "off_role"),
    ("AI Engineer", "iOS Developer", "reject_family"),
    ("AI Engineer", "Head of Engineering", "seniority_mismatch"),
    ("AI Engineer", "Data Scientist", "off_role"),
    ("GTM Engineer", "Account Executive", "off_role"),
    ("GTM Engineer", "VP Sales", "seniority_mismatch"),
    ("AI Engineer", "Graphic Designer", "reject_family"),
    ("AI Engineer", "Summer Intern, ML", "seniority_mismatch"),
]
ELIG = [
    ("We sponsor Skilled Worker visas for this London role.", "uk_sponsorship"),
    ("Fully remote, anywhere in the world.", "remote_global"),
    ("Based in Berlin. We sponsor visas and offer relocation support.", "intl_sponsor_or_relocation"),
    ("Candidates must already have the right to work in the UK. We cannot sponsor.", "not_eligible"),
    ("", "unknown"),
]
FILLER = (
    "You will work with product and research teams to ship features used by thousands of customers. "
    "Our stack includes Python, TypeScript, Postgres and a modern cloud platform. We value ownership, "
    "clear writing and fast iteration. Benefits include a pension, private health cover and learning budget. "
)


def title_item(role: str, title: str, fit: str, reason: str) -> dict:
    prompt = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"target_role: {role}\njob_title: {title}"},
    ]
    label = {"fit": fit, "reason": reason}
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": json.dumps(label, separators=(",", ":"))}]}


def posting_item(rng: random.Random, role: str, title: str, fit: str, reason: str, n_filler: int) -> dict:
    statement, elig = rng.choice(ELIG)
    body = FILLER * n_filler
    cut = rng.randrange(len(body) // 2, len(body))
    desc = (body[:cut] + " " + statement + " " + body[cut:])[:6000]  # plan caps descriptions at 6,000 chars
    prompt = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"target_role: {role}\njob_title: {title}\nlocation: London, UK\ndescription: {desc}"},
    ]
    label = {"fit": fit, "reason": reason, "eligibility": elig, "confidence": 0.9, "evidence": statement[:80]}
    return {"prompt": prompt, "completion": [{"role": "assistant", "content": json.dumps(label, separators=(",", ":"))}]}


def toy_dataset(n: int, long_frac: float, n_filler: int, seed: int = 0) -> Dataset:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        if rng.random() < 0.5:
            role, title = rng.choice(YES)
            fit, reason = "yes", rng.choice(["ai_ml_match", "role_match", "accept_family"])
        else:
            role, title, reason = rng.choice(NO)
            fit = "no"
        rows.append(posting_item(rng, role, title, fit, reason, n_filler) if rng.random() < long_frac else title_item(role, title, fit, reason))
    return Dataset.from_list(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--revision", default=None, help="pin a Hub commit; defaults to the verified one for known models")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--long-frac", type=float, default=0.3, help="share of long posting items")
    ap.add_argument("--n-filler", type=int, default=20, help="filler repeats; 20 ~ 6,000 chars ~ 1.4k tokens")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--no-gc", action="store_true", help="disable gradient checkpointing")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--data", default=None, help="train on the LONGEST rows of this built jsonl (VRAM worst case) instead of toy data")
    ap.add_argument("--probe-only", action="store_true", help="internal: reload adapter and generate")
    args = ap.parse_args()
    args.revision = args.revision or PINNED.get(args.model)
    if args.revision is None:
        raise SystemExit(f"no pinned revision for {args.model}: verify it with phase0/verify_models.py, then pass --revision")

    tag = args.tag or (args.model.split("/")[-1].lower() + ("-qlora" if args.qlora else "-lora"))
    out_dir = OUT_ROOT / f"phase0-{tag}"
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    quant = (
        BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        if args.qlora
        else None
    )
    if args.probe_only:
        probe(args, tag, quant)
        return
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0})

    n_rows = args.steps * args.batch * args.grad_accum
    if args.data:
        rows = [json.loads(line) for line in open(args.data, encoding="utf-8")]
        rows.sort(key=lambda r: len(r["prompt"][-1]["content"]), reverse=True)
        ds = Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"]} for r in rows[:n_rows]])
    else:
        ds = toy_dataset(n_rows, args.long_frac, args.n_filler)

    cfg = SFTConfig(
        output_dir=str(out_dir),
        max_steps=args.steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_steps=min(5, args.steps // 10),
        logging_steps=5,
        bf16=True,
        max_length=args.max_len,
        gradient_checkpointing=not args.no_gc,
        completion_only_loss=True,
        save_strategy="no",
        report_to="none",
        seed=0,
    )
    lora = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=lora)

    # Count the real (unpadded) tokens the trainer will see, and how many are truncated.
    lens = [len(x) for x in trainer.train_dataset["input_ids"]]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_out = trainer.train()
    train_s = time.perf_counter() - t0
    peak_train = torch.cuda.max_memory_allocated() / 2**30
    peak_train_reserved = torch.cuda.max_memory_reserved() / 2**30
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]

    adapter_dir = out_dir / "adapter"
    trainer.model.save_pretrained(adapter_dir)

    result = {
        "tag": tag,
        "model": args.model,
        "revision": args.revision,
        "mode": "qlora-nf4" if args.qlora else "lora-bf16",
        "steps": args.steps,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "max_len": args.max_len,
        "lora_rank": args.rank,
        "gradient_checkpointing": not args.no_gc,
        "rows": n_rows,
        "data": args.data or "toy",
        "seq_len_mean": round(sum(lens) / len(lens), 1),
        "seq_len_max": max(lens),
        "train_seconds": round(train_s, 1),
        "train_tokens_per_s": round(sum(lens) / train_s, 1),
        "loss_first": losses[0] if losses else None,
        "loss_last": losses[-1] if losses else None,
        "train_loss": train_out.training_loss,
        "peak_vram_train_gb": round(peak_train, 2),
        "peak_vram_train_reserved_gb": round(peak_train_reserved, 2),
        "adapter_dir": str(adapter_dir),
    }
    path = REPO / "results" / f"phase0_smoke_{tag}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")  # written before the probe, so a probe crash loses nothing
    print(json.dumps(result, indent=2))

    # Reload in a fresh process: reloading inside the training process failed on WSL with
    # "CUDA driver error: device not ready / Failed to create GPU mapping".
    cmd = [sys.executable, __file__, "--probe-only", "--model", args.model, "--revision", args.revision, "--tag", tag] + (["--qlora"] if args.qlora else [])
    subprocess.run(cmd, check=True)


def probe(args: argparse.Namespace, tag: str, quant: BitsAndBytesConfig | None) -> None:
    """Reload base + adapter from disk, generate once at batch 1, merge the numbers into the result file."""
    adapter_dir = OUT_ROOT / f"phase0-{tag}" / "adapter"
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    base = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, dtype=torch.bfloat16, quantization_config=quant, device_map={"": 0})
    model = PeftModel.from_pretrained(base, adapter_dir).eval()
    prompt = title_item("AI Engineer", "Research Engineer, Post-training", "yes", "ai_ml_match")["prompt"]
    ids = tok.apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True).to(0)
    torch.cuda.reset_peak_memory_stats()
    model.generate(**ids, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)  # warm-up
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    gen_s = time.perf_counter() - t0
    new_tokens = out.shape[1] - ids["input_ids"].shape[1]
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    path = REPO / "results" / f"phase0_smoke_{tag}.json"
    result = json.loads(path.read_text()) if path.exists() else {"tag": tag}
    result.update(
        peak_vram_infer_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
        decode_tokens_per_s_b1_hf_peft=round(new_tokens / gen_s, 1),
        probe_output=text,
        probe_json_valid=_is_json(text),
    )
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def _is_json(s: str) -> bool:
    try:
        json.loads(s.strip())
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()

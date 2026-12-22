"""Generative validation of a trained adapter: greedy decode on a fixed valid subset, parse, score.

    python train/val_f1.py --run-name X [--rows 600]       # standalone; train_lora.py launches it in a fresh process

Fresh process on purpose: reloading a model in the training process fails on WSL ("Failed to create GPU mapping").
Reads results/train_<run_name>.json (written by train_lora.py) for the revision and adapter path and merges its
metrics into that file under "val". No data rows are written: counts and metrics only.

Metrics: fit precision/recall/F1 (class "yes") per target; reason macro-F1 (all rows, classes with gold support);
eligibility macro-F1 (posting rows, classes with gold support); invalid-output rate (parse_label is None, counted
as a miss in every metric); rows/s.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import nf4_config  # noqa: E402
from train.format import ELIGIBILITY, REASONS, parse_label  # noqa: E402

SEED = "fitdistill-13"
TARGETS = ("AI Engineer", "GTM Engineer")
MAX_NEW_TOKENS = 96


def gold_label(row: dict) -> dict:
    return json.loads(row["completion"][0]["content"])


def select_rows(rows: list[dict], n: int, seed: str = SEED) -> list[dict]:
    """Deterministic subset of n rows: positives and non-unknown-eligibility rows first, then the rest, each in hash order."""

    def h(i: int) -> str:
        return hashlib.sha256(f"{seed}|valsel|{i}".encode()).hexdigest()

    labels = [gold_label(r) for r in rows]
    prio = sorted((i for i, g in enumerate(labels) if g["fit"] == "yes" or g.get("eligibility", "unknown") != "unknown"), key=h)
    taken = set(prio)
    rest = sorted((i for i in range(len(rows)) if i not in taken), key=h)
    return [rows[i] for i in sorted((prio + rest)[:n])]


def prf(pairs: list[tuple[str | None, str | None]], cls: str) -> dict:
    tp = sum(g == cls and p == cls for g, p in pairs)
    fp = sum(g != cls and p == cls for g, p in pairs)
    fn = sum(g == cls and p != cls for g, p in pairs)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0, "support": tp + fn, "predicted": tp + fp}


def macro_f1(pairs: list[tuple[str | None, str | None]], classes: tuple[str, ...]) -> float:
    scores = [prf(pairs, c) for c in classes]
    scores = [s["f1"] for s in scores if s["support"]]
    return sum(scores) / len(scores) if scores else 0.0


def score(rows: list[dict], preds: list[dict | None]) -> dict:
    golds = [gold_label(r) for r in rows]
    invalid = sum(p is None for p in preds)
    out: dict = {"rows": len(rows), "invalid_count": invalid, "invalid_rate": invalid / len(rows), "fit": {}}
    for t in TARGETS:
        pairs = [(g["fit"], p["fit"] if p else None) for r, g, p in zip(rows, golds, preds) if r["meta"]["target"] == t]
        out["fit"][t] = prf(pairs, "yes") | {"rows": len(pairs)}
    out["reason_macro_f1"] = macro_f1([(g["reason"], p["reason"] if p else None) for g, p in zip(golds, preds)], REASONS)
    post = [(g["eligibility"], p["eligibility"] if p else None) for g, p in zip(golds, preds) if "eligibility" in g]
    out["posting_rows"] = len(post)
    out["eligibility_macro_f1"] = macro_f1(post, ELIGIBILITY)
    out["eligibility_by_class"] = {c: prf(post, c) for c in ELIGIBILITY}
    return out


def generate(base: str, revision: str, adapter: Path, rows: list[dict], batch: int, load_4bit: bool = False) -> tuple[list[dict | None], float, float]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base, revision=revision, padding_side="left")
    kw = {"quantization_config": nf4_config()} if load_4bit else {}
    model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, **kw)
    model = PeftModel.from_pretrained(model, adapter).eval()
    texts = [tok.apply_chat_template(r["prompt"], add_generation_prompt=True, enable_thinking=False, tokenize=False) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    preds: list[dict | None] = [None] * len(rows)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for s in range(0, len(order), batch):
        idx = order[s : s + batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        for i, seq in zip(idx, out):
            preds[i] = parse_label(tok.decode(seq[enc["input_ids"].shape[1] :], skip_special_tokens=True), "eligibility" in gold_label(rows[i]))
    torch.cuda.synchronize()
    return preds, time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 2**30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--valid-file", default=None, help="default: the valid file the run trained with")
    args = ap.parse_args()

    res_path = REPO / "results" / f"train_{args.run_name}.json"
    res = json.loads(res_path.read_text())
    valid = REPO / (args.valid_file or res["args"]["valid_file"])
    rows = select_rows([json.loads(line) for line in valid.open(encoding="utf-8")], args.rows)
    preds, secs, peak = generate(res["model"], res["revision"], Path(res["adapter_dir"]).expanduser(), rows, args.batch, bool(res["args"].get("load_4bit")))
    val = score(rows, preds) | {
        "rows_per_s": len(rows) / secs,
        "gen_seconds": secs,
        "max_new_tokens": MAX_NEW_TOKENS,
        "batch": args.batch,
        "peak_vram_infer_gb": peak,
        "valid_file": str(valid.relative_to(REPO)),
    }
    res = json.loads(res_path.read_text())
    res["val"] = val
    res_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(val, indent=2))


if __name__ == "__main__":
    main()

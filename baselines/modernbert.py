"""System 2: ModernBERT-base fine-tuned with three heads (plain transformers + torch, no Trainer).

    python baselines/modernbert.py --dry-run         # data prep, token stats, CPU attention probe; no GPU
    python baselines/modernbert.py                   # train (GPU) -> best checkpoint -> fresh process predicts on gold

Input: "<target> [SEP] <title>" (+ "[SEP] <location> [SEP] <description>" for postings). Mean-pooled last hidden state ->
heads: fit (2), reason (6), eligibility (5; loss masked to posting rows). Loss = sum of the three mean CEs. fp32 master
weights + bf16 autocast + gradient checkpointing; length-bucketed batches under a token budget. Early stopping on valid
score = mean(AI fit F1, GTM fit F1, reason macro-F1, eligibility macro-F1), patience 2. Train and predict run in separate
processes (reload in the training process fails on WSL). Writes results/preds/modernbert.* ; checkpoint in outputs/ (git-ignored).
Predicted label per gold row: argmax of each head; evidence "". Eligibility is predicted for every desc row.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PINNED_REVISIONS, TARGETS, TRAIN_PATH, VALID_PATH, load_gold, prompt_fields, read_jsonl, write_preds  # noqa: E402
from train.format import ELIGIBILITY, FIT, REASONS  # noqa: E402
from train.val_f1 import gold_label, macro_f1, prf  # noqa: E402

MODEL = "answerdotai/ModernBERT-base"
SYSTEM = "modernbert"
CKPT = REPO / "outputs" / "modernbert" / "best.pt"
IGNORE = -100


def encode_text(f: dict, sep: str) -> str:
    parts = [f["target"], f["title"]]
    if f["description"] is not None:
        parts += [f["location"], f["description"]]
    return f" {sep} ".join(parts)


def targets_of(label: dict) -> tuple[int, int, int]:
    return FIT.index(label["fit"]), REASONS.index(label["reason"]), ELIGIBILITY.index(label["eligibility"]) if "eligibility" in label else IGNORE


def prepare(tok, rows: list[dict], max_len: int, labelled: bool) -> list[dict]:
    fs = [prompt_fields(r) for r in rows]
    enc = tok([encode_text(f, tok.sep_token) for f in fs], truncation=True, max_length=max_len)["input_ids"]
    items = []
    for k, ids in enumerate(enc):
        it = {"ids": ids, "has_desc": fs[k]["description"] is not None}
        if labelled:
            it["y"] = targets_of(gold_label(rows[k]) if "completion" in rows[k] else rows[k]["gold"])
        items.append(it)
    return items


def token_stats(tok, rows: list[dict]) -> dict:
    fs = [prompt_fields(r) for r in rows]
    n = np.array([len(x) for x in tok([encode_text(f, tok.sep_token) for f in fs])["input_ids"]])
    return {"rows": len(n), "p50": int(np.percentile(n, 50)), "p95": int(np.percentile(n, 95)), "p99": int(np.percentile(n, 99)), "max": int(n.max()),
            **{f"over_{m}": float((n > m).mean()) for m in (512, 1024, 2048)}}


def batches(items: list[dict], max_tokens: int, max_rows: int, shuffle: bool, rng: random.Random):
    order = list(range(len(items)))
    if shuffle:
        rng.shuffle(order)
        mega = [sorted(order[i:i + 512], key=lambda j: len(items[j]["ids"])) for i in range(0, len(order), 512)]
    else:
        mega = [sorted(order, key=lambda j: len(items[j]["ids"]))]
    out = []
    for m in mega:
        cur: list[int] = []
        for j in m:
            if cur and (len(items[j]["ids"]) * (len(cur) + 1) > max_tokens or len(cur) >= max_rows):  # sorted ascending: j is the longest
                out.append(cur)
                cur = []
            cur.append(j)
        if cur:
            out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(items: list[dict], idx: list[int], pad_id: int, device):
    import torch

    n = max(len(items[j]["ids"]) for j in idx)
    ids = torch.full((len(idx), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(idx), n), dtype=torch.long)
    for r, j in enumerate(idx):
        L = len(items[j]["ids"])
        ids[r, :L] = torch.tensor(items[j]["ids"])
        mask[r, :L] = 1
    batch = {"input_ids": ids.to(device), "attention_mask": mask.to(device)}
    if "y" in items[idx[0]]:
        batch["y"] = torch.tensor([items[j]["y"] for j in idx], device=device)
    return batch


def build_model(attn: str | None):
    import torch
    from transformers import AutoModel

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            kw = {"attn_implementation": attn} if attn else {}
            self.enc = AutoModel.from_pretrained(MODEL, revision=PINNED_REVISIONS[MODEL], **kw)
            h = self.enc.config.hidden_size
            self.drop = torch.nn.Dropout(0.1)
            self.heads = torch.nn.ModuleList(torch.nn.Linear(h, n) for n in (len(FIT), len(REASONS), len(ELIGIBILITY)))

        def forward(self, input_ids, attention_mask):
            hid = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(hid.dtype)
            pooled = self.drop((hid * m).sum(1) / m.sum(1))
            return [h(pooled) for h in self.heads]

    return Net()


def predict(model, items: list[dict], pad_id: int, device, max_tokens: int = 16384) -> list[tuple[list[float], list[float], list[float]]]:
    import torch

    out: list = [None] * len(items)
    model.eval()
    for idx in batches(items, max_tokens, 64, False, random.Random(0)):
        b = collate(items, idx, pad_id, device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(b["input_ids"], b["attention_mask"])
        pr = [torch.softmax(x.float(), -1).cpu().tolist() for x in lg]
        for r, j in enumerate(idx):
            out[j] = (pr[0][r], pr[1][r], pr[2][r])
    return out


def to_pred(p, has_desc: bool) -> dict:
    pred = {"fit": FIT[int(np.argmax(p[0]))], "reason": REASONS[int(np.argmax(p[1]))]}
    if has_desc:
        pred |= {"eligibility": ELIGIBILITY[int(np.argmax(p[2]))], "evidence": ""}
    return pred


def valid_score(probs, items, rows) -> float:
    labels = [gold_label(r) for r in rows]
    preds = [to_pred(p, it["has_desc"]) for p, it in zip(probs, items)]
    fits = [prf([(g["fit"], p["fit"]) for g, p, r in zip(labels, preds, rows) if r["meta"]["target"] == t], "yes")["f1"] for t in TARGETS]
    reason = macro_f1([(g["reason"], p["reason"]) for g, p in zip(labels, preds)], REASONS)
    elig = macro_f1([(g["eligibility"], p["eligibility"]) for g, p in zip(labels, preds) if "eligibility" in g], ELIGIBILITY)
    return float(np.mean([*fits, reason, elig]))


def train(args) -> None:
    import torch

    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    tok = AutoTokenizer.from_pretrained(MODEL, revision=PINNED_REVISIONS[MODEL])
    trs, vas = read_jsonl(TRAIN_PATH), read_jsonl(VALID_PATH)
    tr, va = prepare(tok, trs, args.max_len, True), prepare(tok, vas, args.max_len, True)
    dev = torch.device("cuda")
    model = build_model(args.attn).to(dev)
    model.enc.gradient_checkpointing_enable()
    rng = random.Random(0)
    torch.manual_seed(0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps_per_epoch = len(batches(tr, args.max_tokens, args.max_rows, True, random.Random(0)))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps_per_epoch * args.epochs), steps_per_epoch * args.epochs)
    best, bad, hist, t0 = -1.0, 0, [], time.perf_counter()
    CKPT.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()
    for ep in range(args.epochs):
        model.train()
        tot = 0.0
        for idx in batches(tr, args.max_tokens, args.max_rows, True, rng):
            b = collate(tr, idx, tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = model(b["input_ids"], b["attention_mask"])
            loss = sum(torch.nn.functional.cross_entropy(x.float(), b["y"][:, k], ignore_index=IGNORE) for k, x in enumerate(lg) if (b["y"][:, k] != IGNORE).any())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            tot += float(loss)
        score = valid_score(predict(model, va, tok.pad_token_id, dev), va, vas)
        hist.append({"epoch": ep + 1, "train_loss": tot / steps_per_epoch, "valid_score": score, "elapsed_s": time.perf_counter() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), CKPT)
        else:
            bad += 1
            if bad >= 2:
                break
    (CKPT.parent / "train.json").write_text(json.dumps({"history": hist, "best_valid_score": best, "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
                                                       "train_seconds": time.perf_counter() - t0, "args": vars(args)}, indent=2))


def predict_gold(args) -> None:
    import torch

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=PINNED_REVISIONS[MODEL])
    gold = load_gold()
    items = prepare(tok, gold, args.max_len, False)
    dev = torch.device("cuda")
    model = build_model(args.attn).to(dev)
    model.load_state_dict(torch.load(CKPT, map_location=dev))
    torch.cuda.reset_peak_memory_stats()
    probs = predict(model, items, tok.pad_token_id, dev)
    lat: list[float | None] = [None] * len(gold)
    one = lambda i: predict(model, [items[i]], tok.pad_token_id, dev)  # noqa: E731
    t = time.perf_counter()
    one(0)
    cold_ms = (time.perf_counter() - t) * 1000  # warm weights but first batch-1 shape; true process-cold not separable after the bulk pass
    for i in np.linspace(0, len(gold) - 1, min(args.latency_rows, len(gold))).astype(int):
        torch.cuda.synchronize()
        t = time.perf_counter()
        one(int(i))
        torch.cuda.synchronize()
        lat[int(i)] = (time.perf_counter() - t) * 1000
    ts = json.loads((CKPT.parent / "train.json").read_text())
    ok = [v for v in lat if v is not None]
    write_preds(SYSTEM, [{"i": i, "pred": to_pred(p, items[i]["has_desc"]), "p_yes": p[0][FIT.index("yes")], "latency_ms": lat[i]} for i, p in enumerate(probs)], {
        "system": SYSTEM, "model": MODEL, "revision": PINNED_REVISIONS[MODEL], "settings": ts["args"] | {"pooling": "mean", "attn": args.attn or "auto"},
        "timings": {"train_seconds": ts["train_seconds"], "valid_history": ts["history"], "cold_ms": cold_ms, "latency_rows": len(ok),
                    "warm_p50_ms": float(np.percentile(ok, 50)), "warm_p95_ms": float(np.percentile(ok, 95)), "latency_scope": "batch 1, model forward + softmax"},
        "peak_vram_gb_train": ts["peak_vram_gb"], "peak_vram_gb_infer": torch.cuda.max_memory_allocated() / 2**30, "cost_usd": 0.0,
    })
    print("wrote", SYSTEM)


def dry_run(args) -> None:
    import torch

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, revision=PINNED_REVISIONS[MODEL])
    out = {"model": MODEL, "revision": PINNED_REVISIONS[MODEL]}
    for name, path in (("train", TRAIN_PATH), ("valid", VALID_PATH)):
        out[name] = token_stats(tok, read_jsonl(path))
    out["gold"] = token_stats(tok, load_gold())
    items = prepare(tok, read_jsonl(VALID_PATH)[:600], args.max_len, True)
    bs = batches(items, args.max_tokens, args.max_rows, True, random.Random(0))
    out["valid600_batches"] = {"n": len(bs), "max_padded_tokens": max(max(len(items[j]["ids"]) for j in b) * len(b) for b in bs)}
    # CPU attention probe: does the model run with sdpa (no flash-attn) on this transformers build?
    import transformers

    m = build_model(args.attn or "sdpa").eval()
    x = tok(["probe " * 300], return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        lg = m(x["input_ids"], x["attention_mask"])
    out["probe"] = {"transformers": transformers.__version__, "attn_implementation": m.enc.config._attn_implementation, "head_shapes": [list(t.shape) for t in lg],
                    "flash_attn_installed": __import__("importlib.util").util.find_spec("flash_attn") is not None}
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-tokens", type=int, default=8192, help="padded tokens per micro-batch")
    ap.add_argument("--max-rows", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--attn", default=None, help="attn_implementation override (default: library choice)")
    ap.add_argument("--latency-rows", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        dry_run(args)
    elif args.predict_only:
        predict_gold(args)
    else:
        train(args)
        subprocess.run([sys.executable, __file__, "--predict-only", "--max-len", str(args.max_len), "--latency-rows", str(args.latency_rows)] + (["--attn", args.attn] if args.attn else []), check=True)


if __name__ == "__main__":
    main()

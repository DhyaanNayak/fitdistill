"""Generative predictions on gold for a HF causal LM: base model (zero-shot or --shots k) or base + LoRA adapter.

    python eval/gen_preds.py --model Qwen/Qwen3-0.6B --shots 5 [--dry-run]
    python eval/gen_preds.py --run-name sweep-r8-lr0.0001            # reads results/train_<run>.json like train/val_f1.py

Writes results/preds/<system>.jsonl + .meta.json (system name defaults to <model-short>-<zeroshot|Nshot|lora-<run>>).
Greedy, max_new_tokens 96, left-padded batches sorted by length, Qwen3 enable_thinking=False. GPU only when not --dry-run.

p_yes: one extra teacher-forced forward on prompt + '{"fit":"', softmax over the first token of "yes" vs "no".
Latency: --latency-rows N rows (evenly spaced over gold) at batch 1 after one untimed warm-up call, plus one cold call
(the first generate after load) in meta; generate() only, p_yes pass excluded (a server gets it from logprobs).
Adapter is merged into the bf16 base before timing (served shape); with --load-4bit (QLoRA runs) the base is nf4 and the adapter stays unmerged.
Raw generations: appended per batch to results/preds/<system>.raw.jsonl ({"i","text","truncated","p_yes"}; git-ignored, private
text). A rerun with the same --system resumes from that file, skipping rows already in it (delete it to start over).
--lenient parses with eval.lenient.parse_lenient (think/fence/prose stripped) instead of strict parse_label; meta.json always
records both invalid rates and strict failure-cause counts. Thinking stays disabled either way (diagnosis 2026-12-09: the
untrained Qwen failures are not thinking-mode; with thinking on every row hits max_new_tokens inside <think>).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PINNED_REVISIONS, PREDS_DIR, TRAIN_PATH, is_posting, load_gold, nf4_config, read_jsonl, write_preds  # noqa: E402
from eval.lenient import failure_cause, format_flags, parse_lenient  # noqa: E402
from train.format import parse_label, user_content  # noqa: E402

SEED = "fitdistill-shots-13"
MAX_NEW_TOKENS = 96
SHOT_BUDGET_TOKENS = 2500
SHOT_DESC_CHARS = 1200
FIT_PREFIX = '{"fit":"'
# (kind, fit, want_known_eligibility) cycled until k shots; targets alternate AI, GTM. Covers both schemas and both fit classes.
SHOT_SLOTS = [("title", "yes", None), ("title", "no", None), ("desc", "no", True), ("desc", "yes", None), ("title", "no", None),
              ("desc", "no", False), ("title", "yes", None)]


def _h(i: int, slot: int) -> str:
    return hashlib.sha256(f"{SEED}|{slot}|{i}".encode()).hexdigest()


def _shot_ok(label: dict, f: dict, kind: str, want_known: bool | None) -> bool:
    if kind == "title":
        return True
    desc = f["description"][:SHOT_DESC_CHARS]
    ev = label.get("evidence", "")
    known = label["eligibility"] != "unknown"
    if want_known is not None and known != want_known:
        return False
    return ev == "" if not known else (ev != "" and ev in desc)


def select_shots(train: list[dict], k: int, count_tokens) -> list[tuple[dict, dict]]:
    """k deterministic (fields, label) exemplars from train (non-synthetic), within SHOT_BUDGET_TOKENS."""
    from eval.common import prompt_fields
    from train.val_f1 import gold_label

    cands = [(i, prompt_fields(r), gold_label(r), r["meta"]) for i, r in enumerate(train) if not r["meta"]["synthetic"]]
    shots, used, spent = [], set(), 0
    for s in range(k):
        kind, fit, want_known = SHOT_SLOTS[s % len(SHOT_SLOTS)]
        target = ("AI Engineer", "GTM Engineer")[s % 2]
        pool = [c for c in cands if c[0] not in used and c[3]["kind"] == kind and c[2]["fit"] == fit and c[1]["target"] == target]
        pool = [c for c in pool if _shot_ok(c[2], c[1], kind, want_known)] or [c for c in pool if _shot_ok(c[2], c[1], kind, None)]
        for i, f, label, _ in sorted(pool, key=lambda c: _h(c[0], s)):
            f = dict(f, description=f["description"][:SHOT_DESC_CHARS] if f["description"] is not None else None)
            cost = count_tokens(shot_user(f)) + count_tokens(json.dumps(label, ensure_ascii=False, separators=(",", ":")))
            if spent + cost <= SHOT_BUDGET_TOKENS:
                shots.append((f, label))
                used.add(i)
                spent += cost
                break
    return shots


def shot_user(f: dict) -> str:
    return user_content(f["target"], f["title"], f["location"], f["description"])


def build_messages(row: dict, shots: list[tuple[dict, dict]]) -> list[dict]:
    msgs = [row["prompt"][0]]
    for f, label in shots:
        msgs += [{"role": "user", "content": shot_user(f)}, {"role": "assistant", "content": json.dumps(label, ensure_ascii=False, separators=(",", ":"))}]
    return msgs + [row["prompt"][-1]]


def load_model(model_id: str, revision: str, adapter: Path | None, load_4bit: bool):
    """bf16 base with the adapter merged (served shape), or nf4 base with the adapter left unmerged (QLoRA: merging into rounded 4-bit weights would change the model)."""
    import torch
    from transformers import AutoModelForCausalLM

    kw = {"quantization_config": nf4_config()} if load_4bit else {}
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.bfloat16, device_map={"": 0}, **kw)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
        if not load_4bit:
            model = model.merge_and_unload()
    return model.eval()


def fit_p_yes(model, tok, texts: list[str]) -> list[float]:
    """P(fit == yes) per prompt text: teacher-forced forward on text + FIT_PREFIX, softmax over the first token of yes vs no."""
    import torch

    yes_id, no_id = (tok.encode(w, add_special_tokens=False)[0] for w in ("yes", "no"))
    enc = tok([t + FIT_PREFIX for t in texts], return_tensors="pt", padding=True, add_special_tokens=False).to(0)
    with torch.no_grad():
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()  # last position only: full-sequence logits (batch x len x 152k vocab) OOM an 8 GB card
    return torch.softmax(logits[:, [yes_id, no_id]], dim=-1)[:, 0].tolist()


def stats(v: list[int]) -> dict:
    return {"min": int(min(v)), "p50": int(np.percentile(v, 50)), "p95": int(np.percentile(v, 95)), "max": int(max(v)), "n": len(v)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--run-name", default=None, help="LoRA run: model/revision/adapter from results/train_<run>.json")
    ap.add_argument("--system", default=None)
    ap.add_argument("--load-4bit", action="store_true", help="nf4 base (bf16 compute); for --run-name the run's own setting is used")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--latency-rows", type=int, default=100)
    ap.add_argument("--lenient", action="store_true", help="score with the lenient parser (strip <think>/fences/prose, first JSON object)")
    ap.add_argument("--limit", type=int, default=None, help="smoke test: only the first N gold rows")
    ap.add_argument("--dry-run", action="store_true", help="build prompts, count tokens, exit (no model load)")
    args = ap.parse_args()

    adapter, load_4bit = None, args.load_4bit
    if args.run_name:
        res = json.loads((REPO / "results" / f"train_{args.run_name}.json").read_text())
        model_id, revision, adapter = res["model"], res["revision"], Path(res["adapter_dir"])
        load_4bit = bool(res["args"].get("load_4bit"))
    else:
        model_id, revision = args.model, PINNED_REVISIONS[args.model]
    short = model_id.split("/")[-1].lower()
    default = f"{short}-lora-{args.run_name}" if args.run_name else f"{short}-{f'{args.shots}shot' if args.shots else 'zeroshot'}"
    system = args.system or default

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, padding_side="left")
    count = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])  # noqa: E731
    shots = select_shots(read_jsonl(TRAIN_PATH), args.shots, count) if args.shots else []
    gold = load_gold()[:args.limit]
    texts = [tok.apply_chat_template(build_messages(r, shots), add_generation_prompt=True, enable_thinking=False, tokenize=False) for r in gold]
    lens = [count(t) for t in texts]
    if args.dry_run:
        out = {"system": system, "model": model_id, "revision": revision, "shots": len(shots), "shot_tokens": sum(count(shot_user(f)) + 25 for f, _ in shots),
               "prompt_tokens_all": stats(lens)}
        for kind in ("title", "desc"):
            out[f"prompt_tokens_{kind}"] = stats([n for n, r in zip(lens, gold) if r["meta"]["kind"] == kind])
        out["shot_kinds"] = [("desc" if f["description"] is not None else "title", lab["fit"]) for f, lab in shots]
        print(json.dumps(out))
        return

    import torch

    model = load_model(model_id, revision, adapter, load_4bit)
    torch.cuda.reset_peak_memory_stats()

    def gen(batch_texts: list[str]) -> list[tuple[str, bool]]:
        """(text, truncated): truncated = hit max_new_tokens without emitting an end-of-turn token."""
        enc = tok(batch_texts, return_tensors="pt", padding=True, add_special_tokens=False).to(0)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        return [(tok.decode(seq, skip_special_tokens=True), seq.shape[0] >= MAX_NEW_TOKENS and not bool(((seq == tok.eos_token_id) | (seq == tok.pad_token_id)).any()))
                for seq in new]

    def timed(text: str) -> float:
        torch.cuda.synchronize()
        t = time.perf_counter()
        gen([text])
        torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000

    cold_ms = timed(texts[0])  # first generate after load
    order = sorted(range(len(gold)), key=lambda i: lens[i])
    raw_path = PREDS_DIR / f"{system}.raw.jsonl"
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    raw: dict[int, dict] = {r["i"]: r for r in read_jsonl(raw_path)} if raw_path.exists() else {}
    if raw:
        print(f"resuming {system}: {len(raw)}/{len(gold)} rows in {raw_path.name}")
    t0 = time.perf_counter()
    todo = [i for i in order if i not in raw]
    with raw_path.open("a", encoding="utf-8") as fh:
        for s in range(0, len(todo), args.batch):
            idx = todo[s:s + args.batch]
            gens = gen([texts[i] for i in idx])
            pair = fit_p_yes(model, tok, [texts[i] for i in idx])
            for i, (text, trunc), p in zip(idx, gens, pair):
                raw[i] = {"i": i, "text": text, "truncated": trunc, "p_yes": p}
                fh.write(json.dumps(raw[i], ensure_ascii=False) + "\n")
            fh.flush()
    parse = parse_lenient if args.lenient else parse_label
    posting = [is_posting(r) for r in gold]  # schema follows prompt kind; gold dicts carry eligibility=null on title rows
    preds = [parse(raw[i]["text"], posting[i]) for i in range(len(gold))]
    p_yes = [raw[i]["p_yes"] for i in range(len(gold))]
    strict_invalid = sum(parse_label(raw[i]["text"], posting[i]) is None for i in range(len(gold)))
    lenient_invalid = sum(parse_lenient(raw[i]["text"], posting[i]) is None for i in range(len(gold)))
    causes: dict[str, int] = {}
    flags = {"think_block": 0, "code_fence": 0, "prose_around_json": 0}
    for i in range(len(gold)):
        c = failure_cause(raw[i]["text"], posting[i], raw[i]["truncated"])
        if c:
            causes[c] = causes.get(c, 0) + 1
        for k, v in format_flags(raw[i]["text"]).items():
            flags[k] += v
    gen_seconds = time.perf_counter() - t0

    latency: list[float | None] = [None] * len(gold)
    n_lat = min(args.latency_rows, len(gold))
    if n_lat:
        timed(texts[0])  # warm-up
        for i in np.linspace(0, len(gold) - 1, n_lat).astype(int):
            latency[int(i)] = timed(texts[int(i)])
    lat = [v for v in latency if v is not None]
    write_preds(system, [{"i": i, "pred": preds[i], "p_yes": p_yes[i], "latency_ms": latency[i]} for i in range(len(gold))], {
        "system": system, "model": model_id, "revision": revision, "adapter_dir": str(adapter) if adapter else None, "adapter_merged": bool(adapter) and not load_4bit, "load_4bit": load_4bit,
        "settings": {"shots": len(shots), "max_new_tokens": MAX_NEW_TOKENS, "batch": args.batch, "greedy": True, "enable_thinking": False, "parse_mode": "lenient" if args.lenient else "strict",
                     "p_yes": f"teacher-forced after {FIT_PREFIX}, softmax over first tokens of yes/no", "dtype": "bfloat16", "quantization": "nf4 (bnb, bf16 compute)" if load_4bit else None},
        "timings": {"gen_seconds": gen_seconds, "rows_per_s": len(gold) / gen_seconds, "cold_ms": cold_ms, "latency_rows": len(lat),
                    "warm_p50_ms": float(np.percentile(lat, 50)) if lat else None, "warm_p95_ms": float(np.percentile(lat, 95)) if lat else None,
                    "latency_scope": "generate() at batch 1, p_yes pass excluded"},
        "parse": {"mode": "lenient" if args.lenient else "strict", "invalid_strict": strict_invalid, "invalid_lenient": lenient_invalid,
                  "invalid_rate_strict": strict_invalid / len(gold), "invalid_rate_lenient": lenient_invalid / len(gold),
                  "strict_failure_causes": causes, "format_flags": flags, "raw_file": raw_path.name},
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30, "cost_usd": 0.0, "prompt_tokens": stats(lens),
    })
    print(f"wrote {system}: invalid={sum(p is None for p in preds)}/{len(preds)} strict={strict_invalid} lenient={lenient_invalid} causes={causes}")


if __name__ == "__main__":
    main()

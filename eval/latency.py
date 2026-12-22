"""Latency of every local system in one harness: same 100 gold rows, batch 1, warm p50/p95, cold start in fresh processes, peak VRAM.

    python eval/latency.py [--systems tfidf_lr,modernbert,lora:final-r32-lr0.0002,shots:Qwen/Qwen3-1.7B:5] [--repeats 3]

System specs: tfidf_lr (CPU, needs `baselines/tfidf_lr.py --export`), modernbert, lora:<train run name> (adapter merged into bf16 base;
a run trained with --load-4bit stays nf4 + unmerged), shots:<model id>:<k> (untrained base, k-shot prompt).
Rows: 100 gold rows, fixed seed, stratified so the title/posting mix matches gold (36 posting + 64 title), shuffled once; the same
rows, in the same order, for every system. Timed unit: gold row -> parsed label, i.e. prompt build + tokenization + forward/generate
+ decode + parse, batch 1, greedy, max_new_tokens 96 (eval.gen_preds.MAX_NEW_TOKENS). The p_yes pass is excluded (a server gets it from logprobs).
Each system runs in COLD_REPEATS fresh processes (CUDA state and the model are not shared; the parent never imports torch). Every process
reports import_s, load_s and first_answer_ms; process 0 additionally runs WARMUP untimed calls and the 100 timed rows (warm p50/p95) and
peak VRAM (weights included). cold_start_s = load_s + first answer; later repeats read weights from the OS page cache, the first may not.
This is an HF transformers harness (eager PyTorch / sklearn), not a serving stack: no vLLM, llama.cpp, continuous batching, KV-cache reuse
or quantised kernels, and absolute numbers do not transfer to one. Run it with the GPU otherwise idle. Writes results/latency.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PINNED_REVISIONS, TRAIN_PATH, is_posting, load_gold, prompt_fields, read_jsonl  # noqa: E402

SEED = 13
N_ROWS = 100
WARMUP = 5
COLD_REPEATS = 3
CHILD_TIMEOUT_S = 3600
DEFAULT_SYSTEMS = "tfidf_lr,modernbert,lora:final-r32-lr0.0002,shots:Qwen/Qwen3-1.7B:5"
OUT = REPO / "results" / "latency.json"
PARTS = Path(os.environ.get("FITDISTILL_OUTPUTS", Path.home() / "fitdistill-outputs")) / "latency_parts"


def select_latency_rows(gold: list[dict], n: int = N_ROWS, seed: int = SEED) -> list[int]:
    """Gold indices: per kind a seeded draw sized by the kind's share of gold (rounded), then one seeded shuffle."""
    rng = np.random.RandomState(seed)
    by_kind = {k: [i for i, r in enumerate(gold) if is_posting(r) == (k == "desc")] for k in ("title", "desc")}
    n_desc = round(n * len(by_kind["desc"]) / len(gold))
    picked = [int(i) for k, m in (("desc", n_desc), ("title", n - n_desc)) for i in rng.choice(by_kind[k], m, replace=False)]
    return [picked[j] for j in rng.permutation(len(picked))]


def percentiles(ms: list[float]) -> dict:
    return {"n": len(ms), "p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95)), "mean_ms": float(np.mean(ms))}


# ---- child: one fresh process, one system ----------------------------------------------------------------------------------------

def build_answerer(spec: str):
    """(answer(gold_row) -> parsed label or None, info dict). All loading happens here, inside the timed load_s."""
    kind, _, rest = spec.partition(":")
    if kind == "tfidf_lr":
        import joblib

        from baselines import tfidf_lr as tf

        m = joblib.load(tf.MODELS_PATH)
        feats = tf.TitleFeatures.from_vecs(m["title_vecs"])

        def answer(row):
            tf.answer_one(feats, m["fit"], m["reason"], m["evec"], m["eligibility"], prompt_fields(row))
            return True

        return answer, {"device": "cpu", "model": "sklearn TfidfVectorizer + LogisticRegression", "revision": None}
    import torch

    if kind == "modernbert":
        from transformers import AutoTokenizer

        from baselines import modernbert as mb

        tok = AutoTokenizer.from_pretrained(mb.MODEL, revision=PINNED_REVISIONS[mb.MODEL])
        dev = torch.device("cuda")
        model = mb.build_model(None).to(dev)
        model.load_state_dict(torch.load(mb.CKPT, map_location=dev))

        def answer(row):
            item = mb.prepare(tok, [row], 2048, False)
            return mb.to_pred(mb.predict(model, item, tok.pad_token_id, dev)[0], item[0]["has_desc"])

        return answer, {"device": "cuda", "model": mb.MODEL, "revision": PINNED_REVISIONS[mb.MODEL]}

    from transformers import AutoTokenizer

    from eval.gen_preds import MAX_NEW_TOKENS, build_messages, load_model, select_shots
    from train.format import parse_label

    adapter, load_4bit, shots = None, False, []
    if kind == "lora":
        res = json.loads((REPO / "results" / f"train_{rest}.json").read_text())
        model_id, revision, adapter, load_4bit = res["model"], res["revision"], Path(res["adapter_dir"]).expanduser(), bool(res["args"].get("load_4bit"))
    else:  # shots:<model id>:<k>
        model_id, _, k = rest.rpartition(":")
        revision = PINNED_REVISIONS[model_id]
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    t = time.perf_counter()
    if kind == "shots":
        shots = select_shots(read_jsonl(TRAIN_PATH), int(k), lambda s: len(tok(s, add_special_tokens=False)["input_ids"]))
    shots_setup_s = time.perf_counter() - t  # prompt construction, outside the load/cold numbers (see child())
    model = load_model(model_id, revision, adapter, load_4bit)

    def answer(row):
        text = tok.apply_chat_template(build_messages(row, shots), add_generation_prompt=True, enable_thinking=False, tokenize=False)
        enc = tok([text], return_tensors="pt", add_special_tokens=False).to(0)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, pad_token_id=tok.pad_token_id)
        return parse_label(tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True), is_posting(row))

    return answer, {"device": "cuda", "model": model_id, "revision": revision, "adapter_dir": str(adapter) if adapter else None,
                    "adapter_merged": bool(adapter) and not load_4bit, "load_4bit": load_4bit, "shots": len(shots), "shots_setup_s": shots_setup_s}


def child(spec: str, warm: bool, n_rows: int) -> dict:
    t_proc = time.perf_counter()
    gold = load_gold()
    rows = [gold[i] for i in select_latency_rows(gold, n_rows)]
    gpu = not spec.startswith("tfidf_lr")
    if gpu:
        import torch  # noqa: F401  (import cost belongs to import_s)
        import transformers  # noqa: F401
    import_s = time.perf_counter() - t_proc
    t = time.perf_counter()
    answer, info = build_answerer(spec)
    if gpu:
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t - info.get("shots_setup_s", 0.0)

    def timed(row) -> tuple[float, object]:
        t = time.perf_counter()
        out = answer(row)
        if gpu:
            torch.cuda.synchronize()
        return (time.perf_counter() - t) * 1000, out

    first_ms, _ = timed(rows[0])
    out = {"spec": spec, "import_s": import_s, "load_s": load_s, "first_answer_ms": first_ms, "cold_start_s": load_s + first_ms / 1000, **info}
    if not warm:
        return out
    for row in rows[:WARMUP]:
        timed(row)
    results = [timed(row) for row in rows]
    ms = [r[0] for r in results]
    out["warm"] = percentiles(ms) | {"invalid_outputs": sum(r[1] is None for r in results),
                                      "by_kind": {k: percentiles([m for m, row in zip(ms, rows) if is_posting(row) == (k == "desc")]) for k in ("title", "desc")}}
    if gpu:
        out["peak_vram_allocated_gb"] = torch.cuda.max_memory_allocated() / 2**30  # includes weights
        out["peak_vram_reserved_gb"] = torch.cuda.max_memory_reserved() / 2**30
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


# ---- parent: orchestration only (no torch import, so it never holds the GPU) -------------------------------------------------------

def run_child(spec: str, rep: int, n_rows: int) -> dict:
    part = PARTS / f"{spec.replace('/', '_').replace(':', '_')}_{rep}.json"
    if part.exists():
        print(f"reuse {part.name}", flush=True)
        return json.loads(part.read_text())
    t = time.perf_counter()
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", spec, "--n-rows", str(n_rows)] + (["--warm"] if rep == 0 else [])
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, timeout=CHILD_TIMEOUT_S, check=True)
    res = json.loads(proc.stdout.strip().splitlines()[-1]) | {"process_wall_s": time.perf_counter() - t}
    PARTS.mkdir(parents=True, exist_ok=True)
    part.write_text(json.dumps(res))
    print(f"{spec} rep {rep}: cold_start_s={res['cold_start_s']:.2f}" + (f" warm p50={res['warm']['p50_ms']:.1f} p95={res['warm']['p95_ms']:.1f} ms" if rep == 0 else ""), flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=DEFAULT_SYSTEMS)
    ap.add_argument("--repeats", type=int, default=COLD_REPEATS)
    ap.add_argument("--n-rows", type=int, default=N_ROWS, help="smoke tests only; the real run uses 100")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--child", default=None, help="internal: run one system in this process, print one JSON line")
    ap.add_argument("--warm", action="store_true", help="internal: with --child, also run the warm measurement")
    args = ap.parse_args()
    if args.child:
        print(json.dumps(child(args.child, args.warm, args.n_rows)))
        return

    gold = load_gold()
    idx = select_latency_rows(gold, args.n_rows)
    systems = {}
    for spec in args.systems.split(","):
        runs = [run_child(spec, rep, args.n_rows) for rep in range(args.repeats)]
        cold = [r["cold_start_s"] for r in runs]
        systems[spec] = {
            **{k: v for k, v in runs[0].items() if k in ("device", "model", "revision", "adapter_dir", "adapter_merged", "load_4bit", "shots", "gpu")},
            "warm": runs[0]["warm"],
            "peak_vram_allocated_gb": runs[0].get("peak_vram_allocated_gb"), "peak_vram_reserved_gb": runs[0].get("peak_vram_reserved_gb"),
            "cold_start": {"median_s": float(np.median(cold)), "min_s": min(cold), "max_s": max(cold),
                           "definition": "load_s + first_answer_ms in a fresh process (model load, then first answer)",
                           "repeats": [{k: r[k] for k in ("import_s", "load_s", "first_answer_ms", "cold_start_s", "process_wall_s")} for r in runs]},
        }
    args.out.write_text(json.dumps({
        "harness": "HF transformers + PyTorch eager (sklearn for tfidf_lr), batch 1, greedy; not a serving stack (no vLLM/llama.cpp/continuous batching/KV reuse)",
        "timed_unit": "gold row -> parsed label: prompt build, tokenization, forward/generate, decode, parse; p_yes pass excluded; no result cache",
        "rows": {"n": len(idx), "seed": SEED, "n_posting": sum(is_posting(gold[i]) for i in idx), "n_title": sum(not is_posting(gold[i]) for i in idx),
                 "index_sha256": hashlib.sha256(json.dumps(idx).encode()).hexdigest(), "selection": "stratified by row kind to gold's mix, then shuffled; identical for every system"},
        "warmup_calls": WARMUP, "cold_repeats": args.repeats, "warm_measured_in": "first of the cold-repeat processes",
        "cold_start_caveat": "repeats 2 and 3 read weights from the OS page cache; repeat 1 may not",
        "versions": {p: metadata.version(p) for p in ("torch", "transformers", "peft", "bitsandbytes", "scikit-learn")},
        "systems": systems,
    }, indent=2) + "\n")
    for f in PARTS.glob("*.json"):
        f.unlink()
    print("wrote", args.out)


if __name__ == "__main__":
    main()

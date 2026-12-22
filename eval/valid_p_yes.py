"""p_yes on data/build/valid.jsonl (all rows) for the GPU systems, so eval/threshold.py can pick the operating threshold off gold.

    python eval/valid_p_yes.py --system modernbert
    python eval/valid_p_yes.py --system lora --run-name final-r32-lr0.0002 [--batch 4]
    (tfidf_lr: python baselines/tfidf_lr.py --export, CPU)

Writes results/preds/valid/<system>.jsonl ({"i", "p_yes"} per valid row, in order; git-ignored; the subdirectory keeps eval/run.py from
scoring it). p_yes is computed exactly as on gold: ModernBERT softmax of its fit head; LoRA = teacher-forced forward after '{"fit":"'
(eval.gen_preds.fit_p_yes) on the merged bf16 model. No generation, so the full valid set is used (no subsample). The LoRA run
resumes from results/preds/valid/<system>.partial.jsonl after a kill.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import VALID_PATH, VALID_PREDS_DIR, read_jsonl, write_valid_p_yes  # noqa: E402


def modernbert_p_yes(rows: list[dict]) -> list[float]:
    import torch
    from transformers import AutoTokenizer

    from baselines import modernbert as mb
    from train.format import FIT

    tok = AutoTokenizer.from_pretrained(mb.MODEL, revision=mb.PINNED_REVISIONS[mb.MODEL])
    items = mb.prepare(tok, rows, 2048, False)  # max_len as baselines/modernbert.py --predict-only default
    dev = torch.device("cuda")
    model = mb.build_model(None).to(dev)
    model.load_state_dict(torch.load(mb.CKPT, map_location=dev))
    return [p[0][FIT.index("yes")] for p in mb.predict(model, items, tok.pad_token_id, dev)]


def lora_p_yes(rows: list[dict], res: dict, system: str, batch: int) -> list[float]:
    from transformers import AutoTokenizer

    from eval.gen_preds import fit_p_yes, load_model

    tok = AutoTokenizer.from_pretrained(res["model"], revision=res["revision"], padding_side="left")
    model = load_model(res["model"], res["revision"], Path(res["adapter_dir"]).expanduser(), bool(res["args"].get("load_4bit")))
    texts = [tok.apply_chat_template(r["prompt"], add_generation_prompt=True, enable_thinking=False, tokenize=False) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(texts[i]))
    part = VALID_PREDS_DIR / f"{system}.partial.jsonl"
    VALID_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    done = {r["i"]: r["p_yes"] for r in read_jsonl(part)} if part.exists() else {}
    if done:
        print(f"resuming {system}: {len(done)}/{len(rows)} rows", flush=True)
    todo = [i for i in order if i not in done]
    t0 = time.perf_counter()
    with part.open("a", encoding="utf-8") as fh:
        for s in range(0, len(todo), batch):
            idx = todo[s:s + batch]
            for i, p in zip(idx, fit_p_yes(model, tok, [texts[i] for i in idx])):
                done[i] = p
                fh.write(json.dumps({"i": i, "p_yes": p}) + "\n")
            fh.flush()
            if (s // batch) % 100 == 0:
                print(f"{len(done)}/{len(rows)} rows, {time.perf_counter() - t0:.0f}s", flush=True)
    part.unlink()
    return [done[i] for i in range(len(rows))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=("modernbert", "lora"))
    ap.add_argument("--run-name", default=None, help="lora: train run (results/train_<run>.json)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N valid rows only (output is then NOT a complete valid file)")
    args = ap.parse_args()
    rows = read_jsonl(VALID_PATH)[:args.limit]
    if args.system == "modernbert":
        name, p = "modernbert", modernbert_p_yes(rows)
    else:
        res = json.loads((REPO / "results" / f"train_{args.run_name}.json").read_text())
        name = f"{res['model'].split('/')[-1].lower()}-lora-{args.run_name}"  # same system name as eval/gen_preds.py
        p = lora_p_yes(rows, res, name, args.batch)
    write_valid_p_yes(name, p)
    print(f"wrote results/preds/valid/{name}.jsonl ({len(p)} rows)")


if __name__ == "__main__":
    main()

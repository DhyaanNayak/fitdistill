"""Score the teacher (the silver labels: Claude Haiku with the labelling rubric) against gold, as one more system.

    python eval/teacher_vs_gold.py DATASET_DIR [--gold data/build/gold.jsonl] [--out results/teacher_vs_gold.json] [--boot 1000]

DATASET_DIR is the same dataset folder train/build_data.py reads (labels/silver.jsonl, labels/gold_fable.jsonl,
labels/gold_queue.jsonl, sources/). Each gold row is joined to the silver row of the same item and target with the join
build_data.py uses (index_items), walked in the order build_data.py writes gold.jsonl. Every joined row is checked
against gold.jsonl (same prompt, same gold label, same meta), so a different dataset or build fails loudly instead of
scoring a misaligned teacher.

Scoring is eval/metrics.score_system on the gold rows that have a silver label (the same group bootstrap, seed and
draw count as eval/run.py). Gold rows without a silver label are counted, not scored. Writes aggregates only: no row,
title, label or prediction leaves this script.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import GOLD_PATH, is_posting, read_jsonl  # noqa: E402
from eval.metrics import BOOTSTRAP_N, BOOTSTRAP_SEED, score_system  # noqa: E402
from train.build_data import index_items, load_postings, rows  # noqa: E402
from train.format import ELIGIBILITY, FIT, REASONS, prompt_messages  # noqa: E402

SYSTEM = "teacher-silver (claude-haiku, labelling rubric)"


def teacher_pred(silver: dict | None, posting: bool) -> dict | None:
    """A silver row as a prediction dict in the parse_label shape; None if it would not parse as a valid answer."""
    if silver is None:
        return None
    pred = {"fit": silver.get("fit"), "reason": silver.get("reason")}
    if pred["fit"] not in FIT or pred["reason"] not in REASONS:
        return None
    if posting:
        if silver.get("eligibility") not in ELIGIBILITY:
            return None
        pred |= {"eligibility": silver["eligibility"], "evidence": silver.get("evidence") or ""}
    return pred


def gold_order(items: dict[tuple, dict], postings: dict) -> list[tuple[tuple, str, dict | None]]:
    """(item key, target, posting or None) for every gold row, in the order build_data.py writes gold.jsonl."""
    out = []
    for k, it in sorted(items.items()):
        posting = postings.get((it["origin"], it.get("job_key"))) if it["kind"] == "desc" else None
        if it["kind"] == "desc" and posting is None:
            continue  # build_data.py skips these items entirely
        out.extend((k, target, posting) for target in sorted(it["gold"]))
    return out


def check_aligned(gold_rows: list[dict], items: dict[tuple, dict], order: list[tuple[tuple, str, dict | None]]) -> None:
    """Raise if the replayed join does not reproduce gold.jsonl row for row."""
    if len(order) != len(gold_rows):
        raise SystemExit(f"gold.jsonl has {len(gold_rows)} rows, the dataset join gives {len(order)}: different dataset or build")
    for n, ((k, target, posting), row) in enumerate(zip(order, gold_rows)):
        it, g = items[k], items[k]["gold"][target]
        loc = posting["location"] if posting else None
        desc = posting["description"] if posting else None
        elig = g["eligibility"] if it["kind"] == "desc" else None
        same = (
            row["prompt"] == prompt_messages(target, it["title"], loc, desc)
            and (row["gold"]["fit"], row["gold"]["reason"], row["gold"]["eligibility"]) == (g["fit"], g["reason"], elig)
            and (row["meta"]["target"], row["meta"]["kind"], row["meta"]["origin"]) == (target, it["kind"], it["origin"])
        )
        if not same:
            raise SystemExit(f"gold row {n} does not match the dataset join: different dataset or build")


def score_teacher(gold_rows: list[dict], preds: list[dict | None], has_silver: list[bool], n_boot: int = BOOTSTRAP_N) -> dict:
    """score_system on the rows with a silver label (gold_rows, preds, has_silver: parallel lists). Aggregates only."""
    idx = [i for i, h in enumerate(has_silver) if h]
    sub = [gold_rows[i] for i in idx]
    records = [{"i": j, "pred": preds[i], "p_yes": None, "latency_ms": None} for j, i in enumerate(idx)]
    missing = collections.Counter(gold_rows[i]["meta"]["kind"] for i, h in enumerate(has_silver) if not h)
    res = score_system(sub, records, n_boot)
    return {
        "system": SYSTEM,
        "gold_rows": len(gold_rows),
        "scored_rows": len(sub),
        "without_silver": {"total": sum(missing.values()), "by_kind": dict(sorted(missing.items()))},
        "bootstrap": {"n": n_boot, "seed": BOOTSTRAP_SEED, "unit": "meta.group"},
        **res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset_dir", type=Path)
    ap.add_argument("--gold", type=Path, default=GOLD_PATH)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "teacher_vs_gold.json")
    ap.add_argument("--boot", type=int, default=BOOTSTRAP_N)
    args = ap.parse_args()
    d = args.dataset_dir
    gold_rows = read_jsonl(args.gold)
    gold = rows(d / "labels/gold_fable.jsonl")
    queue = {(q["item_id"], q["target"]): q for q in rows(d / "labels/gold_queue.jsonl")}
    postings = load_postings(d)
    items, unresolved = index_items(rows(d / "labels/silver.jsonl"), gold, queue, postings, collections.Counter())
    if unresolved:
        raise SystemExit(f"{len(unresolved)} gold rows do not resolve to an item")
    order = gold_order(items, postings)
    check_aligned(gold_rows, items, order)
    silver = [items[k]["silver"].get(target) for k, target, _ in order]
    preds = [teacher_pred(s, is_posting(r)) for s, r in zip(silver, gold_rows)]
    out = score_teacher(gold_rows, preds, [s is not None for s in silver], args.boot)
    out["gold_sha256"] = hashlib.sha256(args.gold.read_bytes()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    p, ci = out["point"], out["ci95"]
    for m in ("ai_fit_f1", "gtm_fit_f1", "elig_macro_f1"):
        print(f"{m}: {p[m]:.3f} [{ci[m][0]:.3f}, {ci[m][1]:.3f}]")
    print(f"scored {out['scored_rows']} of {out['gold_rows']}; without silver {out['without_silver']}")


if __name__ == "__main__":
    main()

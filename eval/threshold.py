"""Operating threshold chosen on valid, applied to gold (replaces the optimistic gold-selected threshold in the calibration table).

    python eval/threshold.py [--systems tfidf_lr,modernbert,qwen3-1.7b-lora-final-r32-lr0.0002] [--boot 1000]

Per system and target: the highest p_yes threshold with recall >= 0.95 on valid (eval.metrics.operating_point, predict yes iff
p >= t), then precision and recall of that fixed threshold on gold, with 95% group-bootstrap CIs (resampling meta.group units,
same seed/N as eval/metrics.py). Inputs: results/preds/valid/<system>.jsonl (valid p_yes; eval/valid_p_yes.py or
baselines/tfidf_lr.py --export) and results/preds/<system>.jsonl (gold p_yes). Output: results/threshold_valid.json, aggregates only.

Caveats written into the output: valid labels are silver (Haiku), gold labels come from a Claude model; the CIs hold the valid-chosen
threshold fixed (they do not include its selection variance, which is large when valid has few positives); valid was also used to
tune/early-stop/select the systems themselves, so it is not fully independent of them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import TARGETS, VALID_PATH, load_gold, read_jsonl, read_preds, read_valid_p_yes  # noqa: E402
from eval.metrics import BOOTSTRAP_N, BOOTSTRAP_SEED, RECALL_TARGET, operating_point  # noqa: E402
from train.val_f1 import gold_label  # noqa: E402

DEFAULT_SYSTEMS = ("tfidf_lr", "modernbert", "qwen3-1.7b-lora-final-r32-lr0.0002")


def counts_at(gold_yes: np.ndarray, p: np.ndarray, threshold: float) -> np.ndarray:
    """Per-row [true positive, predicted yes, gold yes] as an (n, 3) int array for the rule p >= threshold."""
    pred = p >= threshold
    return np.stack([pred & gold_yes, pred, gold_yes], axis=1).astype(int)


def precision_recall(total: np.ndarray) -> tuple[float | None, float | None]:
    """(precision, recall) from summed [tp, predicted, positives]; None where the denominator is 0."""
    tp, pred, pos = total
    return (float(tp / pred) if pred else None, float(tp / pos) if pos else None)


def bootstrap_precision_recall(counts: np.ndarray, groups: list[str], n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    """95% percentile CIs resampling group units. counts: (rows, 3) from counts_at. Draws with an undefined ratio are dropped and counted."""
    ids = sorted(set(groups))
    pos = {g: k for k, g in enumerate(ids)}
    per_group = np.zeros((len(ids), 3), dtype=int)
    np.add.at(per_group, [pos[g] for g in groups], counts)
    rng = np.random.RandomState(seed)
    draws = np.array([precision_recall(per_group[rng.randint(0, len(ids), len(ids))].sum(axis=0)) for _ in range(n)], dtype=float)
    out = {}
    for k, name in enumerate(("precision", "recall")):
        ok = draws[~np.isnan(draws[:, k]), k]
        out[name] = [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))] if len(ok) else None
        out[f"{name}_undefined_draws"] = int(n - len(ok))
    return out


def evaluate_target(valid_yes: list[bool], valid_p: list[float], gold_yes: list[bool], gold_p: list[float], gold_groups: list[str], n_boot: int) -> dict:
    op = operating_point(valid_yes, valid_p)
    if op["threshold"] is None:
        return {"threshold": None, "valid": op, "gold": None}
    t = op["threshold"]
    c = counts_at(np.asarray(gold_yes), np.asarray(gold_p), t)
    precision, recall = precision_recall(c.sum(axis=0))
    return {
        "threshold": t,
        "valid": {"precision": op["precision"], "recall": op["recall"], "positives": op["positives"]},
        "gold": {"precision": precision, "recall": recall, "predicted_yes": int(c[:, 1].sum()), "true_positives": int(c[:, 0].sum()),
                 "positives": int(c[:, 2].sum()), "ci95": bootstrap_precision_recall(c, gold_groups, n_boot)},
        "gold_selected_for_comparison": operating_point(gold_yes, gold_p),  # the old, optimistic way: threshold picked on gold itself
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(DEFAULT_SYSTEMS))
    ap.add_argument("--boot", type=int, default=BOOTSTRAP_N)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "threshold_valid.json")
    args = ap.parse_args()

    valid, gold = read_jsonl(VALID_PATH), load_gold()
    v_target = [r["meta"]["target"] for r in valid]
    v_yes = [gold_label(r)["fit"] == "yes" for r in valid]
    g_target = [r["meta"]["target"] for r in gold]
    g_yes = [r["gold"]["fit"] == "yes" for r in gold]
    g_group = [r["meta"]["group"] for r in gold]
    silver = all("silver_confidence" in r["meta"] for r in valid)
    result: dict = {
        "recall_target": RECALL_TARGET,
        "bootstrap": {"n": args.boot, "seed": BOOTSTRAP_SEED, "unit": "meta.group, threshold held fixed"},
        "valid": {"file": "data/build/valid.jsonl", "rows": len(valid), "label_source": "silver (Claude Haiku)" if silver else "unknown",
                  "positives": {t: sum(y for y, g in zip(v_yes, v_target) if g == t) for t in TARGETS}},
        "gold": {"rows": len(gold), "label_source": "gold (Claude-model labels)", "positives": {t: sum(y for y, g in zip(g_yes, g_target) if g == t) for t in TARGETS}},
        "notes": [
            "Threshold = highest p_yes with recall >= 0.95 on valid per target (predict yes iff p >= t), applied unchanged to gold.",
            "Valid labels are silver (Haiku); gold labels are a Claude model's. Both share a model family, so agreement may flatter the result.",
            "With few valid positives the 0.95 recall target forces recall 1.0 on valid (n positives x 0.95 rounds up to all of them), so the threshold sits at the lowest-scoring valid positive and is noisy.",
            "Bootstrap CIs resample gold groups with the threshold fixed; they exclude the variance of choosing the threshold on valid.",
            "Valid also tuned tfidf_lr (C), early-stopped modernbert and selected the LoRA hyperparameters, so it is not independent of the systems.",
        ],
        "systems": {},
    }
    for s in args.systems.split(","):
        vp = read_valid_p_yes(s)
        gp = [0.0 if r["p_yes"] is None else r["p_yes"] for r in read_preds(s)]  # as eval/metrics.py: invalid output never retrieved
        assert len(vp) == len(valid) and len(gp) == len(gold), s
        result["systems"][s] = {}
        for t in TARGETS:
            vi, gi = [i for i, x in enumerate(v_target) if x == t], [i for i, x in enumerate(g_target) if x == t]
            result["systems"][s][t] = evaluate_target([v_yes[i] for i in vi], [vp[i] for i in vi], [g_yes[i] for i in gi], [gp[i] for i in gi],
                                                      [g_group[i] for i in gi], args.boot)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    for s, per in result["systems"].items():
        for t, r in per.items():
            g = r["gold"]
            print(f"{s:40s} {t:13s} t={r['threshold']:.4g} valid P/R={r['valid']['precision']:.3f}/{r['valid']['recall']:.3f} "
                  f"gold P/R={g['precision']:.3f}/{g['recall']:.3f} ci_P={g['ci95']['precision']} ci_R={g['ci95']['recall']}")


if __name__ == "__main__":
    main()

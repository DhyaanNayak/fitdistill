"""Scoring of prediction files against the gold set . Pure functions, no I/O.

Reuses prf/macro_f1 from train/val_f1.py (same definitions as the training-time validation). Conventions:
- invalid output (pred None) is a miss in every metric; a pred without the needed key counts as None for that key.
- fit P/R/F1 are for class "yes", per target. Reason macro-F1 over all rows; eligibility metrics over posting rows only.
- p_yes None is treated as 0.0 (rows with invalid output are never retrieved at any threshold).
- apply = fit yes AND eligibility != not_eligible, scored on posting rows.
- slices: origin, kind, and lang=non_en (title tagged by eval/lang.py; rows need the gold "prompt" field).
"""

from __future__ import annotations

import numpy as np

from eval.common import TARGETS, has_elig_gold, prompt_fields
from eval.lang import is_non_english_title
from train.format import ELIGIBILITY, REASONS
from train.val_f1 import macro_f1, prf

ELIGIBLE_CLASSES = ("uk_sponsorship", "remote_global", "intl_sponsor_or_relocation")
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 13
RECALL_TARGET = 0.95
ECE_BINS = 10
# Metrics that get bootstrap CIs (flat names produced by headline()).
CI_METRICS = (
    "ai_fit_precision", "ai_fit_recall", "ai_fit_f1", "gtm_fit_precision", "gtm_fit_recall", "gtm_fit_f1",
    "reason_macro_f1", "elig_macro_f1", "not_eligible_recall", "eligible_precision", "apply_precision", "apply_recall",
)


def _get(pred: dict | None, key: str) -> str | None:
    return pred.get(key) if pred else None


def headline(rows: list[dict], preds: list[dict | None], idx: list[int]) -> dict:
    """Flat point metrics over the rows at idx (rows, preds: parallel lists; preds are the parsed label dicts)."""
    sel = [(rows[i], preds[i]) for i in idx]
    out: dict = {"rows": len(sel), "invalid_rate": sum(p is None for _, p in sel) / len(sel) if sel else 0.0}
    for t, name in zip(TARGETS, ("ai", "gtm")):
        s = prf([(r["gold"]["fit"], _get(p, "fit")) for r, p in sel if r["meta"]["target"] == t], "yes")
        out |= {f"{name}_fit_precision": s["precision"], f"{name}_fit_recall": s["recall"], f"{name}_fit_f1": s["f1"], f"{name}_fit_rows": s["support"]}
    out["reason_macro_f1"] = macro_f1([(r["gold"]["reason"], _get(p, "reason")) for r, p in sel], REASONS)
    post = [(r, p) for r, p in sel if has_elig_gold(r)]
    pairs = [(r["gold"]["eligibility"], _get(p, "eligibility")) for r, p in post]
    out["posting_rows"] = len(post)
    out["elig_macro_f1"] = macro_f1(pairs, ELIGIBILITY)
    out["not_eligible_recall"] = prf(pairs, "not_eligible")["recall"]
    # micro precision over the three eligible classes: of predicted-eligible rows, share with the same gold class
    pred_elig = [(g, q) for g, q in pairs if q in ELIGIBLE_CLASSES]
    out["eligible_precision"] = sum(g == q for g, q in pred_elig) / len(pred_elig) if pred_elig else 0.0
    out["unknown_rate"] = sum(q == "unknown" for _, q in pairs) / len(pairs) if pairs else 0.0
    apply_pairs = [
        ("apply" if r["gold"]["fit"] == "yes" and r["gold"]["eligibility"] != "not_eligible" else "skip",
         "apply" if _get(p, "fit") == "yes" and _get(p, "eligibility") not in (None, "not_eligible") else "skip")
        for r, p in post
    ]
    a = prf(apply_pairs, "apply")
    out |= {"apply_precision": a["precision"], "apply_recall": a["recall"]}
    return out


def eligibility_by_class(rows: list[dict], preds: list[dict | None]) -> dict:
    pairs = [(r["gold"]["eligibility"], _get(p, "eligibility")) for r, p in zip(rows, preds) if has_elig_gold(r)]
    return {c: prf(pairs, c) for c in ELIGIBILITY}


def operating_point(gold_yes: list[bool], p_yes: list[float], recall_target: float = RECALL_TARGET) -> dict:
    """Highest threshold t (predict yes iff p >= t) with recall >= target; precision/recall/threshold there."""
    pos = sum(gold_yes)
    if not pos:
        return {"threshold": None, "precision": None, "recall": None, "positives": 0}
    order = np.argsort(-np.asarray(p_yes), kind="stable")
    p_sorted = np.asarray(p_yes)[order]
    tp = np.cumsum(np.asarray(gold_yes)[order])
    n_pred = np.arange(1, len(p_sorted) + 1)
    # cut after each distinct score value only
    last_of_run = np.append(p_sorted[1:] != p_sorted[:-1], True)
    ok = last_of_run & (tp / pos >= recall_target)
    k = int(np.argmax(ok))
    return {"threshold": float(p_sorted[k]), "precision": float(tp[k] / n_pred[k]), "recall": float(tp[k] / pos), "positives": pos}


def calibration(gold_yes: list[bool], p_yes: list[float], bins: int = ECE_BINS) -> dict:
    p = np.asarray(p_yes, dtype=float)
    y = np.asarray(gold_yes, dtype=float)
    b = np.minimum((p * bins).astype(int), bins - 1)
    rel, ece = [], 0.0
    for k in range(bins):
        m = b == k
        n = int(m.sum())
        conf, acc = (float(p[m].mean()), float(y[m].mean())) if n else (None, None)
        rel.append({"bin": k, "lo": k / bins, "hi": (k + 1) / bins, "n": n, "mean_p_yes": conf, "frac_yes": acc})
        if n:
            ece += n / len(p) * abs(conf - acc)
    return {"ece": float(ece), "bins": rel}


def calibration_block(rows: list[dict], p_yes: list[float | None]) -> dict:
    """Per-target operating point at recall >= 0.95 plus pooled ECE/reliability. Needs p_yes on every row."""
    p = [0.0 if v is None else v for v in p_yes]
    gy = [r["gold"]["fit"] == "yes" for r in rows]
    out = {"operating_point": {}, "calibration": calibration(gy, p)}
    for t in TARGETS:
        ix = [i for i, r in enumerate(rows) if r["meta"]["target"] == t]
        out["operating_point"][t] = operating_point([gy[i] for i in ix], [p[i] for i in ix])
    return out


def group_draws(rows: list[dict], n: int, seed: int):
    """Yield row indices for whole groups sampled with replacement."""
    if not rows or n < 1:
        raise ValueError("Bootstrap requires data and at least one draw")
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault(r["meta"]["group"], []).append(i)
    members = list(groups.values())
    rng = np.random.RandomState(seed)
    for _ in range(n):
        pick = rng.randint(0, len(members), len(members))
        yield [i for g in pick for i in members[g]]


def group_bootstrap_cis(rows: list[dict], preds: list[dict | None], n: int = BOOTSTRAP_N, seed: int = BOOTSTRAP_SEED) -> dict:
    """95% percentile CIs for CI_METRICS, resampling meta.group units with replacement."""
    draws: dict[str, list[float]] = {m: [] for m in CI_METRICS}
    for idx in group_draws(rows, n, seed):
        h = headline(rows, preds, idx)
        for m in CI_METRICS:
            draws[m].append(h[m])
    return {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in draws.items()}


def slices(rows: list[dict], preds: list[dict | None]) -> dict:
    out: dict = {}
    for key in ("origin", "kind"):
        for val in sorted({r["meta"][key] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["meta"][key] == val]
            out[f"{key}={val}"] = headline(rows, preds, idx)
    non_en = [i for i, r in enumerate(rows) if is_non_english_title(prompt_fields(r)["title"])]
    out["lang=non_en"] = headline(rows, preds, non_en)
    return out


def score_system(rows: list[dict], records: list[dict], n_boot: int = BOOTSTRAP_N) -> dict:
    """Full evaluation of one prediction file (records: its parsed lines)."""
    assert len(rows) == len(records) and all(r["i"] == i for i, r in enumerate(records))
    preds = [r["pred"] for r in records]
    out = {"point": headline(rows, preds, list(range(len(rows))))}
    # fit-only systems (the R rule) put no "eligibility" key in any pred; their eligibility metrics are not meaningful
    out["predicts_eligibility"] = any(p is not None and "eligibility" in p for p in preds)
    out["eligibility_by_class"] = eligibility_by_class(rows, preds)
    out["ci95"] = group_bootstrap_cis(rows, preds, n_boot)
    out["slices"] = slices(rows, preds)
    lat = [r["latency_ms"] for r in records if r.get("latency_ms") is not None]
    out["latency_ms"] = {"n": len(lat), "p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))} if lat else None
    if all(r.get("p_yes") is not None or r["pred"] is None for r in records) and any(r.get("p_yes") is not None for r in records):
        out |= calibration_block(rows, [r.get("p_yes") for r in records])
    return out

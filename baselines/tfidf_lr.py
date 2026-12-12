"""System 1: TF-IDF + logistic regression ("do you even need an LLM" floor). CPU only.

    python baselines/tfidf_lr.py            # trains on train.jsonl, tunes C on valid.jsonl, writes results/preds/tfidf_lr.*
    python baselines/tfidf_lr.py --export   # same training (deterministic), but writes NO gold predictions: saves the fitted models to
                                            # outputs/tfidf_lr/models.joblib (latency harness) and p_yes on valid to results/preds/valid/tfidf_lr.jsonl;
                                            # prints the max |p_yes| difference to the published gold predictions as a determinism check

Three classifiers: fit (title only; target enters as target-specific copies of the features plus the shared ones, so the
model can learn "AI-ish word -> yes for AI, no for GTM"), reason (same features), eligibility (desc rows only:
title + location + description, deduplicated across the two targets). C (and class weighting for fit) is tuned on valid.
Fit is yes iff p_yes >= 0.5. Eligibility is predicted for every desc row; the evidence quote is always "".
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import TARGETS, TRAIN_PATH, VALID_PATH, load_gold, prompt_fields, read_jsonl, read_preds, write_preds, write_valid_p_yes  # noqa: E402
from train.val_f1 import gold_label, macro_f1, prf  # noqa: E402

C_GRID = (0.3, 1.0, 3.0, 10.0, 30.0)
SYSTEM = "tfidf_lr"
MODELS_PATH = REPO / "outputs" / SYSTEM / "models.joblib"


def fields(row: dict) -> dict:
    return prompt_fields(row)


def fit_text(f: dict) -> str:
    return f["title"]


def elig_text(f: dict) -> str:
    return f"{f['title']}\n{f['location']}\n{f['description']}"


def target_interact(x: sp.csr_matrix, targets: list[str]) -> sp.csr_matrix:
    """[shared | AI-only | GTM-only] copies of x."""
    cols = [x] + [sp.diags(np.array([t == tgt for t in targets], dtype=float)) @ x for tgt in TARGETS]
    return sp.hstack(cols, format="csr")


def title_vecs() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    return (
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(lowercase=True, analyzer="char_wb", ngram_range=(2, 4), min_df=3, sublinear_tf=True),
    )


class TitleFeatures:
    def __init__(self, texts: list[str], targets: list[str]):
        self.vecs = title_vecs()
        for v in self.vecs:
            v.fit(texts)

    @classmethod
    def from_vecs(cls, vecs: tuple[TfidfVectorizer, TfidfVectorizer]) -> "TitleFeatures":
        obj = cls.__new__(cls)
        obj.vecs = vecs
        return obj

    def __call__(self, texts: list[str], targets: list[str]) -> sp.csr_matrix:
        return target_interact(sp.hstack([v.transform(texts) for v in self.vecs], format="csr"), targets)


def answer_one(feats: "TitleFeatures", fit_clf, reason_clf, evec, elig_clf, f: dict) -> None:
    """One row end to end (features + all classifiers), the unit timed as batch-1 latency."""
    x = feats([fit_text(f)], [f["target"]])
    fit_clf.predict_proba(x), reason_clf.predict(x)
    if f["description"] is not None:
        elig_clf.predict(evec.transform([elig_text(f)]))


def lr(c: float, weight: str | None) -> LogisticRegression:
    return LogisticRegression(C=c, class_weight=weight, max_iter=500)


def tune(make_xy, score_fn, grid) -> tuple[object, dict]:
    """Fit one classifier per grid point on train, keep the best on valid. make_xy(): (Xtr, ytr, Xva, yva)."""
    xtr, ytr, xva, yva = make_xy()
    best = None
    for params in grid:
        clf = lr(*params).fit(xtr, ytr)
        s = score_fn(clf, xva, yva)
        print(f"  C={params[0]} weight={params[1]} valid={s:.4f}", flush=True)
        if best is None or s > best[0]:
            best = (s, params, clf)
    return best[2], {"C": best[1][0], "class_weight": best[1][1], "valid_score": best[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", action="store_true", help="save fitted models + valid p_yes; do not write gold predictions")
    args = ap.parse_args()
    t0 = time.perf_counter()
    train, valid = read_jsonl(TRAIN_PATH), read_jsonl(VALID_PATH)
    gold = load_gold()
    ftr, fva, fgo = [[fields(r) for r in rs] for rs in (train, valid, gold)]
    ltr, lva = [[gold_label(r) for r in rs] for rs in (train, valid)]
    ttr, tva, tgo = [[f["target"] for f in fs] for fs in (ftr, fva, fgo)]
    tuned: dict = {}

    # fit + reason share the title features
    feats = TitleFeatures([fit_text(f) for f in ftr], ttr)
    xtr = feats([fit_text(f) for f in ftr], ttr)
    xva = feats([fit_text(f) for f in fva], tva)
    xgo = feats([fit_text(f) for f in fgo], tgo)

    def fit_score(clf, x, y):
        pred = np.where(clf.predict_proba(x)[:, list(clf.classes_).index("yes")] >= 0.5, "yes", "no")
        return float(np.mean([prf([(g, p) for g, p, t in zip(y, pred, tva) if t == tg], "yes")["f1"] for tg in TARGETS]))

    print("fit", flush=True)
    fit_clf, tuned["fit"] = tune(lambda: (xtr, [g["fit"] for g in ltr], xva, [g["fit"] for g in lva]), fit_score,
                                 [(c, w) for c in C_GRID for w in (None, "balanced")])
    from train.format import ELIGIBILITY, REASONS

    print("reason", flush=True)
    reason_clf, tuned["reason"] = tune(
        lambda: (xtr, [g["reason"] for g in ltr], xva, [g["reason"] for g in lva]),
        lambda clf, x, y: macro_f1(list(zip(y, clf.predict(x))), REASONS), [(c, "balanced") for c in C_GRID])

    # eligibility: desc rows with a label, deduplicated by text (both targets share the description)
    def elig_rows(rows, fs, labels):
        seen, out = set(), []
        for r, f, g in zip(rows, fs, labels):
            if "eligibility" in g and (k := elig_text(f)) not in seen:
                seen.add(k)
                out.append((k, g["eligibility"]))
        return out

    etr, eva = elig_rows(train, ftr, ltr), elig_rows(valid, fva, lva)
    print(f"eligibility train/valid unique postings: {len(etr)}/{len(eva)}", flush=True)
    evec = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True, dtype=np.float32)
    ex_tr = evec.fit_transform([t for t, _ in etr])
    ex_va = evec.transform([t for t, _ in eva])
    print("eligibility", flush=True)
    elig_clf, tuned["eligibility"] = tune(
        lambda: (ex_tr, [y for _, y in etr], ex_va, [y for _, y in eva]),
        lambda clf, x, y: macro_f1(list(zip(y, clf.predict(x))), ELIGIBILITY), [(c, "balanced") for c in C_GRID])
    train_secs = time.perf_counter() - t0

    if args.export:
        yes = list(fit_clf.classes_).index("yes")
        MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"title_vecs": feats.vecs, "fit": fit_clf, "reason": reason_clf, "evec": evec, "eligibility": elig_clf}, MODELS_PATH)
        write_valid_p_yes(SYSTEM, fit_clf.predict_proba(xva)[:, yes].tolist())
        published = [r["p_yes"] for r in read_preds(SYSTEM)]
        print(f"export done: {MODELS_PATH}; max |p_yes - published gold p_yes| = {np.abs(fit_clf.predict_proba(xgo)[:, yes] - np.array(published)).max():.3e}")
        return

    # predictions: batch for the file, plus a batch-1 timing (features + all classifiers) per row as latency
    p_yes = fit_clf.predict_proba(xgo)[:, list(fit_clf.classes_).index("yes")]
    reasons = reason_clf.predict(xgo)
    desc_idx = [i for i, f in enumerate(fgo) if f["description"] is not None]
    elig_pred = dict(zip(desc_idx, elig_clf.predict(evec.transform([elig_text(fgo[i]) for i in desc_idx]))))
    preds = []
    for i in range(len(gold)):
        pred = {"fit": "yes" if p_yes[i] >= 0.5 else "no", "reason": str(reasons[i])}
        if i in elig_pred:
            pred |= {"eligibility": str(elig_pred[i]), "evidence": ""}
        preds.append({"i": i, "pred": pred, "p_yes": float(p_yes[i]), "latency_ms": None})
    for i in range(len(gold)):
        t0 = time.perf_counter()
        answer_one(feats, fit_clf, reason_clf, evec, elig_clf, fgo[i])
        preds[i]["latency_ms"] = (time.perf_counter() - t0) * 1000
    write_preds(SYSTEM, preds, {
        "system": SYSTEM, "model": "sklearn TfidfVectorizer + LogisticRegression", "revision": None,
        "settings": {"tuned_on_valid": tuned, "fit_threshold": 0.5, "c_grid": list(C_GRID), "train_rows": len(train), "valid_rows": len(valid)},
        "timings": {"train_and_tune_seconds": train_secs, "latency": "batch 1, CPU, features + all classifiers, every gold row"},
        "cost_usd": 0.0,
    })
    print(json.dumps(tuned, indent=2))


if __name__ == "__main__":
    main()

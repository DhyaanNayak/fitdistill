"""Run with python -m demo.run. Fixed hyperparameters, no private data or files written."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from baselines.tfidf_lr import TitleFeatures, lr
from demo.postings import Posting, postings
from eval.common import TARGETS
from train.format import ELIGIBILITY
from train.val_f1 import macro_f1, prf


def evaluate(train: list[Posting], test: list[Posting]) -> dict[str, float]:
    # Train once on both targets, using the same target-specific features as the baseline.
    titles = [p.title for target in TARGETS for p in train]
    targets = [target for target in TARGETS for p in train]
    features = TitleFeatures(titles, targets)
    labels = ["yes" if p.role == t else "no" for t in TARGETS for p in train]
    fit = lr(1.0, "balanced").fit(features(titles, targets), labels)
    scores = {}
    for target in TARGETS:
        x = features([p.title for p in test], [target] * len(test))
        predictions = np.where(fit.predict_proba(x)[:, list(fit.classes_).index("yes")] >= 0.5, "yes", "no")
        pairs = [("yes" if p.role == target else "no", guess) for p, guess in zip(test, predictions, strict=True)]
        scores[f"{target} fit F1"] = prf(pairs, "yes")["f1"]

    # Eligibility is independent of the target role. Count each posting once.
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True, dtype=np.float32)
    x_train = vec.fit_transform([f"{p.title}\n{p.description}" for p in train])
    eligibility = lr(1.0, None).fit(x_train, [p.eligibility for p in train])
    guesses = eligibility.predict(vec.transform([f"{p.title}\n{p.description}" for p in test]))
    pairs = [(p.eligibility, guess) for p, guess in zip(test, guesses, strict=True)]
    scores["Eligibility macro-F1"] = macro_f1(pairs, ELIGIBILITY)
    return scores


def main() -> None:
    train, test = postings()
    print(f"Synthetic demo only ({len(train)} train, {len(test)} test). Scores do not estimate real-world performance.\n")
    print("| Metric | TF-IDF + logistic regression |")
    print("|---|---:|")
    for metric, value in evaluate(train, test).items():
        print(f"| {metric} | {value:.3f} |")


if __name__ == "__main__":
    main()

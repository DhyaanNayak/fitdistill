"""Compare two prediction files using the same resampled groups for both systems."""

import argparse
import json

import numpy as np

from eval.common import load_gold, read_preds
from eval.metrics import BOOTSTRAP_N, BOOTSTRAP_SEED, group_draws, headline


def compare(rows, left, right, n=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    for records in (left, right):
        if len(records) != len(rows) or any(r["i"] != i for i, r in enumerate(records)):
            raise ValueError("Predictions must match the number and order of reference rows")
    systems = [[r["pred"] for r in records] for records in (left, right)]
    metrics = ["ai_fit_f1", "gtm_fit_f1"]
    if any(r["gold"].get("eligibility") is not None for r in rows) and all(
        any(p and "eligibility" in p for p in preds) for preds in systems
    ):
        metrics.append("elig_macro_f1")

    def difference(indices):
        a, b = (headline(rows, preds, indices) for preds in systems)
        return [a[key] - b[key] for key in metrics]

    draws = [difference(idx) for idx in group_draws(rows, n, seed)]
    intervals = np.percentile(draws, [2.5, 97.5], axis=0).T
    point = difference(list(range(len(rows))))
    return {key: {"delta": value, "ci95": ci.tolist()}
            for key, value, ci in zip(metrics, point, intervals, strict=True)}


def main():
    parser = argparse.ArgumentParser(description="Paired group bootstrap, left minus right")
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--boot", type=int, default=BOOTSTRAP_N)
    args = parser.parse_args()
    results = compare(load_gold(), read_preds(args.left), read_preds(args.right), args.boot)
    print(json.dumps({"left": args.left, "right": args.right, "draws": args.boot,
                      "left_minus_right": results}, indent=2))


if __name__ == "__main__":
    main()

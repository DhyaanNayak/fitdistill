"""Audit retained training titles against the reference set, emitting aggregates only."""

import argparse
import json

from eval.common import TARGETS, TRAIN_PATH, load_gold, read_jsonl, read_preds
from train.build_data import title_overlap
from train.val_f1 import prf


def fit_scores(gold, records, indices):
    if len(records) != len(gold) or any(r["i"] != i for i, r in enumerate(records)):
        raise ValueError("Predictions must match reference row count and order")
    scores = {}
    for target in TARGETS:
        pairs = [(gold[i]["gold"]["fit"], (records[i]["pred"] or {}).get("fit"))
                 for i in indices if gold[i]["meta"]["target"] == target]
        result = prf(pairs, "yes")
        scores[target] = {"rows": len(pairs), "positives": result["support"],
                          "f1": result["f1"] if result["support"] else None}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("systems", nargs="*", help="Prediction names without .jsonl")
    args = parser.parse_args()
    gold = load_gold()
    counts, unseen = title_overlap(read_jsonl(TRAIN_PATH), gold)
    results = {}
    for name in args.systems:
        records = read_preds(name)
        results[name] = {"all": fit_scores(gold, records, range(len(gold))),
                         "unseen": fit_scores(gold, records, unseen)}
    print(json.dumps({"title_overlap": counts, "fit": results}, indent=2))


if __name__ == "__main__":
    main()

"""Dump misclassified gold rows per system to results/preds/errors_<system>.jsonl (git-ignored, private).

    python eval/errors.py [--systems a,b]

One line per error: fit errors (pred fit != gold fit, or invalid output) and eligibility errors (posting rows with a
gold eligibility label). Lines carry the title, location, a description excerpt and the evidence quotes, so the files
stay under results/preds/ and never get committed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PREDS_DIR, has_elig_gold, load_gold, prompt_fields, read_preds  # noqa: E402

SYSTEMS = ("modernbert", "qwen3-1.7b-lora-final-r32-lr0.0002")
DESC_CHARS = 1500


def error_rows(rows: list[dict], records: list[dict]) -> list[dict]:
    out = []
    for r, rec in zip(rows, records):
        pred = rec["pred"] or {}
        kinds = []
        if pred.get("fit") != r["gold"]["fit"]:
            kinds.append("fit")
        if has_elig_gold(r) and pred.get("eligibility") != r["gold"]["eligibility"]:
            kinds.append("eligibility")
        if not kinds:
            continue
        f = prompt_fields(r)
        out.append({
            "i": rec["i"], "error": kinds, "target": r["meta"]["target"], "origin": r["meta"]["origin"], "kind": r["meta"]["kind"],
            "title": f["title"], "location": f["location"], "description": (f["description"] or "")[:DESC_CHARS],
            "gold": r["gold"], "pred": rec["pred"], "p_yes": rec["p_yes"],
        })
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    args = ap.parse_args()
    rows = load_gold()
    for s in args.systems.split(","):
        errs = error_rows(rows, read_preds(s))
        path = PREDS_DIR / f"errors_{s}.jsonl"
        path.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in errs), encoding="utf-8")
        print(s, len(errs), "errors ->", path)


if __name__ == "__main__":
    main()

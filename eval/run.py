"""Score every results/preds/*.jsonl (or the listed systems) against gold.

    python eval/run.py [--systems a,b] [--boot 1000] [--out-dir DIR]

Writes eval_summary.json and eval_table.md to results/ (or --out-dir; --systems merges into an existing summary there).
Counts and metrics only, no data rows.
"""

from __future__ import annotations

import argparse
import json
import sys

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import PREDS_DIR, load_gold, read_preds  # noqa: E402
from eval.metrics import BOOTSTRAP_N, score_system  # noqa: E402


def _ci(res: dict, m: str) -> str:
    lo, hi = res["ci95"][m]
    return f"{res['point'][m]:.3f} [{lo:.3f}, {hi:.3f}]"


def table(summary: dict) -> str:
    head = ["system", "AI-fit F1 [CI]", "GTM-fit F1 [CI]", "elig macro-F1 [CI]", "not_eligible recall", "invalid rate", "p50 latency ms"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, res in summary.items():
        p = res["point"]
        lat = f"{res['latency_ms']['p50']:.1f}" if res["latency_ms"] else "n/a"
        has_elig = res.get("predicts_eligibility", True)  # summaries written before the flag existed: all predicted it
        elig = _ci(res, "elig_macro_f1") if has_elig else "n/a"
        ne_recall = f"{p['not_eligible_recall']:.3f}" if has_elig else "n/a"
        lines.append(
            f"| {name} | {_ci(res, 'ai_fit_f1')} | {_ci(res, 'gtm_fit_f1')} | {elig} | "
            f"{ne_recall} | {p['invalid_rate']:.3f} | {lat} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=None, help="comma-separated; default: every results/preds/*.jsonl")
    ap.add_argument("--boot", type=int, default=BOOTSTRAP_N)
    ap.add_argument("--out-dir", type=Path, default=REPO / "results")
    args = ap.parse_args()
    systems = args.systems.split(",") if args.systems else sorted(
        p.stem for p in PREDS_DIR.glob("*.jsonl") if not p.stem.endswith(".raw") and not p.stem.startswith("errors_")
    )  # raw generations and error dumps live beside the prediction files
    rows = load_gold()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_json = args.out_dir / "eval_summary.json"
    summary = json.loads(out_json.read_text()) if args.systems and out_json.exists() else {}
    for s in systems:
        summary[s] = score_system(rows, read_preds(s), args.boot)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    md = table(summary)
    (args.out_dir / "eval_table.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()

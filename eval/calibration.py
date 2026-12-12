"""Reliability diagrams (10 bins) per target and pooled, for the three headline systems.

    python eval/calibration.py [--systems a,b] [--out-dir results/plots]

One PNG per system: three columns (AI Engineer, GTM Engineer, pooled), reliability curve on top and a log-scale
per-bin row count underneath (most rows sit in the lowest bin). Binning and ECE come from
eval.metrics.calibration, so the ECE printed on each panel matches REPORT.md for the pooled panel. Aggregates only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import TARGETS, load_gold, read_preds  # noqa: E402
from eval.metrics import ECE_BINS, calibration  # noqa: E402

SYSTEMS = ("tfidf_lr", "modernbert", "qwen3-1.7b-lora-final-r32-lr0.0002")


def panel(ax_top, ax_bot, rows: list[dict], p_yes: list[float], title: str) -> dict:
    cal = calibration([r["gold"]["fit"] == "yes" for r in rows], p_yes)
    bins = [b for b in cal["bins"] if b["n"]]
    ax_top.plot([0, 1], [0, 1], "k--", lw=1)
    ax_top.plot([b["mean_p_yes"] for b in bins], [b["frac_yes"] for b in bins], "o", color="tab:blue")  # markers only: most bins hold 1-6 rows, a line would suggest a trend
    for b in bins:
        ax_top.annotate(str(b["n"]), (b["mean_p_yes"], b["frac_yes"]), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax_top.set(xlim=(0, 1), ylim=(0, 1), ylabel="fraction positive", title=f"{title}\nn={len(rows)}, ECE={cal['ece']:.3f}")
    ax_top.tick_params(labelbottom=False)
    centers = [(b["lo"] + b["hi"]) / 2 for b in cal["bins"]]
    ax_bot.bar(centers, [b["n"] for b in cal["bins"]], width=1 / ECE_BINS * 0.9, color="tab:gray")
    ax_bot.set(xlim=(0, 1), yscale="log", xlabel="predicted P(fit=yes)", ylabel="rows per bin")
    for c, b in zip(centers, cal["bins"]):
        if b["n"]:
            ax_bot.annotate(str(b["n"]), (c, b["n"]), ha="center", va="bottom", fontsize=7)
    return cal


def plot_system(system: str, rows: list[dict], out_dir: Path) -> Path:
    records = read_preds(system)
    p = [0.0 if r["p_yes"] is None else r["p_yes"] for r in records]  # same None rule as eval.metrics
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), gridspec_kw={"height_ratios": [3, 1.2]}, sharex="col")
    for col, target in enumerate((*TARGETS, None)):
        ix = [i for i, r in enumerate(rows) if target is None or r["meta"]["target"] == target]
        panel(axes[0][col], axes[1][col], [rows[i] for i in ix], [p[i] for i in ix], target or "pooled")
    fig.suptitle(f"Reliability: {system} (gold, {ECE_BINS} bins)")
    fig.tight_layout()
    out = out_dir / f"calibration_{system}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default=",".join(SYSTEMS))
    ap.add_argument("--out-dir", type=Path, default=REPO / "results" / "plots")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_gold()
    for s in args.systems.split(","):
        print(plot_system(s, rows, args.out_dir))


if __name__ == "__main__":
    main()

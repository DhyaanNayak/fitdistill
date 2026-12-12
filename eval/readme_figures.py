"""Build the README charts from the committed aggregate results. No data/ or results/preds/ access, no API calls.

    wsl -d Ubuntu -- bash phase0/run.sh eval/readme_figures.py [--out results/plots/readme]

Reads only results/eval_summary.json (point metrics and 95% group-bootstrap CIs, API round-trip p50),
results/latency.json (single-harness warm p50 for the local systems) and results/teacher_vs_gold.json (the teacher's
silver labels scored against gold, eval/teacher_vs_gold.py; interval charts only, it has no latency). Every plotted
number comes from those files; only labels, colours and layout are written here. Needs matplotlib and numpy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
SUMMARY = REPO / "results" / "eval_summary.json"
LATENCY = REPO / "results" / "latency.json"
TEACHER = REPO / "results" / "teacher_vs_gold.json"
DEFAULT_OUT = REPO / "results" / "plots" / "readme"

# One restrained palette on a white figure, readable on GitHub's light and dark themes.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#7a8088"
TEXT, TEXT_2, GRID = "#191919", "#5f6368", "#e6e6e6"
WIDTH_IN, DPI = 8.0, 200

# (key in eval_summary.json, label, family). Order is top to bottom. Untrained Qwen zero-shot and 5-shot are left out.
SYSTEMS = [
    ("rules_r", "R (hand-written rule)", "rule"),
    ("tfidf_lr", "TF-IDF + LR", "local"),
    ("modernbert", "ModernBERT", "local"),
    ("qwen3-1.7b-lora-final-r32-lr0.0002", "Qwen3-1.7B LoRA r32, seed 0", "local"),
    ("qwen3-1.7b-lora-final-r32-lr0.0002-s2", "Qwen3-1.7B LoRA r32, seed 1", "local"),
    ("qwen3-4b-qlora-r32", "Qwen3-4B QLoRA r32", "local"),
    ("claude-haiku", "Claude Haiku", "api"),
    ("claude-sonnet", "Claude Sonnet", "api"),
    ("claude-haiku-rubric", "Claude Haiku + rubric", "api"),
    ("teacher", "Teacher (silver labels)", "teacher"),
]
COLOUR = {"rule": GREY, "local": BLUE, "api": ORANGE, "teacher": TEXT}
FAMILY_NAME = {"rule": "rule", "local": "trained local model", "api": "Claude API", "teacher": "teacher, 1,174 of 1,200 rows"}

# Local p50 from the single-harness latency run, keyed by eval_summary system.
HARNESS_KEY = {"tfidf_lr": "tfidf_lr", "modernbert": "modernbert",
               "qwen3-1.7b-lora-final-r32-lr0.0002": "lora:final-r32-lr0.0002"}


def f3(x: float) -> str:
    return f"{x:.3f}"


def fms(ms: float) -> str:
    """Latency as the README table prints it: one decimal, or two below 1 ms."""
    return f"{ms:,.2f}" if ms < 1 else f"{ms:,.1f}"


def style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": TEXT, "axes.labelcolor": TEXT,
        "axes.edgecolor": "#9aa0a6", "xtick.color": TEXT_2, "ytick.color": TEXT, "axes.titlesize": 12.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def finish(fig, path: Path) -> None:
    for ax in fig.axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15, metadata={"Software": None})
    plt.close(fig)


def family_legend(target, families: list[str], **kw) -> None:
    """Legend of marker colours on an axes or a whole figure."""
    handles = [Line2D([], [], marker="o", ls="", color=COLOUR[f], markersize=7, label=FAMILY_NAME[f])
               for f in families]
    target.legend(handles=handles, frameon=False, fontsize=9, **kw)


def interval_rows(summary: dict, metric: str, systems: list) -> list[tuple]:
    out = []
    for key, label, fam in systems:
        lo, hi = summary[key]["ci95"][metric]
        out.append((label, fam, summary[key]["point"][metric], lo, hi))
    return out


def draw_intervals(ax, rows: list[tuple], xlim: tuple[float, float]) -> None:
    for i, (_, fam, p, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=COLOUR[fam], lw=2, alpha=0.55, solid_capstyle="round", zorder=2)
        ax.scatter([p], [i], s=46, color=COLOUR[fam], edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(f3(p), (p, i), xytext=(0, 7), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlim(*xlim)
    ax.grid(True, axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def plot_fit(summary: dict, path: Path) -> None:
    """AI-fit and GTM-fit F1 with 95% CIs per system: intervals overlap for most local models."""
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_IN, 4.6), sharey=True)
    for ax, metric, title in ((axes[0], "ai_fit_f1", "AI-fit F1"), (axes[1], "gtm_fit_f1", "GTM-fit F1")):
        draw_intervals(ax, interval_rows(summary, metric, SYSTEMS), (0.15, 1.0))
        ax.set_title(title)
        ax.set_xlabel("F1, point estimate and 95% CI")
    fig.tight_layout(w_pad=1.5, rect=(0, 0.06, 1, 1))
    family_legend(fig, ["rule", "local", "api", "teacher"], loc="lower center", ncol=4)
    finish(fig, path)


def plot_latency(summary: dict, latency: dict, path: Path) -> None:
    """GTM-fit F1 against p50 latency per row, log x. Hollow markers are API round-trip, a different harness."""
    pts = []
    for key, label, fam in SYSTEMS:
        if fam == "teacher":
            continue  # silver labels have no per-row latency
        if fam == "api":
            ms = summary[key]["latency_ms"]["p50"]
        elif key == "rules_r":
            ms = summary[key]["latency_ms"]["p50"]
        elif key in HARNESS_KEY:
            ms = latency["systems"][HARNESS_KEY[key]]["warm"]["p50_ms"]
        else:
            continue  # seed 1 and the 4B model were not run in the latency harness
        pts.append((key, label, fam, ms, summary[key]["point"]["gtm_fit_f1"]))
    short = {"rules_r": "R (rule, title only)", "tfidf_lr": "TF-IDF + LR", "modernbert": "ModernBERT",
             "qwen3-1.7b-lora-final-r32-lr0.0002": "Qwen3-1.7B LoRA", "claude-haiku": "Haiku",
             "claude-sonnet": "Sonnet", "claude-haiku-rubric": "Haiku + rubric"}
    offset = {"rules_r": (8, -4, "left"), "tfidf_lr": (-8, 9, "right"), "modernbert": (8, 8, "left"),
              "qwen3-1.7b-lora-final-r32-lr0.0002": (-8, 9, "right"), "claude-haiku": (8, -2, "left"),
              "claude-sonnet": (-8, 8, "right"), "claude-haiku-rubric": (8, 4, "left")}
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.6))
    for key, _, fam, ms, f1 in pts:
        hollow = fam == "api"
        ax.scatter([ms], [f1], s=80, facecolor="white" if hollow else COLOUR[fam], edgecolor=COLOUR[fam],
                   linewidth=2 if hollow else 1.5, zorder=3)
        dx, dy, ha = offset[key]
        ax.annotate(f"{short[key]}\n{f3(f1)}, {fms(ms)} ms", (ms, f1), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="bottom" if dy > 0 else "top", fontsize=8.5)
    ax.set_xscale("log")
    ax.set_xlim(0.012, 8000)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("p50 latency per row, milliseconds (log scale)")
    ax.set_ylabel("GTM-fit F1")
    ax.set_title("GTM-fit F1 against p50 latency")
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", ls="", color=BLUE, markersize=8, label="local, one harness (batch 1)"),
        Line2D([], [], marker="o", ls="", color=GREY, markersize=8, label="R, CPU, title rule only"),
        Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=ORANGE, markeredgewidth=2,
               markersize=8, label="Claude API round trip (different harness)"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=9, loc="lower left")
    finish(fig, path)


def plot_eligibility(summary: dict, path: Path) -> None:
    """Eligibility macro-F1 with 95% CIs. R has none. Shows the seed gap between two identical LoRA runs."""
    systems = [s for s in SYSTEMS if s[0] != "rules_r"]
    rows = interval_rows(summary, "elig_macro_f1", systems)
    fig, ax = plt.subplots(figsize=(WIDTH_IN, 4.0))
    draw_intervals(ax, rows, (0.15, 1.02))
    ax.set_title("Eligibility macro-F1")
    ax.set_xlabel("Macro-F1, point estimate and 95% CI")
    family_legend(ax, ["local", "api", "teacher"], loc="lower left")
    finish(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    latency = json.loads(LATENCY.read_text(encoding="utf-8"))
    summary["teacher"] = json.loads(TEACHER.read_text(encoding="utf-8"))
    style()
    plot_fit(summary, out / "fit_f1.png")
    plot_latency(summary, latency, out / "quality_vs_latency.png")
    plot_eligibility(summary, out / "eligibility.png")
    print(*(out / n for n in ("fit_f1.png", "quality_vs_latency.png", "eligibility.png")), sep="\n")


if __name__ == "__main__":
    main()

"""Small LoRA sweep (rank x lr) on a fixed fraction of an epoch; resumable.

    python train/sweep.py [--config train/configs/sweep.json]      # run in WSL via phase0/run.sh

Each run is its own subprocess (fresh CUDA). A run whose results/train_<name>.json already holds "val" is skipped;
a run with results but no "val" only re-runs val_f1. Ends by writing results/sweep_summary.json and printing the
table sorted by the selection metric = mean(AI-fit F1, GTM-fit F1, eligibility macro-F1), plus the command that
trains the winner for a full epoch.
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def selection_metric(val: dict) -> float:
    return (val["fit"]["AI Engineer"]["f1"] + val["fit"]["GTM Engineer"]["f1"] + val["eligibility_macro_f1"]) / 3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="train/configs/sweep.json")
    cfg = json.loads((REPO / ap.parse_args().config).read_text())

    runs = [(f"{cfg['name_prefix']}-r{r}-lr{lr:g}", r, lr) for r, lr in itertools.product(cfg["ranks"], cfg["lrs"])]
    for name, rank, lr in runs:
        res_path = REPO / "results" / f"train_{name}.json"
        res = json.loads(res_path.read_text()) if res_path.exists() else {}
        if "val" in res:
            print(f"skip {name}: done", flush=True)
        elif res:
            print(f"val only {name}", flush=True)
            subprocess.run([sys.executable, str(REPO / "train" / "val_f1.py"), "--run-name", name], check=True)
        else:
            print(f"train {name}", flush=True)
            cmd = [sys.executable, str(REPO / "train" / "train_lora.py"), "--run-name", name, "--rank", str(rank), "--lr", str(lr)]
            subprocess.run(cmd + ["--epochs", str(cfg["epochs"]), "--seed", str(cfg["seed"])], check=True)

    table = []
    for name, rank, lr in runs:
        res = json.loads((REPO / "results" / f"train_{name}.json").read_text())
        v = res["val"]
        table.append({
            "run": name, "rank": rank, "lr": lr, "selection": selection_metric(v),
            "ai_f1": v["fit"]["AI Engineer"]["f1"], "gtm_f1": v["fit"]["GTM Engineer"]["f1"],
            "elig_macro_f1": v["eligibility_macro_f1"], "reason_macro_f1": v["reason_macro_f1"], "invalid_rate": v["invalid_rate"],
            "eval_loss": res["eval_losses"][-1][1], "train_seconds": res["train_seconds"],
        })
    table.sort(key=lambda t: t["selection"], reverse=True)
    summary = {"config": cfg, "selection_metric": "mean(ai_f1, gtm_f1, elig_macro_f1)", "runs": table}
    (REPO / "results" / "sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    cols = ("run", "selection", "ai_f1", "gtm_f1", "elig_macro_f1", "reason_macro_f1", "invalid_rate", "eval_loss", "train_seconds")
    print("  ".join(f"{c:>16}" for c in cols))
    for t in table:
        print("  ".join(f"{t[c]:>16.4f}" if isinstance(t[c], float) else f"{t[c]:>16}" for c in cols))
    w = table[0]
    print(
        f"\nwinner: {w['run']}. Full epoch:\n  wsl.exe -d Ubuntu -- bash /mnt/c/SN/fitdistill/phase0/run.sh train/train_lora.py "
        f"--run-name final-r{w['rank']}-lr{w['lr']:g} --rank {w['rank']} --lr {w['lr']:g} --epochs 1.0"
    )


if __name__ == "__main__":
    main()

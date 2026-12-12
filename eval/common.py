"""Shared pieces for eval and the system scripts: pinned models, gold loading, the prediction-file contract.

Prediction contract: results/preds/<system>.jsonl has one line per gold row in gold.jsonl order,
    {"i": int, "pred": dict | null, "p_yes": float | null, "latency_ms": float | null}
pred is a parse_label-valid dict (null = invalid output); p_yes is P(fit == yes); latency_ms is null for untimed rows.
results/preds/<system>.meta.json holds model, revision, settings, timings and cost (free-form per system).
A row counts as a posting row (eligibility scored, required in pred) iff its gold has "eligibility".
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GOLD_PATH = REPO / "data" / "build" / "gold.jsonl"
TRAIN_PATH = REPO / "data" / "build" / "train.jsonl"
VALID_PATH = REPO / "data" / "build" / "valid.jsonl"
PREDS_DIR = REPO / "results" / "preds"
VALID_PREDS_DIR = PREDS_DIR / "valid"  # p_yes on valid.jsonl; a subdirectory so eval/run.py (globs PREDS_DIR/*.jsonl) never scores it as a gold system
TARGETS = ("AI Engineer", "GTM Engineer")

# Verified with phase0/verify_models.py (sha256 vs Hub LFS records, safetensors only).
PINNED_REVISIONS = {
    "Qwen/Qwen3-1.7B": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
    "answerdotai/ModernBERT-base": "8949b909ec900327062f0ebf497f51aef5e6f0c8",
}

_USER_RE = re.compile(r"target_role: (.*)\njob_title: (.*?)(?:\nlocation: (.*?)\ndescription: (.*))?\Z", re.S)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def load_gold() -> list[dict]:
    return read_jsonl(GOLD_PATH)


def is_posting(row: dict) -> bool:
    """The prompt carries a description, so the answer uses the posting schema (fit, reason, eligibility, evidence).

    Not "eligibility" in gold: gold.jsonl stores the eligibility key on every row (null on title rows), which made
    every row a posting (fixed 2026-12-03; it marked all 764 title-row answers invalid in gen_preds).
    """
    return row["meta"]["kind"] == "desc"


def has_elig_gold(row: dict) -> bool:
    """Rows scored for eligibility: a non-null gold eligibility label (200 of the 436 desc rows)."""
    return row["gold"].get("eligibility") is not None


def parse_user(content: str) -> dict:
    """Inverse of format.user_content: {target, title, location, description} (location/description None for titles)."""
    m = _USER_RE.match(content)
    if m is None:
        raise ValueError("user content does not match format.user_content")
    return dict(zip(("target", "title", "location", "description"), m.groups()))


def prompt_fields(row: dict) -> dict:
    return parse_user(row["prompt"][-1]["content"])


def nf4_config():
    """bitsandbytes 4-bit loading used for QLoRA training and generation: nf4, bf16 compute."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)


def write_preds(system: str, preds: list[dict], meta: dict) -> None:
    assert [p["i"] for p in preds] == list(range(len(preds))), "preds must be one per gold row, in order"
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    with (PREDS_DIR / f"{system}.jsonl").open("w", encoding="utf-8") as fh:
        for p in preds:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    (PREDS_DIR / f"{system}.meta.json").write_text(json.dumps(meta, indent=2) + "\n")


def write_valid_p_yes(system: str, p_yes: list[float]) -> None:
    """results/preds/valid/<system>.jsonl: {"i": row index in valid.jsonl, "p_yes": float}, one line per valid row, in order. Private (git-ignored)."""
    VALID_PREDS_DIR.mkdir(parents=True, exist_ok=True)
    with (VALID_PREDS_DIR / f"{system}.jsonl").open("w", encoding="utf-8") as fh:
        for i, p in enumerate(p_yes):
            fh.write(json.dumps({"i": i, "p_yes": p}) + "\n")


def read_valid_p_yes(system: str) -> list[float]:
    return [r["p_yes"] for r in read_jsonl(VALID_PREDS_DIR / f"{system}.jsonl")]


def read_preds(system: str) -> list[dict]:
    return read_jsonl(PREDS_DIR / f"{system}.jsonl")

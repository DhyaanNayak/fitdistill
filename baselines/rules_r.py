"""System R: the hand-written title-fit rule (rules/title_fit.py) that the models are meant to replace. CPU only, no training.

    python baselines/rules_r.py     # writes results/preds/rules_r.jsonl + .meta.json

Fit only: the rule reads the job title and the target role and nothing else. The eligibility regexes were never
vendored, so posting rows carry no "eligibility" key and eval/run.py reports eligibility as n/a for this system.
The rule is binary, so p_yes is null (no calibration or operating point).

Reason is the branch of title_fits that decided the answer:
    AI/ML word in the title -> ai_ml_match (yes) or off_role (no: AI title, non-AI role)
    reject phrase           -> reject_family (no)
    title matches the role  -> role_match (yes)
    accept phrase           -> accept_family (yes)
    otherwise               -> off_role (no)
The rule has no seniority branch, so it never answers seniority_mismatch. Every row asserts that the explained
answer equals title_fits(title, role), so the explanation cannot drift from the frozen rule.

Caveat: the CRM titles were recorded only after title_fits passed, so on origin=crm the rule answers yes by
construction for the role each title was found under. Compare R on the other origins as well.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from eval.common import load_gold, prompt_fields, write_preds  # noqa: E402
from rules import title_fit as R  # noqa: E402

SYSTEM = "rules_r"


def explain(title: str, role: str) -> tuple[str, str]:
    """(fit, reason) following the branches of R.title_fits with its default accept/reject lists."""
    words = R._fit_words(title)
    joined = " ".join(words)
    if R._AI_WORDS & set(words) or any(p in joined for p in R._AI_PHRASES):
        return ("yes", "ai_ml_match") if R.title_matches_role(title, role) else ("no", "off_role")
    padded = f" {joined} "
    if any((p := " ".join(R._fit_words(ph))) and f" {p} " in padded for ph in R.FIT_REJECT_DEFAULT):
        return "no", "reject_family"
    if R.title_matches_role(title, role):
        return "yes", "role_match"
    wordset = set(words)
    if any((need := R._fit_words(e)) and all(w in wordset for w in need) for e in R.FIT_ACCEPT_DEFAULT):
        return "yes", "accept_family"
    return "no", "off_role"


def main() -> None:
    gold = load_gold()
    preds = []
    for i, row in enumerate(gold):
        f = prompt_fields(row)
        t0 = time.perf_counter()
        fit = R.title_fits(f["title"], f["target"])
        latency_ms = (time.perf_counter() - t0) * 1000
        efit, reason = explain(f["title"], f["target"])
        assert efit == ("yes" if fit else "no"), f"explain() disagrees with title_fits on gold row {i}"
        preds.append({"i": i, "pred": {"fit": efit, "reason": reason}, "p_yes": None, "latency_ms": latency_ms})
    write_preds(SYSTEM, preds, {
        "system": SYSTEM, "model": "rules/title_fit.py (title_fits, default accept/reject lists)", "revision": "frozen copy",
        "settings": {"input": "job title + target role only", "eligibility": "not predicted (regexes not vendored)"},
        "timings": {"latency": "batch 1, CPU, title_fits only, every gold row"},
        "cost_usd": 0.0,
    })
    yes = sum(p["pred"]["fit"] == "yes" for p in preds)
    print(f"{SYSTEM}: {len(preds)} rows, {yes} predicted yes")


if __name__ == "__main__":
    main()

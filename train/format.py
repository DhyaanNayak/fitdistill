"""The one prompt/label format shared by training, eval and serving .

Title items carry Part 1 only; posting items carry Part 1 and Part 2. The assistant turn is compact JSON.
Change this file only together with a data rebuild: train and eval must see byte-identical prompts.
"""

from __future__ import annotations

import json

FORMAT_VERSION = "fmt-v1"

SYSTEM = (
    "You label job postings for one candidate. Given a target role and a job title (and for postings, the "
    "location and description), answer with compact JSON only. Part 1: fit is yes or no, with one reason from "
    "ai_ml_match, role_match, accept_family, off_role, reject_family, seniority_mismatch. Part 2 (postings only): "
    "eligibility is one of uk_sponsorship, remote_global, intl_sponsor_or_relocation, not_eligible, unknown, with "
    "a short evidence quote copied from the description (empty when unknown)."
)

FIT = ("yes", "no")
REASONS = ("ai_ml_match", "role_match", "accept_family", "off_role", "reject_family", "seniority_mismatch")
ELIGIBILITY = ("uk_sponsorship", "remote_global", "intl_sponsor_or_relocation", "not_eligible", "unknown")
DESC_CAP = 6000


def user_content(target: str, title: str, location: str | None = None, description: str | None = None) -> str:
    lines = [f"target_role: {target}", f"job_title: {title}"]
    if description is not None:
        lines.append(f"location: {location or 'not stated'}")
        lines.append(f"description: {description[:DESC_CAP]}")
    return "\n".join(lines)


def label_json(fit: str, reason: str, eligibility: str | None = None, evidence: str | None = None) -> str:
    out: dict = {"fit": fit, "reason": reason}
    if eligibility is not None:
        out["eligibility"] = eligibility
        out["evidence"] = evidence or ""
    return json.dumps(out, ensure_ascii=False, separators=(",", ":"))


def prompt_messages(target: str, title: str, location: str | None = None, description: str | None = None) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_content(target, title, location, description)}]


def parse_label(text: str, posting: bool) -> dict | None:
    """Parse and validate a model answer. Returns None when invalid (counted as invalid output in eval)."""
    try:
        d = json.loads(text.strip())
    except ValueError:
        return None
    if not isinstance(d, dict) or d.get("fit") not in FIT or d.get("reason") not in REASONS:
        return None
    if posting and d.get("eligibility") not in ELIGIBILITY:
        return None
    return d

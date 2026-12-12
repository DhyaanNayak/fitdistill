# Frozen copy of the title-fit rule (system R) from my job-search tool.
# Source: the job tracker's search module (title_matches_role + title_fits) at commit 8d49661 of that private repo.
# Frozen copy, do not edit. Pure Python, no I/O.
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

_NON_SLUG = re.compile(r"[^a-z0-9]+")

# Words that say nothing about which role a title is: a role of only these matches every title.
_GENERIC = frozenset({
    "engineer", "engineers", "engineering", "developer", "developers", "senior", "sr", "junior", "jr", "staff",
    "lead", "principal", "founding", "head", "manager", "intern", "internship", "software", "the", "a", "an",
    "of", "and", "or", "in", "for", "at", "to", "i", "ii", "iii", "iv", "remote", "hybrid", "contract",
    "full", "part", "time", "role", "roles", "job", "jobs"})
# One family: a search for any of these accepts a title naming any of them ("AI Engineer" finds "ML Engineer").
_AI_WORDS = frozenset({"ai", "ml", "llm", "llms", "genai", "nlp", "mlops", "agentic", "agents"})
_AI_PHRASES = ("machine learning", "artificial intelligence", "deep learning", "generative ai",
               "applied scientist", "research scientist", "data scientist", "computer vision")


def _title_words(text: str) -> list[str]:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return _NON_SLUG.sub(" ", folded).split()


def title_matches_role(title: str, role: str) -> bool:
    """Is this listing the kind of job the search is for? A Wellfound role page lists every open job of each
    company it shows, so an "AI Engineer" search also returns that company's iOS and DevOps roles (live
    2026-11-08: 10 recorded, several not AI). Deterministic: the role's distinctive words (those not in
    `_GENERIC`) must all be in the title; any AI/ML word in the role accepts any AI/ML word in the title. A role
    with no distinctive word ("Software Engineer") accepts every title."""
    role_words, words = _title_words(role), _title_words(title)
    role_text, text = " ".join(role_words), " ".join(words)

    def is_ai(ws: list[str], joined: str) -> bool:
        return bool(_AI_WORDS & set(ws)) or any(p in joined for p in _AI_PHRASES)

    if is_ai(role_words, role_text):
        return is_ai(words, text)
    wanted = [w for w in role_words if w not in _GENERIC]
    return all(w in words for w in wanted)


_FOLD = {"engineering": "engineer", "engineers": "engineer"}
FIT_ACCEPT_DEFAULT: tuple[str, ...] = ("founding engineer", "gtm engineer", "go to market engineer",
                                       "forward deployed")
FIT_REJECT_DEFAULT: tuple[str, ...] = (
    "security", "devops", "devsecops", "sre", "site reliability", "ios", "android", "mobile", "qa",
    "quality assurance", "sdet", "test automation", "network", "database", "dba", "embedded", "firmware",
    "hardware", "salesforce", "design")


def _fit_words(text: str) -> list[str]:
    return [_FOLD.get(w, w) for w in _title_words(text)]


def title_fits(title: str, role: str, accept: Sequence[str] = FIT_ACCEPT_DEFAULT,
               reject: Sequence[str] = FIT_REJECT_DEFAULT) -> bool:
    """Is this title worth recording? An AI/ML title passes when it matches the role (so "AI Security Engineer"
    stays). Any other title is rejected when it contains a `reject` phrase (contiguous words, e.g. "devops"),
    accepted when `title_matches_role`, or when it has every word of one `accept` entry in any order ("Founding
    Full Stack Engineer" passes `founding engineer`; "Founding Account Executive" does not). "engineering" and
    "engineers" fold to "engineer". Deterministic; no I/O."""
    words = _fit_words(title)
    joined = " ".join(words)
    if _AI_WORDS & set(words) or any(p in joined for p in _AI_PHRASES):
        return title_matches_role(title, role)
    padded = f" {joined} "
    for phrase in reject:
        if (p := " ".join(_fit_words(phrase))) and f" {p} " in padded:
            return False
    if title_matches_role(title, role):
        return True
    wordset = set(words)
    return any((need := _fit_words(entry)) and all(w in wordset for w in need) for entry in accept)

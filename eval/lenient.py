"""Lenient parsing of raw model text, plus failure-cause classification (pure logic, no I/O).

Strict = train.format.parse_label (whole text must be the JSON object). Lenient strips <think> blocks, then takes the
first balanced JSON object anywhere in the text (code fences and surrounding prose are skipped), then validates with
parse_label. Schema/enum validation is never relaxed: lenient only separates format noise from wrong answers.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train.format import parse_label  # noqa: E402

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)
CAUSES = ("think_unclosed", "truncated", "no_json", "bad_json", "wrong_keys", "wrong_enum", "wrapped_only")


def strip_think(text: str) -> str:
    """Drop closed <think> blocks; an unclosed block swallows the rest of the text."""
    text = _THINK_RE.sub("", text)
    return text.split("<think>", 1)[0] if "<think>" in text else text


def _balanced_end(text: str, start: int) -> int | None:
    depth, in_str, esc = 0, False, False
    for j in range(start, len(text)):
        ch = text[j]
        if in_str:
            esc = (ch == "\\") and not esc
            if ch == '"' and not esc:
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return j + 1
    return None


def extract_json_object(text: str) -> str | None:
    """First balanced {...} substring in text that json.loads accepts, else None."""
    for m in re.finditer(r"\{", text):
        end = _balanced_end(text, m.start())
        if end is None:
            continue
        cand = text[m.start():end]
        try:
            json.loads(cand)
        except ValueError:
            continue
        return cand
    return None


def parse_lenient(text: str, posting: bool) -> dict | None:
    cand = extract_json_object(strip_think(text))
    return None if cand is None else parse_label(cand, posting)


def failure_cause(text: str, posting: bool, truncated: bool) -> str | None:
    """None when strict parsing accepts the text; otherwise one primary cause from CAUSES."""
    if parse_label(text, posting) is not None:
        return None
    if "<think>" in text and "</think>" not in text:
        return "think_unclosed"
    if truncated:
        return "truncated"
    if parse_lenient(text, posting) is not None:
        return "wrapped_only"  # valid answer inside think block / fence / prose
    cand = extract_json_object(strip_think(text))
    if cand is None:
        return "bad_json" if "{" in strip_think(text) else "no_json"
    d = json.loads(cand)
    needed = ("fit", "reason") + (("eligibility",) if posting else ())
    if any(k not in d for k in needed):
        return "wrong_keys"
    return "wrong_enum"


def format_flags(text: str) -> dict[str, bool]:
    """Non-exclusive surface features of a raw generation."""
    body = strip_think(text)
    has_json = extract_json_object(body) is not None
    return {"think_block": "<think>" in text, "code_fence": "```" in text,
            "prose_around_json": has_json and "```" not in text and not body.strip().startswith("{")}

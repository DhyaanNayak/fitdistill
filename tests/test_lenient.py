"""Synthetic checks for eval/lenient.py. Run: pytest tests/test_lenient.py, or python tests/test_lenient.py via phase0/run.sh."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.lenient import extract_json_object, failure_cause, format_flags, parse_lenient, strip_think  # noqa: E402

TITLE = '{"fit":"yes","reason":"ai_ml_match"}'
POST = '{"fit":"no","reason":"off_role","eligibility":"unknown","evidence":""}'


def test_strict_valid_passthrough():
    assert parse_lenient(TITLE, False) == {"fit": "yes", "reason": "ai_ml_match"}
    assert failure_cause(TITLE, False, False) is None


def test_think_block_stripped():
    assert strip_think("<think>\nhmm {x}\n</think>\n" + TITLE) == "\n" + TITLE
    assert parse_lenient("<think>{\"fit\":\"no\"}</think>" + TITLE, False)["fit"] == "yes"
    assert failure_cause("<think>x</think>" + TITLE, False, False) == "wrapped_only"


def test_code_fence_and_prose():
    assert parse_lenient("```json\n" + TITLE + "\n```", False) is not None
    assert parse_lenient("Sure! Here you go: " + POST + " Hope that helps.", True)["eligibility"] == "unknown"
    assert format_flags("```json\n" + TITLE + "\n```")["code_fence"]
    assert format_flags("Answer: " + TITLE)["prose_around_json"]


def test_first_balanced_object_and_braces_in_strings():
    assert extract_json_object('x {"a":"}{"} y {"b":1}') == '{"a":"}{"}'
    assert extract_json_object("{not json} " + TITLE) == TITLE
    assert extract_json_object('{"a": 1') is None


def test_validation_not_relaxed():
    assert parse_lenient('{"fit":"maybe","reason":"off_role"}', False) is None  # wrong enum
    assert parse_lenient(TITLE, True) is None  # posting needs eligibility
    assert parse_lenient("no json here", False) is None


def test_failure_causes():
    assert failure_cause('{"fit":"maybe","reason":"off_role"}', False, False) == "wrong_enum"
    assert failure_cause('{"part1_fit":"yes"}', False, False) == "wrong_keys"
    assert failure_cause("```json\n[1,2]\n```", False, False) == "no_json"  # no object at all
    assert failure_cause("[1]", False, False) == "no_json"
    assert failure_cause("I cannot", False, False) == "no_json"
    assert failure_cause('{"fit": "yes", "reason": "ai_', False, True) == "truncated"
    assert failure_cause("<think>still thinking", False, True) == "think_unclosed"
    assert failure_cause('{"fit":"yes",} {oops', False, False) == "bad_json"
    assert failure_cause(TITLE, True, False) == "wrong_keys"  # posting row, missing eligibility


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

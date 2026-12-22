"""Tiny synthetic checks for eval/metrics.py. Run: pytest tests/test_metrics.py, or python tests/test_metrics.py via phase0/run.sh."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.lang import is_non_english_title  # noqa: E402
from eval.metrics import calibration, group_bootstrap_cis, headline, operating_point, score_system  # noqa: E402


def row(target, fit, reason, elig=None, group="g", origin="reed", kind="title", title="Engineer"):
    gold = {"fit": fit, "reason": reason}
    if elig:
        gold |= {"eligibility": elig, "evidence": ""}
    prompt = [{"role": "user", "content": f"target_role: {target}\njob_title: {title}"}]
    return {"prompt": prompt, "gold": gold, "meta": {"target": target, "group": group, "origin": origin, "kind": kind}}


ROWS = [
    row("AI Engineer", "yes", "ai_ml_match", group="a"),
    row("AI Engineer", "yes", "ai_ml_match", group="b"),
    row("AI Engineer", "no", "off_role", group="c", title="Beikoch (m/w/d)"),
    row("GTM Engineer", "yes", "role_match", "remote_global", group="d", kind="desc"),
    row("GTM Engineer", "no", "off_role", "not_eligible", group="e", kind="desc"),
    row("GTM Engineer", "no", "off_role", "unknown", group="f", kind="desc"),
]
PREDS = [
    {"fit": "yes", "reason": "ai_ml_match"},  # right
    None,  # invalid -> miss
    {"fit": "yes", "reason": "off_role"},  # false positive
    {"fit": "yes", "reason": "role_match", "eligibility": "remote_global"},  # right
    {"fit": "no", "reason": "off_role", "eligibility": "unknown"},  # missed not_eligible
    {"fit": "no", "reason": "off_role", "eligibility": "unknown"},  # right
]


def test_headline_hand_computed():
    h = headline(ROWS, PREDS, list(range(6)))
    assert abs(h["invalid_rate"] - 1 / 6) < 1e-9
    assert (h["ai_fit_precision"], h["ai_fit_recall"]) == (0.5, 0.5)  # tp1 fp1 fn1
    assert (h["gtm_fit_precision"], h["gtm_fit_recall"], h["gtm_fit_f1"]) == (1.0, 1.0, 1.0)
    assert h["not_eligible_recall"] == 0.0
    assert h["eligible_precision"] == 1.0
    assert abs(h["unknown_rate"] - 2 / 3) < 1e-9
    assert h["posting_rows"] == 3
    # apply: gold apply = row3 only; pred apply = row3 only
    assert (h["apply_precision"], h["apply_recall"]) == (1.0, 1.0)
    # eligibility macro-F1 over classes with support: remote_global 1.0, not_eligible 0.0, unknown 2/3 (p 0.5, r 1)
    assert abs(h["elig_macro_f1"] - (1.0 + 0.0 + 2 / 3) / 3) < 1e-9


def test_operating_point_and_ece():
    y = [True, True, True, False, False, True]
    p = [0.9, 0.8, 0.7, 0.6, 0.2, 0.1]
    op = operating_point(y, p, 0.75)  # 4 positives: need 3 -> threshold 0.7, 3 of 3 predicted
    assert op["threshold"] == 0.7 and op["precision"] == 1.0 and op["recall"] == 0.75
    op = operating_point(y, p, 0.95)  # need all 4 -> threshold 0.1, precision 4/6
    assert op["threshold"] == 0.1 and abs(op["precision"] - 4 / 6) < 1e-9 and op["recall"] == 1.0
    c = calibration([True, False, True, False], [1.0, 0.0, 0.0, 1.0])
    assert abs(c["ece"] - 0.5) < 1e-9 and sum(b["n"] for b in c["bins"]) == 4


def test_bootstrap_deterministic_and_bracketing():
    a = group_bootstrap_cis(ROWS, PREDS, n=50)
    assert a == group_bootstrap_cis(ROWS, PREDS, n=50)
    for lo, hi in a.values():
        assert 0.0 <= lo <= hi <= 1.0


def test_score_system_runs():
    recs = [{"i": i, "pred": p, "p_yes": 0.9 if p and p["fit"] == "yes" else 0.1, "latency_ms": 5.0} for i, p in enumerate(PREDS)]
    out = score_system(ROWS, recs, n_boot=20)
    assert out["latency_ms"]["p50"] == 5.0 and "calibration" in out and "origin=reed" in out["slices"]
    assert out["slices"]["lang=non_en"]["rows"] == 1  # only the (m/w/d) title


def test_non_english_tagger():
    tagged = [
        "Офис Мениджър", "Gérant de restaurant", "Konstruktionsmechaniker (w/m/d)", "Coordinateur Paie CDD - 93 H/F",
        "Kommissionierer mit Staplerschein", "Auxiliar de refrigeracion para el hogar",
    ]
    english = [
        "Senior ML Engineer - Berlin - £95K", "Data Scientist – Generative AI & Forecasting",
        "Data Annotator (Fluent in German) – Contract", "Van Driver", "Hardware Engineer (H/W)", "Finance Manager · Hybrid Remote",
        "Head of Sales and Marketing", "I/O Engineer",
    ]
    assert all(is_non_english_title(t) for t in tagged)
    assert not any(is_non_english_title(t) for t in english)


def test_paired_comparison():
    import pytest
    from eval.compare import compare

    records = [{"i": i, "pred": p} for i, p in enumerate(PREDS)]
    same = compare(ROWS, records, records, n=30)
    assert len(same) == 3
    assert all(v == {"delta": 0.0, "ci95": [0.0, 0.0]} for v in same.values())
    rule = [{"i": i, "pred": {"fit": "no"}} for i in range(len(ROWS))]
    result = compare(ROWS, records, rule, n=30)
    assert "elig_macro_f1" not in result
    assert result["ai_fit_f1"]["delta"] == 0.5
    assert result["gtm_fit_f1"]["delta"] == 1.0
    with pytest.raises(ValueError, match="order"):
        compare(ROWS, records, records[::-1], n=5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

"""Synthetic checks for eval/teacher_vs_gold.py (the teacher scored as a system against gold). Run: pytest tests/test_teacher_vs_gold.py."""

import collections
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import headline  # noqa: E402
from eval.teacher_vs_gold import check_aligned, gold_order, score_teacher, teacher_pred  # noqa: E402
from train.build_data import index_items  # noqa: E402
from train.format import prompt_messages  # noqa: E402


def silver(i, target, fit, reason, kind="title", title="ML Engineer", origin="reed", elig=None, job_key=None):
    r = {"id": f"s{i}", "target": target, "fit": fit, "reason": reason, "kind": kind, "title": title, "origin": origin,
         "eligibility": elig, "evidence": "q" if elig not in (None, "unknown") else "", "confidence": 0.9}
    return r | ({"job_key": job_key} if job_key else {})


def gold(item, target, fit, reason, elig=None):
    return {"item_id": item, "target": target, "fit": fit, "reason": reason, "eligibility": elig, "evidence": "", "confidence": "high"}


SILVER = [
    silver(1, "AI Engineer", "yes", "ai_ml_match"),
    silver(2, "GTM Engineer", "no", "off_role"),
    silver(3, "GTM Engineer", "yes", "role_match", kind="desc", title="GTM Engineer", origin="remote", elig="remote_global", job_key="j1"),
]
GOLD = [
    gold("t1", "AI Engineer", "yes", "ai_ml_match"),
    gold("t1", "GTM Engineer", "yes", "accept_family"),  # teacher says no: a GTM false negative
    gold("p1", "GTM Engineer", "yes", "role_match", "remote_global"),
    gold("t2", "AI Engineer", "no", "off_role"),  # no silver row for this pair
]
QUEUE = {
    ("t1", "AI Engineer"): {"pair_id": "s1", "part": 1, "origin": "reed", "title": "ML Engineer"},
    ("t1", "GTM Engineer"): {"pair_id": "s2", "part": 1, "origin": "reed", "title": "ML Engineer"},
    ("p1", "GTM Engineer"): {"pair_id": "s3", "part": 2, "origin": "remote", "title": "GTM Engineer"},
    ("t2", "AI Engineer"): {"pair_id": "missing", "part": 1, "origin": "crm", "title": "Chef"},
}
POSTINGS = {("remote", "j1"): {"title": "GTM Engineer", "company": "Acme", "location": "Remote", "description": "Hiring worldwide."}}


def gold_rows_for(items, order):
    """What build_data.py writes to gold.jsonl for these items (the fields check_aligned compares)."""
    out = []
    for n, (k, target, posting) in enumerate(order):
        it, g = items[k], items[k]["gold"][target]
        elig = g["eligibility"] if it["kind"] == "desc" else None
        out.append({
            "prompt": prompt_messages(target, it["title"], posting and posting["location"], posting and posting["description"]),
            "gold": {"fit": g["fit"], "reason": g["reason"], "eligibility": elig, "evidence": ""},
            "meta": {"target": target, "kind": it["kind"], "origin": it["origin"], "group": f"g{n}"},
        })
    return out


def build():
    items, unresolved = index_items(SILVER, GOLD, QUEUE, POSTINGS, collections.Counter())
    assert unresolved == []
    order = gold_order(items, POSTINGS)
    return items, order, gold_rows_for(items, order)


def test_teacher_pred_shapes():
    assert teacher_pred(None, False) is None
    assert teacher_pred(SILVER[0], False) == {"fit": "yes", "reason": "ai_ml_match"}
    assert teacher_pred(SILVER[2], True) == {"fit": "yes", "reason": "role_match", "eligibility": "remote_global", "evidence": "q"}
    assert teacher_pred(SILVER[0], True) is None  # a posting row needs a valid eligibility
    assert teacher_pred(SILVER[0] | {"reason": "made_up"}, False) is None


def test_join_order_and_alignment():
    items, order, rows = build()
    assert [(k[0], t) for k, t, _ in order] == [("desc", "GTM Engineer"), ("title", "AI Engineer"), ("title", "AI Engineer"), ("title", "GTM Engineer")]
    check_aligned(rows, items, order)
    bad = [dict(r) for r in rows]
    bad[1] = bad[1] | {"gold": bad[1]["gold"] | {"fit": "yes"}}  # the gold label for this row is no
    with pytest.raises(SystemExit):
        check_aligned(bad, items, order)
    with pytest.raises(SystemExit):
        check_aligned(rows[:-1], items, order)


def test_score_teacher_scores_only_rows_with_silver():
    items, order, rows = build()
    sil = [items[k]["silver"].get(t) for k, t, _ in order]
    preds = [teacher_pred(s, items[k]["kind"] == "desc") for s, (k, _, _) in zip(sil, order)]
    out = score_teacher(rows, preds, [s is not None for s in sil], n_boot=20)
    assert (out["gold_rows"], out["scored_rows"]) == (4, 3)
    assert out["without_silver"] == {"total": 1, "by_kind": {"title": 1}}
    p = out["point"]
    assert p["rows"] == 3 and p["invalid_rate"] == 0.0
    assert p["ai_fit_f1"] == 1.0  # one AI positive, found
    assert abs(p["gtm_fit_f1"] - 2 / 3) < 1e-9  # two GTM positives, one found, no false positive
    assert p["elig_macro_f1"] == 1.0 and p["posting_rows"] == 1
    # same numbers as headline() on the subset: the teacher goes through the shared scoring path
    keep = [i for i, s in enumerate(sil) if s is not None]
    h = headline([rows[i] for i in keep], [preds[i] for i in keep], list(range(len(keep))))
    assert h == p
    for lo, hi in out["ci95"].values():
        assert 0.0 <= lo <= hi <= 1.0

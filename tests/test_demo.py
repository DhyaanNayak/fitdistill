import pytest

pytest.importorskip("sklearn")

from demo.postings import postings
from demo.run import evaluate
from eval.common import TARGETS
from train.format import ELIGIBILITY


def test_demo_split():
    train, test = postings()
    assert (len(train), len(test)) == (45, 15)
    assert len({p.title.casefold() for p in train + test}) == 60
    assert {p.description for p in train}.isdisjoint(p.description for p in test)
    for split in (train, test):
        assert {p.role for p in split} == {*TARGETS, None}
        assert {p.eligibility for p in split} == set(ELIGIBILITY)


def test_demo_scores(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    scores = evaluate(*postings())
    assert scores.keys() == {"AI Engineer fit F1", "GTM Engineer fit F1", "Eligibility macro-F1"}
    assert all(0 < score <= 1 for score in scores.values())
    assert scores == evaluate(*postings())
    assert not list(tmp_path.iterdir())

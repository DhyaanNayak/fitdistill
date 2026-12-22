import json

import pytest

from eval.common import TARGETS
from eval.title_overlap import fit_scores
from train.build_data import title_overlap
from train.format import prompt_messages

AI, GTM = TARGETS


def row(target, title, posting=False):
    prompt = prompt_messages(target, title, "UK" if posting else None, "Details" if posting else None)
    return {"prompt": prompt, "meta": {"target": target, "kind": "desc" if posting else "title"},
            "gold": {"fit": "yes"}}


def test_final_titles_cross_kinds_targets_and_companies():
    train = [row(AI, "Test  Engineer", True), row(GTM, "Commercial Lead")]
    gold = [row(AI, "TEST engineer"), row(AI, "Commercial Lead", True),
            row(GTM, "commercial lead", True), row(GTM, "New job"), row(AI, "Test engineer", True)]
    counts, unseen = title_overlap(train, gold)
    assert unseen == [3]
    assert counts[AI] == {"rows": 3, "seen_same_target": 2, "seen_other_target_only": 1, "unseen": 0}
    assert counts[GTM] == {"rows": 2, "seen_same_target": 1, "seen_other_target_only": 0, "unseen": 1}
    assert "Commercial Lead" not in json.dumps(counts)


def test_unseen_scores_keep_original_indices_and_count_invalid_answers():
    gold = [row(AI, "Seen"), row(AI, "New"), row(AI, "Another")]
    records = [{"i": 0, "pred": {"fit": "yes"}}, {"i": 1, "pred": None}, {"i": 2, "pred": {"fit": "yes"}}]
    scores = fit_scores(gold, records, [1, 2])
    assert scores[AI] == {"rows": 2, "positives": 2, "f1": pytest.approx(2 / 3)}
    assert scores[GTM]["f1"] is None
    with pytest.raises(ValueError, match="order"):
        fit_scores(gold, records[::-1], [1, 2])

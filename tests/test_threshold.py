"""Synthetic checks for eval/threshold.py (threshold chosen on valid, applied to gold). Run: pytest tests/test_threshold.py, or python tests/test_threshold.py via phase0/run.sh."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.threshold import bootstrap_precision_recall, counts_at, evaluate_target, precision_recall  # noqa: E402

# valid: 4 positives; recall >= 0.95 needs all 4 -> threshold is the lowest-scoring positive (0.3), precision 4/6 there
V_YES = [True, True, True, True, False, False, False, False]
V_P = [0.9, 0.8, 0.5, 0.3, 0.6, 0.4, 0.2, 0.1]


def test_threshold_picked_on_valid_not_gold():
    # gold scores are shifted lower: a gold-selected threshold would be 0.15, the valid one (0.3) must be used unchanged
    g_yes = [True, True, True, False, False, False]
    g_p = [0.9, 0.2, 0.15, 0.35, 0.3, 0.1]
    r = evaluate_target(V_YES, V_P, g_yes, g_p, list("abcdef"), n_boot=20)
    assert r["threshold"] == 0.3 and r["valid"]["recall"] == 1.0 and abs(r["valid"]["precision"] - 4 / 6) < 1e-9
    assert r["gold"]["predicted_yes"] == 3 and r["gold"]["true_positives"] == 1  # 0.9, 0.35, 0.3 pass; only 0.9 is a positive
    assert abs(r["gold"]["precision"] - 1 / 3) < 1e-9 and abs(r["gold"]["recall"] - 1 / 3) < 1e-9
    assert r["gold_selected_for_comparison"]["threshold"] == 0.15 and r["gold_selected_for_comparison"]["recall"] == 1.0


def test_threshold_is_inclusive_and_ties_do_not_split():
    c = counts_at(np.array([True, False, True]), np.array([0.5, 0.5, 0.49]), 0.5)
    assert c.sum(axis=0).tolist() == [1, 2, 2]  # p >= t predicts yes for both tied rows


def test_no_valid_positives_gives_no_threshold():
    r = evaluate_target([False, False], [0.2, 0.1], [True, False], [0.9, 0.1], ["a", "b"], n_boot=5)
    assert r["threshold"] is None and r["gold"] is None


def test_undefined_precision_when_nothing_predicted():
    assert precision_recall(np.array([0, 0, 3])) == (None, 0.0)
    assert precision_recall(np.array([0, 0, 0])) == (None, None)


def test_bootstrap_deterministic_and_brackets_point():
    rng = np.random.RandomState(0)
    y = rng.rand(60) < 0.3
    p = np.clip(y * 0.4 + rng.rand(60) * 0.6, 0, 1)
    c = counts_at(y, p, 0.5)
    groups = [f"g{i // 2}" for i in range(60)]  # two rows per group
    a = bootstrap_precision_recall(c, groups, n=200)
    assert a == bootstrap_precision_recall(c, groups, n=200)
    prec, rec = precision_recall(c.sum(axis=0))
    assert a["precision"][0] <= prec <= a["precision"][1] and a["recall"][0] <= rec <= a["recall"][1]


def test_bootstrap_counts_undefined_draws():
    c = counts_at(np.array([True, False]), np.array([0.1, 0.1]), 0.9)  # nothing predicted in any draw
    out = bootstrap_precision_recall(c, ["a", "b"], n=10)
    assert out["precision"] is None and out["precision_undefined_draws"] == 10


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)

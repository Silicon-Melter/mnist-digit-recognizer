import numpy as np
import pytest

from mnist_digit.ensemble import select
from mnist_digit.evaluate import confusion, expected_calibration_error, summarize, wilson_interval


def onehot(labels, conf=1.0, k=10):
    p = np.full((len(labels), k), (1 - conf) / (k - 1))
    p[np.arange(len(labels)), labels] = conf
    return p


def test_perfect_confident_predictions():
    y = np.arange(10).repeat(10)
    m = summarize(onehot(y, 1.0), y)
    assert m["errors"] == 0 and m["accuracy"] == 1
    assert m["ece"] == pytest.approx(0) and m["brier"] == pytest.approx(0)


def test_ece_of_overconfident_model():
    # 90% confident, 50% right -> ECE 0.4
    y = np.zeros(100, int)
    pred = np.where(np.arange(100) < 50, 0, 1)
    ece, _ = expected_calibration_error(onehot(pred, 0.9), y)
    assert ece == pytest.approx(0.4)


def test_confusion_counts():
    cm = confusion(np.array([1, 1, 7, 7]), np.array([1, 7, 7, 1]))
    assert cm[1, 1] == cm[1, 7] == cm[7, 7] == cm[7, 1] == 1 and cm.sum() == 4


def test_wilson_interval_brackets_rate_and_stays_in_bounds():
    lo, hi = wilson_interval(18, 7000)
    assert lo < 18 / 7000 < hi
    assert wilson_interval(0, 100)[0] == 0.0


def _runs():
    y = np.arange(10).repeat(20)
    rng = np.random.default_rng(0)
    runs = {}
    for i, n_wrong in enumerate([2, 5, 9, 30]):
        labels = y.copy()
        flip = rng.choice(len(y), n_wrong, replace=False)
        labels[flip] = (labels[flip] + 1) % 10
        runs[f"m{i}"] = onehot(labels, 0.8)
    return runs, y


def test_select_rules():
    runs, y = _runs()
    assert select(runs, y, "all") == list(runs)
    assert select(runs, y, "top-k", k=2) == ["m0", "m1"]
    greedy = select(runs, y, "greedy")
    assert greedy[0] == "m0" and len(set(greedy)) == len(greedy)

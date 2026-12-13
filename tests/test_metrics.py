import numpy as np

from scamshield.metrics import binary_report, pick_threshold, pick_unsure_low


def test_binary_report_hand_made_example():
    r = binary_report([1, 1, 0, 0, 1], [1, 0, 0, 1, 1])
    assert (r["true_positives"], r["false_negatives"], r["false_positives"], r["true_negatives"]) == (2, 1, 1, 1)
    assert r["precision"] == round(2 / 3, 4) and r["recall"] == round(2 / 3, 4)


def test_binary_report_with_no_predicted_positives_does_not_crash():
    r = binary_report([1, 0], [0, 0])
    assert r["precision"] == 0.0 and r["recall"] == 0.0


def test_pick_threshold_is_a_probability_and_separates_clean_data():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = pick_threshold(y, p)
    assert 0 <= t <= 1 and 0.3 < t <= 0.7


def test_pick_unsure_low_stays_between_half_threshold_and_threshold():
    y = np.array([0] * 20 + [1] * 5)
    p = np.concatenate([np.linspace(0.0, 0.3, 20), np.linspace(0.6, 0.9, 5)])
    low = pick_unsure_low(y, p, threshold=0.5)
    assert 0.25 <= low <= 0.5


def test_pick_unsure_low_without_safe_examples():
    assert pick_unsure_low([1, 1], [0.9, 0.8], threshold=0.6) == 0.3


def test_pick_threshold_respects_sample_weight():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.55, 0.5, 0.7, 0.8, 0.9])
    plain = pick_threshold(y, p)
    heavy_safe = pick_threshold(y, p, sample_weight=[1, 1, 1, 50, 1, 1, 1, 1])  # the 0.55 safe row matters a lot
    assert heavy_safe > plain


def test_weighted_unsure_low_stays_in_range():
    y = np.array([0] * 10 + [1] * 3)
    p = np.concatenate([np.linspace(0.0, 0.4, 10), [0.7, 0.8, 0.9]])
    low = pick_unsure_low(y, p, threshold=0.6, sample_weight=np.ones(13))
    assert 0.3 <= low <= 0.6
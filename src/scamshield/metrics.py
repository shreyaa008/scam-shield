"""Shared evaluation helpers used by the text classifier, BERT and the image detector."""
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)


def pick_threshold(y_true, probabilities, beta: float = 2.0, sample_weight=None) -> float:
    """Choose the probability cut-off that maximises F-beta on VALIDATION data.

    beta = 2 weights recall more than precision, because a missed scam costs more
    than a false alarm. beta = 1 would be the ordinary F1 score.

    sample_weight: optional importance of each validation row. We use it so that our own Indian
    examples count more than the (mostly British) public SMS rows when the threshold is chosen.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities, sample_weight=sample_weight)
    precision, recall = precision[:-1], recall[:-1]  # one value fewer than there are thresholds
    denominator = np.maximum(beta**2 * precision + recall, 1e-9)
    fbeta = (1 + beta**2) * precision * recall / denominator
    return float(thresholds[int(np.argmax(fbeta))])


def pick_unsure_low(y_true, probabilities, threshold: float, safe_quantile: float = 0.90, sample_weight=None) -> float:
    """Lower edge of the "unsure" band, chosen on VALIDATION data.

    A message is "unsure" when its score is between this value and the scam threshold.
    We start the band just above what 90% of known-safe validation messages score, so
    only about 10% of safe messages ever fall into "unsure". The band never starts below
    half the threshold and never above the threshold itself.
    """
    probabilities = np.asarray(probabilities)
    is_safe = np.asarray(y_true) == 0
    safe_scores = probabilities[is_safe]
    if len(safe_scores) == 0:
        return float(threshold * 0.5)
    if sample_weight is None:
        low = float(np.quantile(safe_scores, safe_quantile))
    else:  # weighted quantile: sort the scores and walk up until the weights add up to the quantile
        weights = np.asarray(sample_weight, dtype=float)[is_safe]
        order = np.argsort(safe_scores)
        cumulative = np.cumsum(weights[order]) / weights.sum()
        low = float(safe_scores[order][min(np.searchsorted(cumulative, safe_quantile), len(order) - 1)])
    return float(min(threshold, max(low, threshold * 0.5)))


def binary_report(y_true, y_pred) -> dict:
    """Precision, recall, F1 for the positive class, plus the confusion matrix.

    Confusion matrix layout: [[true_neg, false_pos], [false_neg, true_pos]].
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }
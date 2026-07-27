"""
Classification and calibration metrics, dependency-free (numpy only).

Deliberately not sklearn: these run inside the evaluation report, and the
formulas being visible is worth more here than the convenience.
"""

from __future__ import annotations

from collections import Counter

import numpy as np


def confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]) -> np.ndarray:
    index = {l: i for i, l in enumerate(labels)}
    M = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y_true, y_pred):
        if t in index and p in index:
            M[index[t], index[p]] += 1
    return M


def per_class_prf(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    out = {}
    for label in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == label and p == label)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != label and p == label)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == label and p != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[label] = {"precision": precision, "recall": recall, "f1": f1,
                      "support": tp + fn}
    return out


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def macro_f1(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    prf = per_class_prf(y_true, y_pred, labels)
    return float(np.mean([prf[l]["f1"] for l in labels]))


def balanced_accuracy(y_true: list[str], y_pred: list[str], labels: list[str]) -> float:
    """Mean per-class recall. Immune to class imbalance, unlike raw accuracy."""
    prf = per_class_prf(y_true, y_pred, labels)
    recalls = [prf[l]["recall"] for l in labels if prf[l]["support"] > 0]
    return float(np.mean(recalls)) if recalls else 0.0


def expected_calibration_error(
    confidences: list[float], correct: list[bool], n_bins: int = 10
) -> tuple[float, list]:
    """
    ECE: mean gap between stated confidence and observed accuracy.

    This matters more than accuracy for THIS project. f1 and f4 consume model
    PROBABILITIES, not labels -- phi feeds a weighted average and the sentiment
    distribution feeds a divergence. A model that is 95% confident but right 70%
    of the time will produce a Trust Score that is confidently wrong, and no
    amount of correct argmax fixes that.
    """
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correct, dtype=bool)
    if conf.size == 0:
        return 0.0, []

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    table = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        n = int(mask.sum())
        if n == 0:
            continue
        avg_conf = float(conf[mask].mean())
        acc = float(corr[mask].mean())
        ece += (n / conf.size) * abs(avg_conf - acc)
        table.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": n,
                      "confidence": avg_conf, "accuracy": acc,
                      "gap": avg_conf - acc})
    return float(ece), table


def format_confusion(M: np.ndarray, labels: list[str]) -> str:
    width = max(9, max(len(l) for l in labels) + 1)
    header = " " * (width + 2) + "".join(f"{l[:8]:>9}" for l in labels) + "   <- predicted"
    lines = [header]
    for i, label in enumerate(labels):
        row = f"  {label:<{width}}" + "".join(f"{M[i, j]:>9}" for j in range(len(labels)))
        lines.append(row)
    return "\n".join(lines)


def majority_baseline(y_true: list[str]) -> tuple[str, float]:
    """
    The number every model must beat.

    Reporting 0.87 accuracy is meaningless if predicting the majority class
    scores 0.85. This is the first thing an examiner should be shown.
    """
    if not y_true:
        return "", 0.0
    label, count = Counter(y_true).most_common(1)[0]
    return label, count / len(y_true)

"""Classification and robustness evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score


def compute_majority_baseline(y_true: np.ndarray) -> dict[str, Any]:
    """Compute always-predict-majority-class accuracy for an imbalanced label array."""
    y_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if y_arr.size == 0:
        return {"majority_class": None, "majority_baseline": 0.0}
    values, counts = np.unique(y_arr, return_counts=True)
    best_idx = int(np.argmax(counts))
    return {
        "majority_class": int(values[best_idx]),
        "majority_baseline": float(counts[best_idx] / y_arr.size),
    }


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob_pos: np.ndarray,
    y_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute accuracy, balanced accuracy, ROC-AUC, and majority baseline.

    Args:
        y_true: Ground-truth binary labels (0 = Normal, 1 = Pneumonia).
        y_prob_pos: Predicted probability of the positive class (1 = Pneumonia).
        y_pred: Optional discrete predicted class labels; derived via >= 0.5 if omitted.
    """
    y_true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_prob_arr = np.asarray(y_prob_pos, dtype=np.float64).reshape(-1)
    if y_pred is None:
        y_pred_arr = (y_prob_arr >= 0.5).astype(np.int64)
    else:
        y_pred_arr = np.asarray(y_pred, dtype=np.int64).reshape(-1)

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))
    majority = compute_majority_baseline(y_true_arr)

    if np.unique(y_true_arr).size >= 2:
        auc: float | None = float(roc_auc_score(y_true_arr, y_prob_arr))
    else:
        auc = None

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(x) for x in cm.ravel())

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "roc_auc": auc,
        "majority_baseline": majority["majority_baseline"],
        "majority_class": majority["majority_class"],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_samples": int(y_true_arr.size),
    }

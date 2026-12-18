"""Classification, perturbation, and image-quality evaluation metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    roc_auc_score,
)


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


def _to_2d_float64(img: np.ndarray | torch.Tensor) -> np.ndarray:
    """Convert a (1, H, W) or (H, W) [0, 1] array/tensor to 2D float64 ndarray."""
    if isinstance(img, torch.Tensor):
        arr = img.detach().cpu().numpy()
    else:
        arr = np.asarray(img)
    arr2d = np.squeeze(arr).astype(np.float64)
    if arr2d.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image after squeeze, got shape {arr2d.shape}.")
    return arr2d


def compute_perturbation_metrics(
    clean: np.ndarray | torch.Tensor,
    adv: np.ndarray | torch.Tensor,
    eps_255: float | None = None,
    change_tol: float = 1e-6,
) -> dict[str, Any]:
    """Compute exact L-inf, L2, MAE, % changed pixels, SSIM, PSNR, and 8-bit survival."""
    clean_2d = _to_2d_float64(clean)
    adv_2d = _to_2d_float64(adv)
    if clean_2d.shape != adv_2d.shape:
        raise ValueError(f"Shape mismatch: clean {clean_2d.shape} vs adv {adv_2d.shape}.")

    delta = adv_2d - clean_2d
    abs_delta = np.abs(delta)

    linf_01 = float(np.max(abs_delta))
    l2_01 = float(np.linalg.norm(delta))
    mae_01 = float(np.mean(abs_delta))
    mse_01 = float(np.mean(delta**2))

    n_pixels = int(delta.size)
    changed_mask = abs_delta > change_tol
    n_changed = int(np.sum(changed_mask))
    pct_changed = 100.0 * float(n_changed) / float(max(n_pixels, 1))

    if mse_01 == 0.0:
        psnr_db = float("inf")
        ssim_val = 1.0
    else:
        psnr_db = float(peak_signal_noise_ratio(clean_2d, adv_2d, data_range=1.0))
        min_dim = min(clean_2d.shape)
        win_size = min(7, min_dim)
        if win_size % 2 == 0:
            win_size = max(3, win_size - 1)
        ssim_val = float(
            structural_similarity(clean_2d, adv_2d, data_range=1.0, win_size=win_size)
        )

    clean_u8 = np.clip(np.rint(clean_2d * 255.0), 0, 255).astype(np.uint8)
    adv_u8 = np.clip(np.rint(adv_2d * 255.0), 0, 255).astype(np.uint8)
    u8_changed = int(np.sum(clean_u8 != adv_u8))
    uint8_survived_pct = (100.0 * float(u8_changed) / float(n_changed)) if n_changed > 0 else 100.0

    return {
        "linf_01": linf_01,
        "linf_255": linf_01 * 255.0,
        "eps_budget_255": float(eps_255) if eps_255 is not None else None,
        "l2_01": l2_01,
        "l2_255": l2_01 * 255.0,
        "mae_01": mae_01,
        "mae_255": mae_01 * 255.0,
        "n_pixels": n_pixels,
        "n_changed": n_changed,
        "pct_changed": pct_changed,
        "ssim": ssim_val,
        "psnr_db": psnr_db,
        "uint8_changed_pixels": u8_changed,
        "uint8_survived_pct": uint8_survived_pct,
    }

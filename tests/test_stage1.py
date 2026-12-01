"""Stage 1 unit tests for data metrics, seeding, and 1-channel ResNet-18."""

from __future__ import annotations

import numpy as np
import torch

from src.metrics import compute_classification_metrics, compute_majority_baseline
from src.models import build_resnet18_1ch
from src.utils import get_device, set_seed


def test_majority_baseline_manual() -> None:
    """Majority baseline should match manual fraction of the most frequent class."""
    y_true = np.array([1, 1, 1, 0])
    result = compute_majority_baseline(y_true)
    assert result["majority_class"] == 1
    assert np.isclose(result["majority_baseline"], 0.75)


def test_classification_metrics_manual() -> None:
    """Accuracy, balanced accuracy, AUC, and confusion counts match manual values."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.9])  # preds: [0, 1, 0, 1] -> 2/4 correct
    metrics = compute_classification_metrics(y_true, y_prob)

    assert np.isclose(metrics["accuracy"], 0.5)
    assert np.isclose(metrics["balanced_accuracy"], 0.5)
    assert np.isclose(metrics["majority_baseline"], 0.5)
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert metrics["roc_auc"] is not None and 0.0 <= metrics["roc_auc"] <= 1.0


def test_resnet18_1ch_shapes_and_eval_probabilities() -> None:
    """Model accepts [0, 1] 1-channel inputs at multiple sizes and outputs valid probs."""
    set_seed(42)
    device = get_device()
    assert device.type in {"cpu", "cuda", "mps"}

    model = build_resnet18_1ch(num_classes=2, in_channels=1).eval()
    for size in (28, 64):
        x = torch.rand(2, 1, size, size)
        with torch.no_grad():
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
        assert logits.shape == (2, 2)
        assert torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-5)
        assert bool((probs >= 0.0).all() and (probs <= 1.0).all())

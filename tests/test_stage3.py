"""Stage 3 unit tests for PGD adversarial training, strong PGD restarts, and seed aggregation."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.aggregate_seeds import aggregate_seed_results
from scripts.train import train_one_epoch
from src.attacks import eps_255_to_float, generate_adversarial_examples
from src.models import build_resnet18_1ch
from src.utils import set_seed


def test_strong_pgd_restarts_bounds_and_eval_mode() -> None:
    """50-step multi-restart PGD must respect L-inf, [0, 1], and eval() mode."""
    set_seed(42)
    model = build_resnet18_1ch()
    model.train()  # Verify strong attack switches model to eval().

    observed_training: list[bool] = []
    handle = model.backbone.bn1.register_forward_hook(
        lambda mod, _inp, _out: observed_training.append(mod.training)
    )
    try:
        images = torch.rand(3, 1, 28, 28)
        labels = torch.tensor([0, 1, 1], dtype=torch.long)
        adv = generate_adversarial_examples(
            model=model,
            images=images,
            labels=labels,
            attack_name="pgd_strong",
            eps_255=4,
            steps=5,
            restarts=2,
        )
    finally:
        handle.remove()

    assert len(observed_training) > 0
    assert all(flag is False for flag in observed_training)
    assert float((adv - images).abs().max().item()) <= eps_255_to_float(4) + 1e-6
    assert float(adv.min().item()) >= 0.0
    assert float(adv.max().item()) <= 1.0


def test_adversarial_training_epoch_updates_weights() -> None:
    """One epoch of --mode adv training runs cleanly and updates model weights."""
    set_seed(11)
    model = build_resnet18_1ch()
    before = [p.detach().clone() for p in model.parameters()]

    x = torch.rand(6, 1, 28, 28)
    y = torch.tensor([0, 1, 0, 1, 1, 0], dtype=torch.long)
    loader = DataLoader(TensorDataset(x, y), batch_size=3, shuffle=False)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    loss = train_one_epoch(
        model=model,
        loader=loader,
        optimizer=optimizer,
        criterion=criterion,
        device=torch.device("cpu"),
        mode="adv",
        eps_255=4.0,
        pgd_steps=2,
    )

    assert np.isfinite(loss)
    changed = any(
        not torch.equal(p0, p1) for p0, p1 in zip(before, model.parameters(), strict=True)
    )
    assert changed


def test_aggregate_seed_results_manual_mean_std() -> None:
    """Seed aggregator must compute exact sample mean and ddof=1 std."""
    r1 = {
        "dataset": "PneumoniaMNIST",
        "split": "test",
        "image_size": 28,
        "n_test": 100,
        "majority_baseline": 0.6,
        "majority_class": "Pneumonia",
        "epsilons_255": [4],
        "pgd_steps": 20,
        "models": {
            "natural": {
                "seed": 42,
                "train_time_sec": 10.0,
                "clean": {"accuracy": 0.80, "balanced_accuracy": 0.70, "roc_auc": 0.90},
                "attacks": {
                    "pgd": {
                        "4": {"accuracy": 0.20, "balanced_accuracy": 0.25, "roc_auc": 0.30}
                    }
                },
            }
        },
    }
    r2 = {
        "dataset": "PneumoniaMNIST",
        "split": "test",
        "image_size": 28,
        "n_test": 100,
        "majority_baseline": 0.6,
        "majority_class": "Pneumonia",
        "epsilons_255": [4],
        "pgd_steps": 20,
        "models": {
            "natural": {
                "seed": 123,
                "train_time_sec": 14.0,
                "clean": {"accuracy": 0.90, "balanced_accuracy": 0.80, "roc_auc": 0.94},
                "attacks": {
                    "pgd": {
                        "4": {"accuracy": 0.30, "balanced_accuracy": 0.35, "roc_auc": 0.40}
                    }
                },
            }
        },
    }

    summary = aggregate_seed_results([r1, r2])
    nat = summary["models"]["natural"]
    assert nat["n_seeds"] == 2
    assert np.isclose(nat["clean"]["accuracy"]["mean"], 0.85)
    assert np.isclose(nat["clean"]["accuracy"]["std"], np.std([0.80, 0.90], ddof=1))
    assert np.isclose(nat["attacks"]["pgd"]["4"]["roc_auc"]["mean"], 0.35)
    assert np.isclose(nat["train_time_sec"]["mean"], 12.0)

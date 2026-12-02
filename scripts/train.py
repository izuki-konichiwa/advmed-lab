"""Train a 1-channel ResNet-18 classifier on PneumoniaMNIST."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Allow running directly as `python scripts/train.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import CLASS_NAMES, get_dataloaders, get_dataset_metadata  # noqa: E402
from src.metrics import compute_classification_metrics  # noqa: E402
from src.models import build_resnet18_1ch, save_checkpoint  # noqa: E402
from src.utils import ensure_dir, get_device, save_json, set_seed  # noqa: E402


@torch.no_grad()
def evaluate_clean(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, object]:
    """Evaluate a classifier on clean images and return classification metrics."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        all_labels.append(labels.numpy())
        all_probs.append(probs[:, 1].cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_prob_pos = np.concatenate(all_probs)
    y_pred = np.concatenate(all_preds)
    return compute_classification_metrics(y_true=y_true, y_prob_pos=y_prob_pos, y_pred=y_pred)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one natural training epoch and return mean cross-entropy loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size

    return total_loss / max(total_samples, 1)


def parse_args() -> argparse.Namespace:
    """Parse command-line options for training."""
    parser = argparse.ArgumentParser(description="Train PneumoniaMNIST ResNet-18 classifier.")
    parser.add_argument(
        "--mode",
        choices=("natural", "adv"),
        default="natural",
        help="Training mode ('adv' is implemented in Stage 3).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick CPU sanity mode (2 epochs on a small deterministic subset).",
    )
    parser.add_argument("--image-size", type=int, default=28, help="Square input resolution.")
    parser.add_argument("--batch-size", type=int, default=128, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--output-dir", type=str, default="models", help="Checkpoint directory.")
    parser.add_argument(
        "--results-dir", type=str, default="results", help="Metrics JSON directory."
    )
    return parser.parse_args()


def main() -> None:
    """Entry point for training and evaluating a PneumoniaMNIST model."""
    args = parse_args()
    if args.mode == "adv":
        raise NotImplementedError("Adversarial training will be added in Stage 3.")

    set_seed(args.seed)
    device = get_device()
    epochs = 2 if args.quick else args.epochs

    print(
        f"Device: {device} | Mode: {args.mode} | Quick: {args.quick} | "
        f"Epochs: {epochs} | Seed: {args.seed}"
    )
    loaders, summaries = get_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        quick=args.quick,
        seed=args.seed,
        download=True,
    )

    dataset_meta = get_dataset_metadata()
    print(f"Dataset: {dataset_meta['name']} | License: {dataset_meta['license']}")
    for split, info in summaries.items():
        print(
            f"  Split {split:5s}: n={info['total']:4d}, "
            f"counts={info['class_counts']}, "
            f"majority_baseline={info['majority_baseline_accuracy']:.4f} "
            f"({info['majority_class_name']})"
        )

    model = build_resnet18_1ch(num_classes=len(CLASS_NAMES), in_channels=1).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_val_bal_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(model, loaders["train"], optimizer, criterion, device)
        val_metrics = evaluate_clean(model, loaders["val"], device)
        scheduler.step()

        val_bal_acc = float(val_metrics["balanced_accuracy"])
        if val_bal_acc >= best_val_bal_acc:
            best_val_bal_acc = val_bal_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_balanced_accuracy": val_bal_acc,
                "val_roc_auc": float(val_metrics["roc_auc"] or 0.0),
            }
        )
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_bal_acc={val_bal_acc:.4f} | "
            f"val_auc={val_metrics['roc_auc']:.4f}"
        )

    train_time_sec = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_metrics = evaluate_clean(model, loaders["test"], device)
    print("\n--- Final Test Evaluation (Best Val Balanced Accuracy Checkpoint) ---")
    print(f"Training time     : {train_time_sec:.2f}s")
    print(f"Test Clean Acc    : {test_metrics['accuracy']:.4f}")
    print(f"Majority Baseline : {test_metrics['majority_baseline']:.4f}")
    print(f"Balanced Accuracy : {test_metrics['balanced_accuracy']:.4f}")
    print(f"ROC-AUC           : {test_metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix  : {test_metrics['confusion_matrix']}")

    tag = "quick_" if args.quick else ""
    ckpt_name = f"resnet18_{args.mode}_{tag}img{args.image_size}_seed{args.seed}.pt"
    ckpt_path = ensure_dir(args.output_dir) / ckpt_name
    metadata = {
        "mode": args.mode,
        "quick": args.quick,
        "epochs": epochs,
        "image_size": args.image_size,
        "seed": args.seed,
        "num_classes": len(CLASS_NAMES),
        "in_channels": 1,
        "norm_mean": 0.5,
        "norm_std": 0.5,
        "train_time_sec": round(train_time_sec, 3),
        "dataset_license": dataset_meta["license"],
        "split_summaries": summaries,
        "test_metrics": test_metrics,
        "history": history,
    }
    save_checkpoint(model, ckpt_path, metadata=metadata)
    summary_path = ensure_dir(args.results_dir) / f"train_{args.mode}_{tag}seed{args.seed}.json"
    save_json(metadata, summary_path)
    print(f"\nSaved checkpoint -> {ckpt_path}")
    print(f"Saved train log  -> {summary_path}")


if __name__ == "__main__":
    main()

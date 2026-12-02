"""Train a 1-channel ResNet-18 classifier (natural or PGD adv) on PneumoniaMNIST."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# Allow running directly as `python scripts/train.py` from repo root.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.attacks import generate_adversarial_examples
from src.data import CLASS_NAMES, get_dataloaders, get_dataset_metadata
from src.metrics import compute_classification_metrics
from src.models import build_resnet18_1ch, save_checkpoint
from src.utils import ensure_dir, get_device, save_json, set_seed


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


def evaluate_pgd_val(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    eps_255: float,
    pgd_steps: int,
) -> dict[str, object]:
    """Evaluate validation robustness under PGD during adversarial training."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []

    for images, labels in loader:
        images = images.to(device)
        labels_dev = labels.to(device, dtype=torch.long)
        adv_images = generate_adversarial_examples(
            model=model,
            images=images,
            labels=labels_dev,
            attack_name="pgd",
            eps_255=eps_255,
            steps=pgd_steps,
            random_start=True,
        )
        with torch.no_grad():
            probs = torch.softmax(model(adv_images), dim=1)
            preds = torch.argmax(probs, dim=1)

        all_labels.append(labels.numpy())
        all_probs.append(probs[:, 1].cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    return compute_classification_metrics(
        y_true=np.concatenate(all_labels),
        y_prob_pos=np.concatenate(all_probs),
        y_pred=np.concatenate(all_preds),
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mode: str = "natural",
    eps_255: float = 4.0,
    pgd_steps: int = 7,
) -> float:
    """Run one natural or PGD adversarial training epoch and return mean loss."""
    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        if mode == "adv":
            # Craft PGD examples in eval() so BatchNorm statistics stay clean.
            train_inputs = generate_adversarial_examples(
                model=model,
                images=images,
                labels=labels,
                attack_name="pgd",
                eps_255=eps_255,
                steps=pgd_steps,
                random_start=True,
            )
        else:
            train_inputs = images

        model.train()
        optimizer.zero_grad()
        logits = model(train_inputs)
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
        help="Training mode: natural (clean) or adv (PGD adversarial training).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs.")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick CPU sanity mode (2 epochs on a small deterministic subset).",
    )
    parser.add_argument(
        "--eps",
        type=float,
        default=4.0,
        help="Adversarial training L-inf epsilon in /255 units (used when --mode adv).",
    )
    parser.add_argument(
        "--pgd-steps",
        type=int,
        default=7,
        help="Number of PGD steps during adversarial training (recommended 5-7).",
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


def _format_eps_tag(eps: float) -> str:
    """Format epsilon cleanly for checkpoint and log filenames."""
    return str(int(eps)) if float(eps).is_integer() else str(eps).replace(".", "p")


def main() -> None:
    """Entry point for training and evaluating a PneumoniaMNIST model."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    epochs = 2 if args.quick else args.epochs

    adv_desc = f" | eps={args.eps}/255 | pgd_steps={args.pgd_steps}" if args.mode == "adv" else ""
    print(
        f"Device: {device} | Mode: {args.mode}{adv_desc} | Quick: {args.quick} | "
        f"Epochs: {epochs} | Seed: {args.seed}",
        flush=True,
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
    print(f"Dataset: {dataset_meta['name']} | License: {dataset_meta['license']}", flush=True)
    for split, info in summaries.items():
        print(
            f"  Split {split:5s}: n={info['total']:4d}, "
            f"counts={info['class_counts']}, "
            f"majority_baseline={info['majority_baseline_accuracy']:.4f} "
            f"({info['majority_class_name']})",
            flush=True,
        )

    model = build_resnet18_1ch(num_classes=len(CLASS_NAMES), in_channels=1).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    start_time = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            mode=args.mode,
            eps_255=args.eps,
            pgd_steps=args.pgd_steps,
        )
        val_metrics = evaluate_clean(model, loaders["val"], device)
        scheduler.step()

        val_bal_acc = float(val_metrics["balanced_accuracy"])
        epoch_record: dict[str, float] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_accuracy": float(val_metrics["accuracy"]),
            "val_balanced_accuracy": val_bal_acc,
            "val_roc_auc": float(val_metrics["roc_auc"] or 0.0),
        }

        if args.mode == "adv":
            val_adv = evaluate_pgd_val(
                model, loaders["val"], device, eps_255=args.eps, pgd_steps=args.pgd_steps
            )
            val_adv_bal = float(val_adv["balanced_accuracy"])
            epoch_record["val_adv_accuracy"] = float(val_adv["accuracy"])
            epoch_record["val_adv_balanced_accuracy"] = val_adv_bal
            selection_score = 0.5 * val_bal_acc + 0.5 * val_adv_bal
            adv_msg = f" | val_adv_bal={val_adv_bal:.4f}"
        else:
            selection_score = val_bal_acc
            adv_msg = ""

        if selection_score >= best_score:
            best_score = selection_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        history.append(epoch_record)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | loss={train_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_bal_acc={val_bal_acc:.4f} | "
            f"val_auc={val_metrics['roc_auc']:.4f}{adv_msg}",
            flush=True,
        )

    train_time_sec = time.perf_counter() - start_time
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    test_metrics = evaluate_clean(model, loaders["test"], device)
    print("\n--- Final Test Evaluation (Best Validation Checkpoint) ---")
    print(f"Training time     : {train_time_sec:.2f}s")
    print(f"Test Clean Acc    : {test_metrics['accuracy']:.4f}")
    print(f"Majority Baseline : {test_metrics['majority_baseline']:.4f}")
    print(f"Balanced Accuracy : {test_metrics['balanced_accuracy']:.4f}")
    print(f"ROC-AUC           : {test_metrics['roc_auc']:.4f}")
    print(f"Confusion Matrix  : {test_metrics['confusion_matrix']}")

    tag = "quick_" if args.quick else ""
    eps_part = f"eps{_format_eps_tag(args.eps)}_" if args.mode == "adv" else ""
    ckpt_name = f"resnet18_{args.mode}_{eps_part}{tag}img{args.image_size}_seed{args.seed}.pt"
    ckpt_path = ensure_dir(args.output_dir) / ckpt_name
    metadata = {
        "mode": args.mode,
        "quick": args.quick,
        "epochs": epochs,
        "image_size": args.image_size,
        "seed": args.seed,
        "train_eps_255": args.eps if args.mode == "adv" else None,
        "train_pgd_steps": args.pgd_steps if args.mode == "adv" else None,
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
    summary_name = f"train_{args.mode}_{eps_part}{tag}seed{args.seed}.json"
    summary_path = ensure_dir(args.results_dir) / summary_name
    save_json(metadata, summary_path)
    print(f"\nSaved checkpoint -> {ckpt_path}")
    print(f"Saved train log  -> {summary_path}")


if __name__ == "__main__":
    main()

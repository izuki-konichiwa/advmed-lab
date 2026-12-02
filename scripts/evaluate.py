"""Evaluate trained PneumoniaMNIST classifiers on clean and adversarial inputs."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.attacks import (  # noqa: E402
    DEFAULT_EPSILONS_255,
    EVAL_PGD_STEPS,
    generate_adversarial_examples,
)
from src.data import get_dataloaders  # noqa: E402
from src.metrics import compute_classification_metrics  # noqa: E402
from src.models import load_checkpoint  # noqa: E402
from src.utils import get_device, save_json, set_seed  # noqa: E402


def evaluate_model_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    attack_name: str | None = None,
    eps_255: float = 0.0,
    pgd_steps: int = EVAL_PGD_STEPS,
) -> dict[str, Any]:
    """Evaluate a model on clean or attacked batches from a DataLoader."""
    model.eval()
    all_labels: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    max_observed_linf = 0.0

    for images, labels in loader:
        images = images.to(device)
        labels_dev = labels.to(device, dtype=torch.long)

        if attack_name is not None and eps_255 > 0:
            eval_images = generate_adversarial_examples(
                model=model,
                images=images,
                labels=labels_dev,
                attack_name=attack_name,
                eps_255=eps_255,
                steps=pgd_steps,
            )
            batch_linf = float((eval_images - images).abs().max().item())
            max_observed_linf = max(max_observed_linf, batch_linf)
        else:
            eval_images = images

        with torch.no_grad():
            logits = model(eval_images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

        all_labels.append(labels.numpy())
        all_probs.append(probs[:, 1].cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    metrics = compute_classification_metrics(
        y_true=np.concatenate(all_labels),
        y_prob_pos=np.concatenate(all_probs),
        y_pred=np.concatenate(all_preds),
    )
    metrics["max_linf"] = max_observed_linf
    return metrics


def evaluate_checkpoint(
    ckpt_path: Path,
    loader: DataLoader,
    device: torch.device,
    epsilons_255: tuple[int, ...],
    pgd_steps: int,
) -> dict[str, Any]:
    """Run clean, FGSM, and PGD evaluation across all epsilons for one checkpoint."""
    model, metadata = load_checkpoint(ckpt_path, device=device)
    clean_metrics = evaluate_model_on_loader(model, loader, device, attack_name=None)

    attacks_out: dict[str, dict[str, Any]] = {"fgsm": {}, "pgd": {}}
    for attack_name in ("fgsm", "pgd"):
        for eps in epsilons_255:
            t0 = time.perf_counter()
            res = evaluate_model_on_loader(
                model=model,
                loader=loader,
                device=device,
                attack_name=attack_name,
                eps_255=float(eps),
                pgd_steps=pgd_steps,
            )
            dt = time.perf_counter() - t0
            attacks_out[attack_name][str(eps)] = res
            print(
                f"  {attack_name.upper():4s} eps={eps}/255 | "
                f"acc={res['accuracy']:.4f} | bal_acc={res['balanced_accuracy']:.4f} | "
                f"auc={res['roc_auc']:.4f} | max_linf={res['max_linf']:.6f} ({dt:.1f}s)",
                flush=True,
            )

    return {
        "checkpoint": str(ckpt_path.as_posix()),
        "seed": metadata.get("seed"),
        "mode": metadata.get("mode"),
        "quick_trained": metadata.get("quick", False),
        "epochs": metadata.get("epochs"),
        "train_time_sec": metadata.get("train_time_sec"),
        "clean": clean_metrics,
        "attacks": attacks_out,
    }


def _find_default_checkpoint(models_dir: Path, prefix: str) -> Path | None:
    """Prefer full trained checkpoint over quick checkpoint when auto-discovering."""
    candidates = sorted(models_dir.glob(f"{prefix}*.pt"))
    if not candidates:
        return None
    non_quick = [p for p in candidates if "quick" not in p.name]
    return non_quick[0] if non_quick else candidates[0]


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for adversarial evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate PneumoniaMNIST models against FGSM/PGD.")
    parser.add_argument(
        "--natural-ckpt", type=str, default=None, help="Path to natural checkpoint."
    )
    parser.add_argument(
        "--adv-ckpt", type=str, default=None, help="Path to adv-trained checkpoint."
    )
    parser.add_argument("--image-size", type=int, default=28, help="Square image resolution.")
    parser.add_argument("--batch-size", type=int, default=128, help="Evaluation batch size.")
    parser.add_argument("--pgd-steps", type=int, default=EVAL_PGD_STEPS, help="PGD iterations.")
    parser.add_argument(
        "--epsilons",
        type=int,
        nargs="+",
        default=list(DEFAULT_EPSILONS_255),
        help="Epsilon values in /255 units.",
    )
    parser.add_argument("--quick", action="store_true", help="Evaluate on quick subset only.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--data-dir", type=str, default="data", help="Dataset directory.")
    parser.add_argument("--output", type=str, default="results/results.json", help="Output JSON.")
    return parser.parse_args()


def main() -> None:
    """Run evaluation and write results/results.json."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    models_dir = Path("models")

    nat_ckpt = (
        Path(args.natural_ckpt)
        if args.natural_ckpt
        else _find_default_checkpoint(models_dir, "resnet18_natural")
    )
    adv_ckpt = (
        Path(args.adv_ckpt)
        if args.adv_ckpt
        else _find_default_checkpoint(models_dir, "resnet18_adv")
    )

    if nat_ckpt is None and adv_ckpt is None:
        raise FileNotFoundError(
            "No model checkpoints found in models/. Run scripts/train.py first."
        )

    loaders, summaries = get_dataloaders(
        data_dir=args.data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        quick=args.quick,
        seed=args.seed,
        download=False,
    )
    test_loader = loaders["test"]
    test_summary = summaries["test"]

    print(
        f"Evaluating on test split (n={test_summary['total']}, "
        f"majority_baseline={test_summary['majority_baseline_accuracy']:.4f}, "
        f"device={device})",
        flush=True,
    )

    results: dict[str, Any] = {
        "dataset": "PneumoniaMNIST",
        "split": "test",
        "image_size": args.image_size,
        "quick_eval": args.quick,
        "seed": args.seed,
        "n_test": test_summary["total"],
        "class_counts": test_summary["class_counts"],
        "majority_baseline": test_summary["majority_baseline_accuracy"],
        "majority_class": test_summary["majority_class_name"],
        "epsilons_255": [int(e) for e in args.epsilons],
        "pgd_steps": args.pgd_steps,
        "models": {},
    }

    eps_tuple = tuple(int(e) for e in args.epsilons)
    if nat_ckpt is not None and nat_ckpt.exists():
        print(f"\n[Model: natural] {nat_ckpt}")
        nat_res = evaluate_checkpoint(nat_ckpt, test_loader, device, eps_tuple, args.pgd_steps)
        print(
            f"  CLEAN        | acc={nat_res['clean']['accuracy']:.4f} | "
            f"bal_acc={nat_res['clean']['balanced_accuracy']:.4f} | "
            f"auc={nat_res['clean']['roc_auc']:.4f}"
        )
        results["models"]["natural"] = nat_res

    if adv_ckpt is not None and adv_ckpt.exists():
        print(f"\n[Model: adv_trained] {adv_ckpt}")
        adv_res = evaluate_checkpoint(adv_ckpt, test_loader, device, eps_tuple, args.pgd_steps)
        print(
            f"  CLEAN        | acc={adv_res['clean']['accuracy']:.4f} | "
            f"bal_acc={adv_res['clean']['balanced_accuracy']:.4f} | "
            f"auc={adv_res['clean']['roc_auc']:.4f}"
        )
        results["models"]["adv_trained"] = adv_res

    out_path = save_json(results, args.output)
    print(f"\nSaved evaluation report -> {out_path}")


if __name__ == "__main__":
    main()

"""Generate a pre-computed paired adversarial gallery with metadata JSON."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.attacks import DEFAULT_EPSILONS_255, EVAL_PGD_STEPS, generate_adversarial_examples
from src.data import CLASS_NAMES
from src.metrics import compute_perturbation_metrics
from src.models import load_checkpoint
from src.utils import ensure_dir, get_device, load_curated_test_samples, save_json, set_seed


def _save_tensor_png(img_tensor: torch.Tensor, path: Path) -> None:
    """Save a [0, 1] grayscale tensor as a lossless 8-bit PNG."""
    arr = img_tensor.detach().cpu().squeeze().numpy()
    arr_u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    ensure_dir(path.parent)
    Image.fromarray(arr_u8, mode="L").save(path, format="PNG")


def _select_checkpoint(models_dir: Path, preferred_name: str, fallback_glob: str) -> Path:
    """Pick full trained checkpoint if available, otherwise fall back cleanly."""
    preferred = models_dir / preferred_name
    if preferred.exists():
        return preferred
    candidates = sorted(models_dir.glob(fallback_glob))
    non_quick = [p for p in candidates if "quick" not in p.name]
    if non_quick:
        return non_quick[0]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"No checkpoint found in '{models_dir}' for '{preferred_name}'.")


@torch.no_grad()
def _predict(model: torch.nn.Module, x: torch.Tensor) -> tuple[int, float]:
    """Return (predicted_class_idx, confidence_in_0_1)."""
    model.eval()
    probs = torch.softmax(model(x), dim=1)[0]
    pred = int(torch.argmax(probs).item())
    return pred, float(probs[pred].item())


def build_gallery(
    models_dir: str | Path = "models",
    samples_path: str | Path = "assets/samples/pneumonia_test_samples_28.npz",
    out_dir: str | Path = "assets/gallery",
    per_class: int = 3,
    epsilons: tuple[int, ...] = DEFAULT_EPSILONS_255,
    pgd_steps: int = EVAL_PGD_STEPS,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate paired clean + FGSM/PGD gallery images across eps 1,2,4,8 and both models."""
    set_seed(seed)
    device = get_device()
    models_root = Path(models_dir)
    gallery_root = ensure_dir(out_dir)
    images_root = ensure_dir(gallery_root / "images")

    nat_ckpt = _select_checkpoint(
        models_root, "resnet18_natural_img28_seed42.pt", "resnet18_natural*.pt"
    )
    adv_ckpt = _select_checkpoint(
        models_root, "resnet18_adv_eps4_img28_seed42.pt", "resnet18_adv*.pt"
    )

    models: dict[str, torch.nn.Module] = {}
    checkpoints: dict[str, str] = {}
    for key, ckpt in (("natural", nat_ckpt), ("adv_trained", adv_ckpt)):
        model, _ = load_checkpoint(ckpt, device=device)
        model.eval()
        models[key] = model
        checkpoints[key] = ckpt.name

    images, labels, test_indices = load_curated_test_samples(samples_path=samples_path)

    # Pick balanced indices: first `per_class` Normal + first `per_class` Pneumonia.
    normal_pos = [i for i, lbl in enumerate(labels) if int(lbl) == 0][:per_class]
    pneumo_pos = [i for i, lbl in enumerate(labels) if int(lbl) == 1][:per_class]
    selected_positions = normal_pos + pneumo_pos

    samples_meta: list[dict[str, Any]] = []
    total_variants = 0

    for pos in selected_positions:
        true_idx = int(labels[pos])
        true_name = CLASS_NAMES[true_idx]
        test_idx = int(test_indices[pos])
        sample_id = f"sample_{pos + 1:02d}_test{test_idx:03d}"

        clean_t = (
            torch.from_numpy(images[pos])
            .unsqueeze(0)
            .unsqueeze(0)
            .to(device, dtype=torch.float32)
        )
        label_t = torch.tensor([true_idx], dtype=torch.long, device=device)

        clean_png = images_root / f"{sample_id}_clean.png"
        _save_tensor_png(clean_t[0], clean_png)

        clean_preds: dict[str, Any] = {}
        variants: dict[str, dict[str, dict[str, Any]]] = {}

        for model_key, model in models.items():
            c_pred, c_conf = _predict(model, clean_t)
            clean_preds[model_key] = {
                "pred_idx": c_pred,
                "pred_label": CLASS_NAMES[c_pred],
                "confidence": round(c_conf, 6),
                "correct": bool(c_pred == true_idx),
            }
            variants[model_key] = {"fgsm": {}, "pgd": {}}

            for atk in ("fgsm", "pgd"):
                for eps in epsilons:
                    adv_t = generate_adversarial_examples(
                        model=model,
                        images=clean_t,
                        labels=label_t,
                        attack_name=atk,
                        eps_255=float(eps),
                        steps=pgd_steps,
                    )
                    a_pred, a_conf = _predict(model, adv_t)
                    metrics = compute_perturbation_metrics(
                        clean_t[0], adv_t[0], eps_255=float(eps)
                    )
                    adv_png = images_root / f"{sample_id}_{model_key}_{atk}_eps{eps}.png"
                    _save_tensor_png(adv_t[0], adv_png)
                    total_variants += 1

                    variants[model_key][atk][str(eps)] = {
                        "image_path": adv_png.relative_to(gallery_root).as_posix(),
                        "pred_idx": a_pred,
                        "pred_label": CLASS_NAMES[a_pred],
                        "confidence": round(a_conf, 6),
                        "correct": bool(a_pred == true_idx),
                        "fooled": bool(c_pred == true_idx and a_pred != true_idx),
                        "metrics": {
                            "linf_255": round(metrics["linf_255"], 4),
                            "l2_255": round(metrics["l2_255"], 4),
                            "mae_255": round(metrics["mae_255"], 4),
                            "pct_changed": round(metrics["pct_changed"], 2),
                            "ssim": round(metrics["ssim"], 6),
                            "psnr_db": round(metrics["psnr_db"], 3),
                            "uint8_survived_pct": round(metrics["uint8_survived_pct"], 2),
                        },
                    }

        samples_meta.append(
            {
                "sample_id": sample_id,
                "sample_pos": pos,
                "test_index": test_idx,
                "true_idx": true_idx,
                "true_label": true_name,
                "clean_image_path": clean_png.relative_to(gallery_root).as_posix(),
                "clean_predictions": clean_preds,
                "variants": variants,
            }
        )

    metadata: dict[str, Any] = {
        "dataset": "PneumoniaMNIST",
        "epsilons_255": [int(e) for e in epsilons],
        "pgd_steps": pgd_steps,
        "checkpoints": checkpoints,
        "n_samples": len(samples_meta),
        "n_attacked_variants": total_variants,
        "samples": samples_meta,
    }
    save_json(metadata, gallery_root / "gallery_metadata.json")
    return metadata


def parse_args() -> argparse.Namespace:
    """Parse CLI options for paired gallery generation."""
    parser = argparse.ArgumentParser(description="Build pre-computed paired gallery assets.")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument(
        "--samples-path",
        type=str,
        default="assets/samples/pneumonia_test_samples_28.npz",
    )
    parser.add_argument("--out-dir", type=str, default="assets/gallery")
    parser.add_argument(
        "--per-class", type=int, default=3, help="Samples per class (3 => 6 total)."
    )
    parser.add_argument("--pgd-steps", type=int, default=EVAL_PGD_STEPS)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    """Run gallery generation and print summary statistics."""
    args = parse_args()
    meta = build_gallery(
        models_dir=args.models_dir,
        samples_path=args.samples_path,
        out_dir=args.out_dir,
        per_class=args.per_class,
        pgd_steps=args.pgd_steps,
        seed=args.seed,
    )
    print(
        f"Built paired gallery: {meta['n_samples']} samples, "
        f"{meta['n_attacked_variants']} attacked variants -> {args.out_dir}/gallery_metadata.json"
    )


if __name__ == "__main__":
    main()

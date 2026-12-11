"""Shared utilities for seeding, device selection, JSON/file I/O, and display rendering."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Auto-detect the best available compute device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist, returning Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(data: Any, path: str | Path) -> Path:
    """Write data to a UTF-8 JSON file with readable indentation."""
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return target


def load_json(path: str | Path) -> Any:
    """Load and parse a UTF-8 JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def tensor_to_display_array(image_tensor: torch.Tensor, scale: int = 8) -> np.ndarray:
    """Convert a (1, H, W) or (H, W) [0, 1] tensor to an upscaled RGB uint8 array.

    Uses nearest-neighbor scaling so low-resolution 28x28 medical thumbnails remain
    sharp without interpolation blur.
    """
    arr = image_tensor.detach().cpu().squeeze().numpy()
    arr_u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    pil_gray = Image.fromarray(arr_u8, mode="L").convert("RGB")
    if scale > 1:
        w, h = pil_gray.size
        pil_gray = pil_gray.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)
    return np.asarray(pil_gray)


def make_magnified_noise_array(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    scale: int = 8,
) -> tuple[np.ndarray, float, float]:
    """Render signed perturbation (adv - clean) as a high-contrast diverging heatmap.

    Blue indicates pixels darkened by the attack, gray indicates unchanged pixels,
    and red indicates pixels brightened by the attack.

    Returns:
        (rgb_uint8_array, max_abs_change_in_255_units, magnification_factor)
    """
    delta = (adv_tensor.detach().cpu() - clean_tensor.detach().cpu()).squeeze().numpy()
    max_abs = float(np.max(np.abs(delta)))
    max_abs_255 = max_abs * 255.0

    if max_abs < 1e-8:
        norm = np.full_like(delta, 0.5, dtype=np.float32)
        magnification = 1.0
    else:
        # Map [-max_abs, +max_abs] linearly to [0.0, 1.0] for full dynamic range.
        norm = np.clip(0.5 + 0.5 * (delta / max_abs), 0.0, 1.0).astype(np.float32)
        magnification = 0.5 / max_abs

    cmap = colormaps.get_cmap("coolwarm")
    rgba = cmap(norm)
    rgb_u8 = np.clip(np.rint(rgba[..., :3] * 255.0), 0, 255).astype(np.uint8)
    pil_noise = Image.fromarray(rgb_u8, mode="RGB")
    if scale > 1:
        w, h = pil_noise.size
        pil_noise = pil_noise.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)
    return np.asarray(pil_noise), max_abs_255, magnification


def export_curated_test_samples(
    data_dir: str | Path = "data",
    out_path: str | Path = "assets/samples/pneumonia_test_samples_28.npz",
    per_class: int = 10,
    image_size: int = 28,
    seed: int = 42,
) -> Path:
    """Save a balanced deterministic subset of official PneumoniaMNIST test images."""
    from src.data import get_pneumonia_mnist_datasets

    datasets = get_pneumonia_mnist_datasets(
        data_dir=data_dir,
        image_size=image_size,
        download=True,
    )
    test_ds = datasets["test"]
    rng = np.random.default_rng(seed)

    labels_all = np.asarray([int(test_ds[i][1]) for i in range(len(test_ds))], dtype=np.int64)
    chosen_indices: list[int] = []
    for cls_id in (0, 1):
        cls_indices = np.where(labels_all == cls_id)[0]
        picked = rng.choice(cls_indices, size=min(per_class, len(cls_indices)), replace=False)
        picked.sort()
        chosen_indices.extend(int(i) for i in picked)

    images_np = np.stack(
        [test_ds[i][0].squeeze(0).numpy().astype(np.float32) for i in chosen_indices],
        axis=0,
    )
    labels_np = np.asarray([int(test_ds[i][1]) for i in chosen_indices], dtype=np.int64)
    indices_np = np.asarray(chosen_indices, dtype=np.int64)

    target = Path(out_path)
    ensure_dir(target.parent)
    np.savez_compressed(target, images=images_np, labels=labels_np, test_indices=indices_np)
    return target


def load_curated_test_samples(
    samples_path: str | Path = "assets/samples/pneumonia_test_samples_28.npz",
    data_dir: str | Path = "data",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load curated official PneumoniaMNIST test samples from disk (creating if missing)."""
    path = Path(samples_path)
    if not path.exists():
        export_curated_test_samples(data_dir=data_dir, out_path=path)
    data = np.load(path)
    return data["images"], data["labels"], data["test_indices"]

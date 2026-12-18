"""Shared utilities for seeding, device selection, JSON/file I/O, and display rendering."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image, ImageDraw

matplotlib.use("Agg")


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


def make_difference_heatmap_array(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    amplified: bool = True,
    scale: int = 8,
    highlight_rc: tuple[int, int] | None = None,
) -> tuple[np.ndarray, float, float]:
    """Render signed perturbation (adv - clean) as a diverging heatmap array.

    When amplified=True, maps [-max_abs, +max_abs] to full color range.
    When amplified=False, uses un-amplified 1x [-1.0, +1.0] ([-255, +255]) scale.
    Optionally draws a high-contrast bounding box around highlight_rc=(row, col).
    """
    delta = (adv_tensor.detach().cpu() - clean_tensor.detach().cpu()).squeeze().numpy()
    max_abs = float(np.max(np.abs(delta)))
    max_abs_255 = max_abs * 255.0

    if not amplified:
        norm = np.clip(0.5 + 0.5 * delta, 0.0, 1.0).astype(np.float32)
        magnification = 1.0
    elif max_abs < 1e-8:
        norm = np.full_like(delta, 0.5, dtype=np.float32)
        magnification = 1.0
    else:
        norm = np.clip(0.5 + 0.5 * (delta / max_abs), 0.0, 1.0).astype(np.float32)
        magnification = 0.5 / max_abs

    cmap = colormaps.get_cmap("coolwarm")
    rgba = cmap(norm)
    rgb_u8 = np.clip(np.rint(rgba[..., :3] * 255.0), 0, 255).astype(np.uint8)
    pil_noise = Image.fromarray(rgb_u8, mode="RGB")
    if scale > 1:
        w, h = pil_noise.size
        pil_noise = pil_noise.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)

    if highlight_rc is not None:
        h_orig, w_orig = delta.shape
        r = max(0, min(int(highlight_rc[0]), h_orig - 1))
        c = max(0, min(int(highlight_rc[1]), w_orig - 1))
        draw = ImageDraw.Draw(pil_noise)
        x0, y0 = c * scale, r * scale
        x1, y1 = (c + 1) * scale - 1, (r + 1) * scale - 1
        draw.rectangle([x0, y0, x1, y1], outline=(0, 0, 0), width=2)
        draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], outline=(250, 204, 21), width=1)

    return np.asarray(pil_noise), max_abs_255, magnification


def make_magnified_noise_array(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    scale: int = 8,
) -> tuple[np.ndarray, float, float]:
    """Convenience wrapper returning the amplified diverging perturbation heatmap."""
    return make_difference_heatmap_array(
        clean_tensor=clean_tensor,
        adv_tensor=adv_tensor,
        amplified=True,
        scale=scale,
        highlight_rc=None,
    )


def build_difference_heatmap_figure(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    amplified: bool = True,
    highlight_rc: tuple[int, int] | None = None,
) -> plt.Figure:
    """Build a difference heatmap figure with colorbar legend in 1/255 units."""
    delta_255 = (
        (adv_tensor.detach().cpu() - clean_tensor.detach().cpu()).squeeze().numpy() * 255.0
    )
    max_abs_255 = float(np.max(np.abs(delta_255)))
    vlim = max(max_abs_255, 1e-3) if amplified else 255.0
    mode_label = (
        f"AMPLIFIED (±{max_abs_255:.2f}/255 full scale)"
        if amplified
        else "TRUE 1× SCALE (±255/255)"
    )

    fig, ax = plt.subplots(figsize=(5.0, 4.4), dpi=130)
    im = ax.imshow(delta_255, cmap="coolwarm", vmin=-vlim, vmax=vlim, interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Signed Pixel Change (1/255 units)", fontsize=9)

    if highlight_rc is not None:
        h, w = delta_255.shape
        r = max(0, min(int(highlight_rc[0]), h - 1))
        c = max(0, min(int(highlight_rc[1]), w - 1))
        ax.scatter([c], [r], s=90, facecolors="none", edgecolors="#111827", linewidths=2.2)
        ax.scatter([c], [r], s=90, facecolors="none", edgecolors="#facc15", linewidths=1.2)

    ax.set_title(f"Pixel Difference Map — {mode_label}", fontsize=10, fontweight="bold")
    ax.set_xlabel("Column (x)", fontsize=9)
    ax.set_ylabel("Row (y)", fontsize=9)
    fig.tight_layout()
    return fig


def build_perturbation_histogram_figure(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
) -> plt.Figure:
    """Plot histogram of per-pixel signed changes in 1/255 units."""
    delta_255 = (
        (adv_tensor.detach().cpu() - clean_tensor.detach().cpu()).squeeze().numpy().ravel() * 255.0
    )
    max_abs = float(np.max(np.abs(delta_255)))
    mean_abs = float(np.mean(np.abs(delta_255)))

    fig, ax = plt.subplots(figsize=(5.4, 3.6), dpi=130)
    xlim = max(max_abs * 1.15, 1.0)
    bins = np.linspace(-xlim, xlim, 33)
    ax.hist(delta_255, bins=bins, color="#0072B2", edgecolor="#0f172a", alpha=0.85)
    ax.axvline(0.0, color="#111827", linestyle="-", linewidth=1.2, label="0 (No change)")
    if max_abs > 1e-6:
        ax.axvline(
            -max_abs,
            color="#D55E00",
            linestyle="--",
            linewidth=1.2,
            label=f"±max ({max_abs:.2f})",
        )
        ax.axvline(max_abs, color="#D55E00", linestyle="--", linewidth=1.2)

    ax.set_title("Distribution of Per-Pixel Changes (1/255 units)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Signed Pixel Change (Attacked − Original, in 1/255 units)", fontsize=9)
    ax.set_ylabel("Pixel Count", fontsize=9)
    ax.text(
        0.02,
        0.95,
        f"n={delta_255.size} px | mean |Δ|={mean_abs:.2f}/255 | max |Δ|={max_abs:.2f}/255",
        transform=ax.transAxes,
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "alpha": 0.9},
    )
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    fig.tight_layout()
    return fig


def inspect_pixel(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    row: int,
    col: int,
) -> dict[str, Any]:
    """Return exact float, /255, signed change, and 8-bit PNG values for pixel (row, col)."""
    clean_2d = clean_tensor.detach().cpu().squeeze().numpy()
    adv_2d = adv_tensor.detach().cpu().squeeze().numpy()
    h, w = clean_2d.shape
    r = max(0, min(int(row), h - 1))
    c = max(0, min(int(col), w - 1))

    orig_01 = float(clean_2d[r, c])
    adv_01 = float(adv_2d[r, c])
    delta_01 = adv_01 - orig_01
    orig_u8 = int(np.clip(np.rint(orig_01 * 255.0), 0, 255))
    adv_u8 = int(np.clip(np.rint(adv_01 * 255.0), 0, 255))

    return {
        "row": r,
        "col": c,
        "orig_01": orig_01,
        "adv_01": adv_01,
        "delta_01": delta_01,
        "orig_255": orig_01 * 255.0,
        "adv_255": adv_01 * 255.0,
        "delta_255": delta_01 * 255.0,
        "abs_delta_255": abs(delta_01) * 255.0,
        "orig_uint8": orig_u8,
        "adv_uint8": adv_u8,
        "uint8_diff": adv_u8 - orig_u8,
    }


def get_top_changed_pixels(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    top_k: int = 10,
) -> list[list[str]]:
    """Return top-k pixels ranked by largest absolute change in 1/255 units."""
    clean_2d = clean_tensor.detach().cpu().squeeze().numpy()
    adv_2d = adv_tensor.detach().cpu().squeeze().numpy()
    delta_2d = adv_2d - clean_2d
    flat_abs = np.abs(delta_2d).ravel()
    order = np.argsort(-flat_abs)[:top_k]

    h, w = clean_2d.shape
    rows: list[list[str]] = []
    for flat_idx in order:
        r, c = divmod(int(flat_idx), w)
        if r >= h:
            continue
        info = inspect_pixel(clean_tensor, adv_tensor, r, c)
        rows.append(
            [
                f"({info['row']}, {info['col']})",
                f"{info['orig_255']:.2f}",
                f"{info['adv_255']:.2f}",
                f"{info['delta_255']:+.2f}",
                f"{info['orig_uint8']} → {info['adv_uint8']} ({info['uint8_diff']:+d})",
            ]
        )
    return rows


def export_image_pair_bundle(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    out_dir: str | Path,
    prefix: str,
) -> list[str]:
    """Save lossless PNGs plus exact float32 .npy arrays for a clean/attacked pair."""
    target_dir = ensure_dir(out_dir)
    clean_2d = clean_tensor.detach().cpu().squeeze().numpy().astype(np.float32)
    adv_2d = adv_tensor.detach().cpu().squeeze().numpy().astype(np.float32)
    delta_255 = ((adv_2d - clean_2d) * 255.0).astype(np.float32)

    clean_u8 = np.clip(np.rint(clean_2d * 255.0), 0, 255).astype(np.uint8)
    adv_u8 = np.clip(np.rint(adv_2d * 255.0), 0, 255).astype(np.uint8)

    clean_png = target_dir / f"{prefix}_clean.png"
    adv_png = target_dir / f"{prefix}_attacked.png"
    clean_npy = target_dir / f"{prefix}_clean.npy"
    adv_npy = target_dir / f"{prefix}_attacked.npy"
    delta_npy = target_dir / f"{prefix}_delta_255.npy"

    Image.fromarray(clean_u8, mode="L").save(clean_png, format="PNG")
    Image.fromarray(adv_u8, mode="L").save(adv_png, format="PNG")
    np.save(clean_npy, clean_2d)
    np.save(adv_npy, adv_2d)
    np.save(delta_npy, delta_255)

    return [str(clean_png), str(adv_png), str(clean_npy), str(adv_npy), str(delta_npy)]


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

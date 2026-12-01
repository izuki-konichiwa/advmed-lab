"""Dataset loading and class-imbalance helpers for PneumoniaMNIST."""

from __future__ import annotations

import inspect
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms

from src.utils import ensure_dir

CLASS_NAMES: tuple[str, str] = ("Normal", "Pneumonia")


def _extract_scalar_label(label: Any) -> int:
    """Convert MedMNIST array-like labels into a plain Python int."""
    return int(np.asarray(label).reshape(-1)[0])


def get_pneumonia_mnist_datasets(
    data_dir: str | Path = "data",
    image_size: int = 28,
    download: bool = True,
) -> dict[str, Dataset]:
    """Load official train/val/test splits of PneumoniaMNIST in [0, 1] float tensors.

    Args:
        data_dir: Directory where MedMNIST stores downloaded .npz files.
        image_size: Target square resolution (28, 64, 128, or 224).
        download: Whether to download the dataset if missing locally.

    Returns:
        Mapping from split name ("train", "val", "test") to PyTorch Dataset.
    """
    import medmnist

    root = ensure_dir(data_dir)
    dataset_cls = medmnist.PneumoniaMNIST
    sig_params = inspect.signature(dataset_cls.__init__).parameters
    supports_size = "size" in sig_params

    transform_steps: list[Any] = []
    if not supports_size and image_size != 28:
        transform_steps.append(transforms.Resize((image_size, image_size)))
    transform_steps.append(transforms.ToTensor())
    transform = transforms.Compose(transform_steps)

    datasets: dict[str, Dataset] = {}
    for split in ("train", "val", "test"):
        kwargs: dict[str, Any] = {
            "split": split,
            "transform": transform,
            "target_transform": _extract_scalar_label,
            "download": download,
            "root": str(root),
        }
        if supports_size:
            kwargs["size"] = image_size
        datasets[split] = dataset_cls(**kwargs)
    return datasets


def get_dataset_labels(dataset: Dataset) -> np.ndarray:
    """Extract 1D integer label array from a MedMNIST dataset or Subset."""
    if isinstance(dataset, Subset):
        base_labels = get_dataset_labels(dataset.dataset)
        return base_labels[np.asarray(dataset.indices, dtype=np.int64)]
    if hasattr(dataset, "labels"):
        return np.asarray(dataset.labels).reshape(-1).astype(np.int64)
    return np.asarray([int(dataset[i][1]) for i in range(len(dataset))], dtype=np.int64)


def summarize_split(dataset: Dataset) -> dict[str, Any]:
    """Return sample counts, class counts, and majority-class baseline for a split."""
    labels = get_dataset_labels(dataset)
    total = int(len(labels))
    counts = Counter(int(x) for x in labels)
    majority_idx = max(counts, key=counts.get)
    majority_count = counts[majority_idx]
    return {
        "total": total,
        "class_counts": {CLASS_NAMES[k]: counts.get(k, 0) for k in range(len(CLASS_NAMES))},
        "majority_class_index": majority_idx,
        "majority_class_name": CLASS_NAMES[majority_idx],
        "majority_baseline_accuracy": float(majority_count / total) if total > 0 else 0.0,
    }


def _make_deterministic_subset(dataset: Dataset, max_samples: int, seed: int) -> Dataset:
    """Select up to max_samples indices deterministically using a fixed seed."""
    if len(dataset) <= max_samples:
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False)
    indices.sort()
    return Subset(dataset, indices.tolist())


def get_dataloaders(
    data_dir: str | Path = "data",
    image_size: int = 28,
    batch_size: int = 128,
    quick: bool = False,
    seed: int = 42,
    download: bool = True,
    num_workers: int = 0,
) -> tuple[dict[str, DataLoader], dict[str, dict[str, Any]]]:
    """Build train/val/test DataLoaders and split summaries for PneumoniaMNIST."""
    raw_datasets = get_pneumonia_mnist_datasets(
        data_dir=data_dir,
        image_size=image_size,
        download=download,
    )

    if quick:
        quick_limits = {"train": 512, "val": 256, "test": 256}
        datasets = {
            split: _make_deterministic_subset(ds, quick_limits[split], seed + idx)
            for idx, (split, ds) in enumerate(raw_datasets.items())
        }
    else:
        datasets = raw_datasets

    generator = torch.Generator().manual_seed(seed)
    loaders = {
        split: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            generator=generator if split == "train" else None,
        )
        for split, ds in datasets.items()
    }
    summaries = {split: summarize_split(ds) for split, ds in datasets.items()}
    return loaders, summaries


def get_dataset_metadata() -> dict[str, Any]:
    """Read official MedMNIST metadata (license, description, label names) when available."""
    import medmnist

    info = medmnist.INFO.get("pneumoniamnist", {})
    return {
        "name": "PneumoniaMNIST",
        "license": info.get("license", "Unknown"),
        "task": info.get("task", "binary-class"),
        "n_channels": info.get("n_channels", 1),
        "n_samples": info.get("n_samples", {}),
        "label_map": info.get("label", {"0": "normal", "1": "pneumonia"}),
        "description": info.get("description", ""),
    }

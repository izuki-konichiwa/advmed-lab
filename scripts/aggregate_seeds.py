"""Aggregate per-seed evaluation JSON files into mean and std statistics."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import load_json, save_json

METRIC_KEYS: tuple[str, ...] = ("accuracy", "balanced_accuracy", "roc_auc")


def _summarize_values(values: list[float]) -> dict[str, Any]:
    """Compute sample mean, sample std (ddof=1 when n>1), and raw values."""
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "mean": float(np.mean(arr)),
        "std": std,
        "n": int(arr.size),
        "values": [float(v) for v in arr],
    }


def _aggregate_metric_dicts(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate accuracy, balanced_accuracy, and roc_auc across seed dictionaries."""
    summary: dict[str, Any] = {}
    for key in METRIC_KEYS:
        vals = [float(d[key]) for d in dicts if d.get(key) is not None]
        if vals:
            summary[key] = _summarize_values(vals)
    return summary


def aggregate_seed_results(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine multiple single-seed results.json dictionaries into mean +/- std."""
    if not reports:
        raise ValueError("At least one evaluation report is required.")

    first = reports[0]
    model_keys = sorted({k for r in reports for k in r.get("models", {})})
    aggregated_models: dict[str, Any] = {}

    for model_key in model_keys:
        entries = [r["models"][model_key] for r in reports if model_key in r.get("models", {})]
        train_times = [
            float(e["train_time_sec"]) for e in entries if e.get("train_time_sec") is not None
        ]
        clean_summary = _aggregate_metric_dicts([e["clean"] for e in entries])

        attack_names = sorted({a for e in entries for a in e.get("attacks", {})})
        attacks_summary: dict[str, dict[str, Any]] = {}
        for atk in attack_names:
            eps_keys = sorted(
                {eps for e in entries if atk in e.get("attacks", {}) for eps in e["attacks"][atk]},
                key=lambda s: float(s),
            )
            attacks_summary[atk] = {}
            for eps in eps_keys:
                eps_dicts = [
                    e["attacks"][atk][eps]
                    for e in entries
                    if eps in e.get("attacks", {}).get(atk, {})
                ]
                attacks_summary[atk][eps] = _aggregate_metric_dicts(eps_dicts)

        aggregated_models[model_key] = {
            "n_seeds": len(entries),
            "seeds": [e.get("seed") for e in entries],
            "train_time_sec": _summarize_values(train_times) if train_times else None,
            "clean": clean_summary,
            "attacks": attacks_summary,
        }

    return {
        "dataset": first.get("dataset", "PneumoniaMNIST"),
        "split": first.get("split", "test"),
        "image_size": first.get("image_size", 28),
        "n_test": first.get("n_test"),
        "majority_baseline": first.get("majority_baseline"),
        "majority_class": first.get("majority_class"),
        "epsilons_255": first.get("epsilons_255", []),
        "pgd_steps": first.get("pgd_steps"),
        "strong_attack": first.get("strong_attack"),
        "weak_attack_note": first.get("weak_attack_note"),
        "models": aggregated_models,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for multi-seed aggregation."""
    parser = argparse.ArgumentParser(description="Aggregate per-seed evaluation JSON reports.")
    parser.add_argument(
        "--inputs",
        type=str,
        nargs="+",
        required=True,
        help="List of per-seed evaluation JSON files.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/multi_seed_summary.json",
        help="Output summary JSON path.",
    )
    return parser.parse_args()


def main() -> None:
    """Load per-seed reports, compute mean/std, and save summary JSON."""
    args = parse_args()
    reports = [load_json(p) for p in args.inputs]
    summary = aggregate_seed_results(reports)
    out_path = save_json(summary, args.output)
    print(f"Aggregated {len(reports)} seed reports -> {out_path}")
    for model_key, info in summary["models"].items():
        clean_acc = info["clean"]["accuracy"]
        clean_bal = info["clean"]["balanced_accuracy"]
        print(
            f"  [{model_key}] n_seeds={info['n_seeds']} | "
            f"clean_acc={clean_acc['mean']:.4f} +/- {clean_acc['std']:.4f} | "
            f"clean_bal_acc={clean_bal['mean']:.4f} +/- {clean_bal['std']:.4f}"
        )


if __name__ == "__main__":
    main()

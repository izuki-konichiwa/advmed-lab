"""Dynamic visualization and table builders loaded directly from results JSON files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.utils import load_json

matplotlib.use("Agg")

ATTACK_DISPLAY: dict[str, str] = {
    "fgsm": "FGSM (1 step)",
    "pgd": "PGD-20",
    "pgd_strong": "PGD-50 (3 restarts)",
}

MODEL_DISPLAY: dict[str, str] = {
    "natural": "Natural ResNet-18",
    "adv_trained": "PGD-7 Adv-Trained (eps=4/255)",
}


def load_results_bundle(
    results_path: str | Path = "results/results.json",
    multi_seed_path: str | Path = "results/multi_seed_summary.json",
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Load evaluation JSON and optional multi-seed mean/std summary JSON."""
    res_file = Path(results_path)
    if not res_file.exists():
        raise FileNotFoundError(
            f"Evaluation file '{res_file}' not found. Run scripts/evaluate.py first."
        )
    single_res = load_json(res_file)
    multi_file = Path(multi_seed_path)
    multi_res = load_json(multi_file) if multi_file.exists() else None
    return single_res, multi_res


def _extract_curve(
    model_block: dict[str, Any],
    attack_key: str,
    epsilons: list[int],
    metric_key: str,
    is_multi_seed: bool,
) -> tuple[list[float], list[float]] | None:
    """Return (means, stds) across [0] + epsilons for one model and attack."""
    attacks = model_block.get("attacks", {})
    if attack_key not in attacks:
        return None

    clean_metric = model_block["clean"].get(metric_key)
    if clean_metric is None:
        return None

    if is_multi_seed:
        means = [float(clean_metric["mean"]) * 100.0]
        stds = [float(clean_metric["std"]) * 100.0]
    else:
        means = [float(clean_metric) * 100.0]
        stds = [0.0]

    for eps in epsilons:
        eps_entry = attacks[attack_key].get(str(eps), {})
        val = eps_entry.get(metric_key)
        if val is None:
            return None
        if is_multi_seed:
            means.append(float(val["mean"]) * 100.0)
            stds.append(float(val["std"]) * 100.0)
        else:
            means.append(float(val) * 100.0)
            stds.append(0.0)

    return means, stds


def build_accuracy_vs_epsilon_figure(
    results_path: str | Path = "results/results.json",
    multi_seed_path: str | Path = "results/multi_seed_summary.json",
) -> plt.Figure:
    """Build accessible Accuracy and Balanced Accuracy vs. Epsilon plots from JSON."""
    single_res, multi_res = load_results_bundle(results_path, multi_seed_path)
    source = multi_res if multi_res is not None else single_res
    is_multi = multi_res is not None

    epsilons = [int(e) for e in source.get("epsilons_255", [1, 2, 4, 8])]
    x_vals = [0, *epsilons]
    majority_pct = float(source.get("majority_baseline", 0.625)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=130)
    metric_panels = [
        ("accuracy", "Test Accuracy (%) vs. Epsilon"),
        ("balanced_accuracy", "Balanced Accuracy (%) vs. Epsilon"),
    ]

    # Colorblind-safe Okabe-Ito palette + distinct markers/linestyles (never color-only).
    style_map = {
        ("natural", "fgsm"): ("#D55E00", "--", "^", "Natural — FGSM"),
        ("natural", "pgd"): ("#E69F00", "-", "o", "Natural — PGD-20"),
        ("natural", "pgd_strong"): ("#CC79A7", ":", "D", "Natural — PGD-50 (3 restarts)"),
        ("adv_trained", "fgsm"): ("#56B4E9", "--", "*", "Adv-Trained — FGSM"),
        ("adv_trained", "pgd"): ("#0072B2", "-", "s", "Adv-Trained — PGD-20"),
        ("adv_trained", "pgd_strong"): ("#009E73", ":", "X", "Adv-Trained — PGD-50 (3 restarts)"),
    }

    models_data = source.get("models", {})
    for ax, (metric_key, title) in zip(axes, metric_panels, strict=True):
        for model_key in ("natural", "adv_trained"):
            if model_key not in models_data:
                continue
            model_block = models_data[model_key]
            for atk_key in ("fgsm", "pgd", "pgd_strong"):
                curve = _extract_curve(model_block, atk_key, epsilons, metric_key, is_multi)
                if curve is None:
                    continue
                means, stds = curve
                color, ls, marker, label = style_map[(model_key, atk_key)]
                ax.plot(
                    x_vals,
                    means,
                    color=color,
                    linestyle=ls,
                    marker=marker,
                    linewidth=2.0,
                    markersize=6.5,
                    label=label,
                )
                if is_multi and any(s > 0 for s in stds):
                    arr_m = np.asarray(means)
                    arr_s = np.asarray(stds)
                    ax.fill_between(
                        x_vals,
                        np.clip(arr_m - arr_s, 0.0, 100.0),
                        np.clip(arr_m + arr_s, 0.0, 100.0),
                        color=color,
                        alpha=0.14,
                    )

        ref_val = majority_pct if metric_key == "accuracy" else 50.0
        ref_label = (
            f"Majority baseline ({majority_pct:.1f}%)"
            if metric_key == "accuracy"
            else "Random / majority bal. acc (50.0%)"
        )
        ax.axhline(ref_val, color="#444444", linestyle="-.", linewidth=1.3, label=ref_label)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Perturbation Budget Epsilon (in 1/255 pixel units)", fontsize=10)
        ax.set_ylabel("Score (%)", fontsize=10)
        ax.set_xticks(x_vals)
        ax.set_xticklabels([f"{x}/255" if x > 0 else "0 (Clean)" for x in x_vals])
        ax.set_ylim(-2.0, 103.0)
        ax.grid(True, linestyle=":", alpha=0.55)

    handles, labels = axes[0].get_legend_handles_labels()
    subtitle = (
        "Loaded from results/multi_seed_summary.json (mean ± 1 std across 3 seeds)"
        if is_multi
        else "Loaded from results/results.json"
    )
    fig.suptitle(f"PneumoniaMNIST Robustness Curves — {subtitle}", fontsize=12, fontweight="bold")
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        frameon=True,
        fontsize=8.5,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=(0.0, 0.14, 1.0, 0.94))
    return fig


def _fmt_metric(entry: Any, is_multi: bool) -> str:
    """Format a scalar or {mean, std} metric as percentage string."""
    if entry is None:
        return "—"
    if is_multi and isinstance(entry, dict):
        return f"{entry['mean'] * 100:.1f}% ± {entry['std'] * 100:.1f}%"
    return f"{float(entry) * 100:.1f}%"


def _fmt_auc(entry: Any, is_multi: bool) -> str:
    """Format ROC-AUC cleanly in [0, 1] scale."""
    if entry is None:
        return "—"
    if is_multi and isinstance(entry, dict):
        return f"{entry['mean']:.3f} ± {entry['std']:.3f}"
    return f"{float(entry):.3f}"


def build_benchmark_table_rows(
    results_path: str | Path = "results/results.json",
    multi_seed_path: str | Path = "results/multi_seed_summary.json",
) -> list[list[str]]:
    """Build structured table rows from real JSON evaluation results."""
    single_res, multi_res = load_results_bundle(results_path, multi_seed_path)
    source = multi_res if multi_res is not None else single_res
    is_multi = multi_res is not None

    epsilons = [str(e) for e in source.get("epsilons_255", [1, 2, 4, 8])]
    majority_str = f"{float(source.get('majority_baseline', 0.625)) * 100:.1f}%"
    rows: list[list[str]] = []

    for model_key in ("natural", "adv_trained"):
        model_block = source.get("models", {}).get(model_key)
        if not model_block:
            continue
        model_name = MODEL_DISPLAY.get(model_key, model_key)
        clean = model_block["clean"]
        rows.append(
            [
                model_name,
                "Clean (0/255)",
                "0/255",
                _fmt_metric(clean.get("accuracy"), is_multi),
                _fmt_metric(clean.get("balanced_accuracy"), is_multi),
                _fmt_auc(clean.get("roc_auc"), is_multi),
                majority_str,
            ]
        )

        attacks = model_block.get("attacks", {})
        for atk_key in ("fgsm", "pgd", "pgd_strong"):
            if atk_key not in attacks:
                continue
            atk_label = ATTACK_DISPLAY.get(atk_key, atk_key)
            for eps in epsilons:
                entry = attacks[atk_key].get(eps)
                if not entry:
                    continue
                rows.append(
                    [
                        model_name,
                        atk_label,
                        f"{eps}/255",
                        _fmt_metric(entry.get("accuracy"), is_multi),
                        _fmt_metric(entry.get("balanced_accuracy"), is_multi),
                        _fmt_auc(entry.get("roc_auc"), is_multi),
                        majority_str,
                    ]
                )
    return rows


def build_claims_table_rows(
    claims_path: str | Path = "results/claims_summary.json",
) -> list[list[str]]:
    """Load tested literature claims and measured verdicts from claims_summary.json."""
    path = Path(claims_path)
    if not path.exists():
        return []
    data = load_json(path)
    return [
        [c["id"], c["claim"], c["measured_evidence"], c["verdict"]]
        for c in data.get("claims", [])
    ]


def build_epsilon_sweep_rows(
    claims_path: str | Path = "results/claims_summary.json",
) -> list[list[str]]:
    """Load seed-42 training-epsilon ablation rows from claims_summary.json."""
    path = Path(claims_path)
    if not path.exists():
        return []
    data = load_json(path)
    rows: list[list[str]] = []
    for item in data.get("training_epsilon_sweep_seed42", []):
        rows.append(
            [
                item["train_eps_label"],
                f"{item['train_time_sec']:.1f}s",
                f"{item['clean_acc'] * 100:.1f}%",
                f"{item['clean_bal_acc'] * 100:.1f}%",
                f"{item['clean_auc']:.3f}",
                f"{item['pgd_strong_4_acc'] * 100:.1f}%",
                f"{item['pgd_strong_8_acc'] * 100:.1f}%",
                f"{item['fgsm_8_acc'] * 100:.1f}%",
            ]
        )
    return rows

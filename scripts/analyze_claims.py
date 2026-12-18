"""Analyze paper claims and training-epsilon trade-offs from real evaluation JSONs."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils import ensure_dir, load_json, save_json

matplotlib.use("Agg")


def _fmt_pct_ms(entry: dict[str, Any]) -> str:
    return f"{entry['mean'] * 100:.1f}% ± {entry['std'] * 100:.1f}%"


def _fmt_auc_ms(entry: dict[str, Any]) -> str:
    return f"{entry['mean']:.3f} ± {entry['std']:.3f}"


def compute_claims_summary(
    multi_seed_path: str | Path = "results/multi_seed_summary.json",
    eps2_path: str | Path = "results/results_train_eps2_seed42.json",
    eps4_path: str | Path = "results/results_seed42.json",
    eps8_path: str | Path = "results/results_train_eps8_seed42.json",
) -> dict[str, Any]:
    """Build structured claim verdicts and training-epsilon sweep directly from JSONs."""
    ms = load_json(multi_seed_path)
    nat = ms["models"]["natural"]
    adv = ms["models"]["adv_trained"]

    nat_clean = nat["clean"]
    adv_clean = adv["clean"]
    nat_pgd2_acc = nat["attacks"]["pgd"]["2"]["accuracy"]
    nat_pgd4_acc = nat["attacks"]["pgd"]["4"]["accuracy"]
    nat_strong4_acc = nat["attacks"]["pgd_strong"]["4"]["accuracy"]
    nat_strong8_acc = nat["attacks"]["pgd_strong"]["8"]["accuracy"]
    nat_fgsm4_acc = nat["attacks"]["fgsm"]["4"]["accuracy"]

    adv_strong4_acc = adv["attacks"]["pgd_strong"]["4"]["accuracy"]
    adv_strong4_bal = adv["attacks"]["pgd_strong"]["4"]["balanced_accuracy"]
    adv_strong8_acc = adv["attacks"]["pgd_strong"]["8"]["accuracy"]
    adv_fgsm8_acc = adv["attacks"]["fgsm"]["8"]["accuracy"]
    adv_pgd8_acc = adv["attacks"]["pgd"]["8"]["accuracy"]
    adv_fgsm8_auc = adv["attacks"]["fgsm"]["8"]["roc_auc"]
    adv_strong8_auc = adv["attacks"]["pgd_strong"]["8"]["roc_auc"]

    time_ratio = float(adv["train_time_sec"]["mean"]) / float(nat["train_time_sec"]["mean"])
    clean_drop_pp = (
        float(adv_clean["accuracy"]["mean"]) - float(nat_clean["accuracy"]["mean"])
    ) * 100.0
    fgsm_nat_gap_pp = (float(nat_fgsm4_acc["mean"]) - float(nat_strong4_acc["mean"])) * 100.0

    # Training-epsilon sweep on seed 42 (plus Natural seed 42 as 0/255 reference).
    r_eps2 = load_json(eps2_path)
    r_eps4 = load_json(eps4_path)
    r_eps8 = load_json(eps8_path)

    sweep_entries = [
        ("0 (Natural)", r_eps4["models"]["natural"]),
        ("2/255 (Adv PGD-7)", r_eps2["models"]["adv_trained"]),
        ("4/255 (Adv PGD-7)", r_eps4["models"]["adv_trained"]),
        ("8/255 (Adv PGD-7)", r_eps8["models"]["adv_trained"]),
    ]
    epsilon_sweep: list[dict[str, Any]] = []
    for label, block in sweep_entries:
        epsilon_sweep.append(
            {
                "train_eps_label": label,
                "train_time_sec": float(block["train_time_sec"]),
                "clean_acc": float(block["clean"]["accuracy"]),
                "clean_bal_acc": float(block["clean"]["balanced_accuracy"]),
                "clean_auc": float(block["clean"]["roc_auc"]),
                "pgd_strong_2_acc": float(block["attacks"]["pgd_strong"]["2"]["accuracy"]),
                "pgd_strong_4_acc": float(block["attacks"]["pgd_strong"]["4"]["accuracy"]),
                "pgd_strong_8_acc": float(block["attacks"]["pgd_strong"]["8"]["accuracy"]),
                "fgsm_8_acc": float(block["attacks"]["fgsm"]["8"]["accuracy"]),
            }
        )

    eps2_fgsm8 = float(r_eps2["models"]["adv_trained"]["attacks"]["fgsm"]["8"]["accuracy"])
    eps2_strong8 = float(
        r_eps2["models"]["adv_trained"]["attacks"]["pgd_strong"]["8"]["accuracy"]
    )
    eps2_gap_pp = (eps2_fgsm8 - eps2_strong8) * 100.0

    claims = [
        {
            "id": "C1",
            "claim": "Natural models collapse under small perturbations",
            "measured_evidence": (
                f"Natural clean acc {_fmt_pct_ms(nat_clean['accuracy'])} "
                f"(bal {_fmt_pct_ms(nat_clean['balanced_accuracy'])}) drops to "
                f"{_fmt_pct_ms(nat_pgd2_acc)} at eps=2/255 (below 62.5% majority baseline), "
                f"{_fmt_pct_ms(nat_strong4_acc)} at eps=4/255, and "
                f"{_fmt_pct_ms(nat_strong8_acc)} at eps=8/255 (PGD-50, 3 restarts)."
            ),
            "verdict": "MATCHED",
        },
        {
            "id": "C2",
            "claim": (
                "Adversarial training improves robustness but costs time "
                "and may reduce clean accuracy"
            ),
            "measured_evidence": (
                f"At eps=4/255 PGD-50 (3 restarts), accuracy rises from "
                f"{_fmt_pct_ms(nat_strong4_acc)} (Natural) to {_fmt_pct_ms(adv_strong4_acc)} "
                f"(bal {_fmt_pct_ms(adv_strong4_bal)}). Cost: {time_ratio:.2f}x GPU training time "
                f"({adv['train_time_sec']['mean']:.1f}s vs {nat['train_time_sec']['mean']:.1f}s) "
                f"and {clean_drop_pp:+.2f} pp mean clean accuracy "
                f"({_fmt_pct_ms(adv_clean['accuracy'])} vs {_fmt_pct_ms(nat_clean['accuracy'])})."
            ),
            "verdict": "MATCHED",
        },
        {
            "id": "C3",
            "claim": "Weak attacks (FGSM) can overstate robustness compared with stronger ones",
            "measured_evidence": (
                f"On Natural @4/255, FGSM gives {_fmt_pct_ms(nat_fgsm4_acc)} vs "
                f"{_fmt_pct_ms(nat_pgd4_acc)} (PGD-20) and {_fmt_pct_ms(nat_strong4_acc)} "
                f"(PGD-50, +{fgsm_nat_gap_pp:.1f} pp overstatement). On Adv-Trained @8/255, FGSM "
                f"gives {_fmt_pct_ms(adv_fgsm8_acc)} (AUC {_fmt_auc_ms(adv_fgsm8_auc)}) vs "
                f"{_fmt_pct_ms(adv_strong8_acc)} (AUC {_fmt_auc_ms(adv_strong8_auc)}); on "
                f"train_eps=2/255 @8/255, FGSM gives {eps2_fgsm8*100:.1f}% vs "
                f"{eps2_strong8*100:.1f}% PGD-50 (+{eps2_gap_pp:.1f} pp). Note: PGD-50 closely "
                f"matched PGD-20 on Adv-Trained ({_fmt_pct_ms(adv_strong8_acc)} vs "
                f"{_fmt_pct_ms(adv_pgd8_acc)}), confirming low gradient masking."
            ),
            "verdict": "MATCHED",
        },
        {
            "id": "C4",
            "claim": (
                "Optional: Small-epsilon adversarial training preserves clean accuracy "
                "vs. larger epsilons"
            ),
            "measured_evidence": (
                f"On seed 42: train_eps=2/255 keeps higher clean acc "
                f"({epsilon_sweep[1]['clean_acc']*100:.1f}%) "
                f"than 4/255 ({epsilon_sweep[2]['clean_acc']*100:.1f}%) and 8/255 "
                f"({epsilon_sweep[3]['clean_acc']*100:.1f}%), though still below Natural "
                f"({epsilon_sweep[0]['clean_acc']*100:.1f}%). However, 2/255 fails badly at test "
                f"eps=8/255 ({epsilon_sweep[1]['pgd_strong_8_acc']*100:.1f}% vs "
                f"{epsilon_sweep[3]['pgd_strong_8_acc']*100:.1f}% for 8/255 training)."
            ),
            "verdict": "PARTIALLY MATCHED",
        },
    ]

    return {
        "n_test": ms["n_test"],
        "majority_baseline": ms["majority_baseline"],
        "n_seeds": nat["n_seeds"],
        "claims": claims,
        "training_epsilon_sweep_seed42": epsilon_sweep,
        "summary_numbers": {
            "natural_train_sec_mean": nat["train_time_sec"]["mean"],
            "natural_train_sec_std": nat["train_time_sec"]["std"],
            "adv_train_sec_mean": adv["train_time_sec"]["mean"],
            "adv_train_sec_std": adv["train_time_sec"]["std"],
            "train_time_ratio": time_ratio,
            "clean_acc_diff_pp": clean_drop_pp,
        },
    }


def build_claims_figure(summary: dict[str, Any]) -> plt.Figure:
    """Create a 2-panel summary figure for weak-attack gaps and training-epsilon trade-offs."""
    sweep = summary["training_epsilon_sweep_seed42"]
    majority_pct = float(summary["majority_baseline"]) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=140, constrained_layout=True)

    # Panel 1: Training-epsilon sweep (seed 42).
    labels = [row["train_eps_label"] for row in sweep]
    x = np.arange(len(labels))
    w = 0.24
    clean_vals = [row["clean_acc"] * 100.0 for row in sweep]
    pgd4_vals = [row["pgd_strong_4_acc"] * 100.0 for row in sweep]
    pgd8_vals = [row["pgd_strong_8_acc"] * 100.0 for row in sweep]

    axes[0].bar(x - w, clean_vals, width=w, color="#0072B2", label="Clean (0/255)")
    axes[0].bar(
        x, pgd4_vals, width=w, color="#009E73", hatch="//", edgecolor="#0f172a",
        label="PGD-50 (4/255)"
    )
    axes[0].bar(
        x + w, pgd8_vals, width=w, color="#D55E00", hatch="..", edgecolor="#0f172a",
        label="PGD-50 (8/255)"
    )
    axes[0].axhline(
        majority_pct, color="#444444", linestyle="-.", linewidth=1.2, label="Majority (62.5%)"
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5, rotation=10)
    axes[0].set_ylim(0.0, 102.0)
    axes[0].set_ylabel("Test Accuracy (%)", fontsize=9.5)
    axes[0].set_title(
        "Effect of Training Epsilon (Seed 42, n=624)", fontsize=10.5, fontweight="bold"
    )
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(True, axis="y", linestyle=":", alpha=0.55)

    # Panel 2: Weak attack (FGSM) vs Strong attack (PGD-50 w/ 3 restarts) overstatement.
    models_lbl = [
        "Natural\n(@4/255)",
        "Adv eps=2\n(@8/255)",
        "Adv eps=4\n(@8/255)",
        "Adv eps=8\n(@8/255)",
    ]
    ms = load_json("results/multi_seed_summary.json")
    r_eps2 = load_json("results/results_train_eps2_seed42.json")["models"]["adv_trained"]
    r_eps8 = load_json("results/results_train_eps8_seed42.json")["models"]["adv_trained"]

    fgsm_vals = [
        ms["models"]["natural"]["attacks"]["fgsm"]["4"]["accuracy"]["mean"] * 100.0,
        r_eps2["attacks"]["fgsm"]["8"]["accuracy"] * 100.0,
        ms["models"]["adv_trained"]["attacks"]["fgsm"]["8"]["accuracy"]["mean"] * 100.0,
        r_eps8["attacks"]["fgsm"]["8"]["accuracy"] * 100.0,
    ]
    strong_vals = [
        ms["models"]["natural"]["attacks"]["pgd_strong"]["4"]["accuracy"]["mean"] * 100.0,
        r_eps2["attacks"]["pgd_strong"]["8"]["accuracy"] * 100.0,
        ms["models"]["adv_trained"]["attacks"]["pgd_strong"]["8"]["accuracy"]["mean"] * 100.0,
        r_eps8["attacks"]["pgd_strong"]["8"]["accuracy"] * 100.0,
    ]
    x2 = np.arange(len(models_lbl))
    w2 = 0.32
    axes[1].bar(x2 - w2 / 2, fgsm_vals, width=w2, color="#E69F00", label="FGSM (1-step weak)")
    axes[1].bar(
        x2 + w2 / 2, strong_vals, width=w2, color="#CC79A7", hatch="xx", edgecolor="#0f172a",
        label="PGD-50 (3 restarts)"
    )
    axes[1].axhline(majority_pct, color="#444444", linestyle="-.", linewidth=1.2)
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(models_lbl, fontsize=8.5)
    axes[1].set_ylim(0.0, 102.0)
    axes[1].set_ylabel("Test Accuracy (%)", fontsize=9.5)
    axes[1].set_title(
        "Weak Attack (FGSM) Overstates Robustness vs. PGD-50", fontsize=10.5, fontweight="bold"
    )
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(True, axis="y", linestyle=":", alpha=0.55)

    fig.suptitle(
        "AdvMed Lab — Measured Claims Summary (Official PneumoniaMNIST Test Split, n=624)",
        fontsize=11.5,
        fontweight="bold",
    )
    return fig


def main() -> None:
    """Compute claims summary JSON and save publication figures."""
    summary = compute_claims_summary()
    out_json = save_json(summary, "results/claims_summary.json")
    fig_dir = ensure_dir("assets/figures")
    fig = build_claims_figure(summary)
    fig_path = fig_dir / "claims_summary.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"Saved claims summary -> {out_json}")
    print(f"Saved claims figure  -> {fig_path}")
    for c in summary["claims"]:
        print(f"  [{c['id']}] {c['verdict']}: {c['claim']}")


if __name__ == "__main__":
    main()

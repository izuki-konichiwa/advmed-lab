"""Stage 7 unit tests for paper-claims analysis, figures, reports, and UI integration."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import numpy as np

from app import AdvMedService, build_demo
from scripts.analyze_claims import build_claims_figure, compute_claims_summary
from src.results_viz import build_claims_table_rows, build_epsilon_sweep_rows


def test_claims_summary_and_figure_from_real_jsons() -> None:
    """Claims analysis produces exact verdicts and valid matplotlib figure from real JSONs."""
    summary = compute_claims_summary()
    assert summary["n_test"] == 624
    assert summary["n_seeds"] == 3
    assert len(summary["claims"]) == 4
    verdicts = {c["id"]: c["verdict"] for c in summary["claims"]}
    assert verdicts["C1"] == "MATCHED"
    assert verdicts["C2"] == "MATCHED"
    assert verdicts["C3"] == "MATCHED"
    assert verdicts["C4"] == "PARTIALLY MATCHED"

    sweep = summary["training_epsilon_sweep_seed42"]
    assert len(sweep) == 4
    for row in sweep:
        assert np.isfinite(row["clean_acc"])
        assert np.isfinite(row["pgd_strong_4_acc"])

    fig = build_claims_figure(summary)
    assert isinstance(fig, matplotlib.figure.Figure)


def test_results_viz_claims_tables_and_docs_exist() -> None:
    """UI table loaders and Stage 7 markdown reports are populated."""
    claims_rows = build_claims_table_rows("results/claims_summary.json")
    sweep_rows = build_epsilon_sweep_rows("results/claims_summary.json")
    assert len(claims_rows) == 4
    assert len(sweep_rows) == 4

    assert Path("docs/paper_claims.md").read_text(encoding="utf-8").strip()
    assert Path("docs/technical_report.md").read_text(encoding="utf-8").strip()
    assert Path("assets/figures/claims_summary.png").exists()


def test_stage7_demo_loads_claims_and_sweep() -> None:
    """Gradio Blocks UI loads Stage 7 claims table, sweep table, and figure."""
    svc = AdvMedService()
    assert len(svc.claims_rows) == 4
    assert len(svc.sweep_rows) == 4
    assert svc.claims_plot is not None
    demo, _ = build_demo(service=svc)
    assert demo.title == "AdvMed Lab — Medical AI Robustness Demo"

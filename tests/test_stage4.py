"""Stage 4 unit tests for MVP Gradio app, results visualization, and caching."""

from __future__ import annotations

import matplotlib.figure
import numpy as np

from app import AdvMedService, build_demo
from src.results_viz import build_accuracy_vs_epsilon_figure, build_benchmark_table_rows


def test_results_viz_loads_json_without_hardcoding() -> None:
    """Charts and tables load dynamically from results JSON files."""
    fig = build_accuracy_vs_epsilon_figure(
        results_path="results/results.json",
        multi_seed_path="results/multi_seed_summary.json",
    )
    assert isinstance(fig, matplotlib.figure.Figure)

    rows = build_benchmark_table_rows(
        results_path="results/results.json",
        multi_seed_path="results/multi_seed_summary.json",
    )
    assert len(rows) > 0
    assert all(len(row) == 7 for row in rows)


def test_service_inference_bounds_and_cache() -> None:
    """Service loads models once, enforces eps=0 identity, and caches results."""
    svc = AdvMedService()
    assert "natural" in svc.models and "adv_trained" in svc.models
    assert len(svc.sample_choices) == 20
    assert svc.precomputed_plot is not None
    assert len(svc.precomputed_rows) > 0

    clean_res = svc.evaluate_sample(sample_pos=0, model_key="natural", attack_key="pgd", eps_255=0)
    assert np.isclose(clean_res["max_abs_255"], 0.0, atol=1e-6)
    assert np.array_equal(clean_res["orig_img"], clean_res["adv_img"])

    atk_res = svc.evaluate_sample(sample_pos=0, model_key="natural", attack_key="pgd", eps_255=4)
    assert atk_res["max_abs_255"] <= 4.0 + 1e-3
    assert 0.0 <= atk_res["adv_conf"] <= 1.0

    # Second identical call should hit the in-memory cache.
    cached_res = svc.evaluate_sample(sample_pos=0, model_key="natural", attack_key="pgd", eps_255=4)
    assert cached_res is atk_res


def test_build_gradio_demo_constructs() -> None:
    """Gradio Blocks UI constructs cleanly without runtime errors."""
    svc = AdvMedService()
    demo, _ = build_demo(service=svc)
    assert demo.title == "AdvMed Lab — Medical AI Robustness Demo"

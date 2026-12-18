"""Stage 5 unit tests for perturbation metrics, Change Inspector, and lossless export."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import numpy as np
import torch
from PIL import Image

from app import AdvMedService, build_demo
from src.metrics import compute_perturbation_metrics
from src.utils import (
    build_difference_heatmap_figure,
    build_perturbation_histogram_figure,
    export_image_pair_bundle,
    get_top_changed_pixels,
    inspect_pixel,
    make_difference_heatmap_array,
)


def test_perturbation_metrics_match_manual_tiny_example() -> None:
    """L-inf, L2, MAE, % changed, PSNR, and SSIM match exact hand calculation."""
    clean = np.full((4, 4), 100.0 / 255.0, dtype=np.float64)
    adv = clean.copy()
    # Change exactly 4 of 16 pixels (25%): two by +4/255 and two by -3/255.
    adv[0, 0] += 4.0 / 255.0
    adv[0, 1] += 4.0 / 255.0
    adv[1, 0] -= 3.0 / 255.0
    adv[1, 1] -= 3.0 / 255.0

    m = compute_perturbation_metrics(clean, adv, eps_255=4.0)

    expected_linf_255 = 4.0
    expected_l2_255 = float(np.sqrt(4.0**2 + 4.0**2 + 3.0**2 + 3.0**2))  # sqrt(50)
    expected_mae_255 = (4.0 + 4.0 + 3.0 + 3.0) / 16.0  # 14 / 16 = 0.875
    expected_mse_01 = (2 * (4.0 / 255.0) ** 2 + 2 * (3.0 / 255.0) ** 2) / 16.0
    expected_psnr = 10.0 * np.log10(1.0 / expected_mse_01)

    assert np.isclose(m["linf_255"], expected_linf_255, atol=1e-6)
    assert np.isclose(m["l2_255"], expected_l2_255, atol=1e-6)
    assert np.isclose(m["mae_255"], expected_mae_255, atol=1e-6)
    assert m["n_pixels"] == 16
    assert m["n_changed"] == 4
    assert np.isclose(m["pct_changed"], 25.0)
    assert np.isclose(m["psnr_db"], expected_psnr, atol=1e-4)
    assert 0.0 < m["ssim"] <= 1.0
    assert np.isclose(m["uint8_survived_pct"], 100.0)


def test_perturbation_metrics_identical_images() -> None:
    """Identical images should report zero distance, SSIM=1.0, and PSNR=inf."""
    clean = torch.full((1, 28, 28), 0.5, dtype=torch.float32)
    m = compute_perturbation_metrics(clean, clean.clone(), eps_255=0.0)
    assert m["linf_255"] == 0.0
    assert m["l2_255"] == 0.0
    assert m["n_changed"] == 0
    assert m["pct_changed"] == 0.0
    assert m["ssim"] == 1.0
    assert np.isinf(m["psnr_db"])


def test_pixel_inspector_and_top_changed_pixels() -> None:
    """inspect_pixel and get_top_changed_pixels return exact coordinates and deltas."""
    clean = torch.full((1, 8, 8), 120.0 / 255.0, dtype=torch.float32)
    adv = clean.clone()
    adv[0, 2, 5] = 124.0 / 255.0
    adv[0, 6, 1] = 118.0 / 255.0

    px = inspect_pixel(clean, adv, row=2, col=5)
    assert px["row"] == 2 and px["col"] == 5
    assert np.isclose(px["orig_255"], 120.0, atol=1e-4)
    assert np.isclose(px["adv_255"], 124.0, atol=1e-4)
    assert np.isclose(px["delta_255"], 4.0, atol=1e-4)
    assert px["orig_uint8"] == 120 and px["adv_uint8"] == 124

    top_rows = get_top_changed_pixels(clean, adv, top_k=2)
    assert len(top_rows) == 2
    assert top_rows[0][0] == "(2, 5)"
    assert top_rows[1][0] == "(6, 1)"


def test_heatmap_and_histogram_builders(tmp_path: Path) -> None:
    """Heatmap figures, histogram figures, and PNG+npy exports work end-to-end."""
    clean = torch.full((1, 28, 28), 100.0 / 255.0, dtype=torch.float32)
    adv = clean.clone()
    adv[0, 10, 12] += 4.0 / 255.0
    # Sub-0.5/255 change should vanish after 8-bit PNG rounding while preserved in .npy.
    adv[0, 1, 1] += 0.2 / 255.0

    amp_img, max_255, amp_mag = make_difference_heatmap_array(
        clean, adv, amplified=True, scale=4, highlight_rc=(10, 12)
    )
    raw_img, _, raw_mag = make_difference_heatmap_array(
        clean, adv, amplified=False, scale=4, highlight_rc=None
    )
    assert amp_img.shape == (112, 112, 3)
    assert raw_img.shape == (112, 112, 3)
    assert np.isclose(max_255, 4.0, atol=1e-3)
    assert amp_mag > raw_mag and raw_mag == 1.0

    hm_fig = build_difference_heatmap_figure(clean, adv, amplified=True, highlight_rc=(10, 12))
    hist_fig = build_perturbation_histogram_figure(clean, adv)
    assert isinstance(hm_fig, matplotlib.figure.Figure)
    assert isinstance(hist_fig, matplotlib.figure.Figure)

    exported = export_image_pair_bundle(clean, adv, out_dir=tmp_path, prefix="pair")
    assert len(exported) == 5
    clean_png, adv_png, clean_npy, adv_npy, delta_npy = [Path(p) for p in exported]
    assert all(p.exists() for p in (clean_png, adv_png, clean_npy, adv_npy, delta_npy))

    clean_u8 = np.asarray(Image.open(clean_png))
    adv_u8 = np.asarray(Image.open(adv_png))
    assert int(adv_u8[10, 12]) - int(clean_u8[10, 12]) == 4
    assert int(adv_u8[1, 1]) - int(clean_u8[1, 1]) == 0  # vanished in 8-bit PNG

    delta_loaded = np.load(delta_npy)
    assert np.isclose(delta_loaded[1, 1], 0.2, atol=1e-3)  # preserved in float .npy


def test_stage5_demo_constructs_with_inspector() -> None:
    """Gradio Blocks UI constructs cleanly with Stage 5 Change Inspector."""
    svc = AdvMedService()
    res = svc.evaluate_sample(sample_pos=0, model_key="natural", attack_key="pgd", eps_255=4)
    assert "perturbation_metrics" in res
    assert res["perturbation_metrics"]["linf_255"] <= 4.0 + 1e-3
    demo, _ = build_demo(service=svc)
    assert demo.title == "AdvMed Lab — Medical AI Robustness Demo"

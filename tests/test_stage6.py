"""Stage 6 unit tests for Grad-CAM heatmaps and pre-computed paired gallery."""

from __future__ import annotations

from pathlib import Path

import matplotlib.figure
import numpy as np
import torch

from app import AdvMedService, build_demo
from scripts.make_gallery import build_gallery
from src.gradcam import (
    build_gradcam_comparison_figure,
    compute_gradcam,
    render_gradcam_overlay,
)
from src.models import build_resnet18_1ch
from src.utils import load_json, set_seed


def test_gradcam_shape_range_eval_and_no_hook_leak() -> None:
    """Grad-CAM returns [0, 1] heatmap, keeps eval(), and cleans up all hooks."""
    set_seed(42)
    model = build_resnet18_1ch()
    model.train()  # Verify compute_gradcam enforces eval().

    clean = torch.rand(1, 28, 28)
    adv = torch.clamp(clean + 4.0 / 255.0, 0.0, 1.0)

    target_layer = model.backbone.layer4[-1]
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0

    cam_clean, pred_c, conf_c = compute_gradcam(model, clean)
    cam_adv, pred_a, conf_a = compute_gradcam(model, adv)

    assert model.training is False
    assert len(target_layer._forward_hooks) == 0
    assert len(target_layer._backward_hooks) == 0
    assert cam_clean.shape == (28, 28)
    assert cam_adv.shape == (28, 28)
    assert float(cam_clean.min()) >= 0.0 and float(cam_clean.max()) <= 1.0
    assert float(cam_adv.min()) >= 0.0 and float(cam_adv.max()) <= 1.0
    assert pred_c in (0, 1) and pred_a in (0, 1)
    assert 0.0 <= conf_c <= 1.0 and 0.0 <= conf_a <= 1.0

    overlay = render_gradcam_overlay(clean, cam_clean, scale=4)
    assert overlay.shape == (112, 112, 3)

    fig = build_gradcam_comparison_figure(
        clean, adv, cam_clean, cam_adv, "Clean", "Attacked"
    )
    assert isinstance(fig, matplotlib.figure.Figure)


def test_make_gallery_creates_paired_images_and_metadata(tmp_path: Path) -> None:
    """Gallery builder creates lossless PNGs and full metadata JSON."""
    meta = build_gallery(
        models_dir="models",
        samples_path="assets/samples/pneumonia_test_samples_28.npz",
        out_dir=tmp_path,
        per_class=1,
        epsilons=(1, 4),
        pgd_steps=2,
        seed=42,
    )
    assert meta["n_samples"] == 2
    assert meta["n_attacked_variants"] == 2 * 2 * 2 * 2  # 2 samples * 2 models * 2 atks * 2 eps

    json_path = tmp_path / "gallery_metadata.json"
    assert json_path.exists()
    loaded = load_json(json_path)
    assert len(loaded["samples"]) == 2

    first = loaded["samples"][0]
    assert first["true_label"] in ("Normal", "Pneumonia")
    assert (tmp_path / first["clean_image_path"]).exists()
    variant = first["variants"]["natural"]["pgd"]["4"]
    assert (tmp_path / variant["image_path"]).exists()
    assert 0.0 <= variant["confidence"] <= 1.0
    assert np.isclose(variant["metrics"]["linf_255"], 4.0, atol=1.0)
    assert "ssim" in variant["metrics"] and "psnr_db" in variant["metrics"]


def test_stage6_demo_loads_gallery_and_gradcam() -> None:
    """App service loads pre-computed gallery and builds Grad-CAM/Gallery tabs cleanly."""
    svc = AdvMedService()
    assert svc.gallery_meta is not None
    assert len(svc.gallery_choices) == 6
    demo, _ = build_demo(service=svc)
    assert demo.title == "AdvMed Lab — Medical AI Robustness Demo"

"""Grad-CAM attention visualization for 1-channel NormalizedResNet18."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image

from src.models import NormalizedResNet18

matplotlib.use("Agg")


def compute_gradcam(
    model: NormalizedResNet18,
    image_tensor: torch.Tensor,
    target_class: int | None = None,
) -> tuple[np.ndarray, int, float]:
    """Compute a [0, 1] Grad-CAM heatmap at input resolution for one [0, 1] image.

    Args:
        model: NormalizedResNet18 classifier.
        image_tensor: Input tensor of shape (1, 1, H, W) or (1, H, W) in [0, 1].
        target_class: Class index to explain; defaults to the model's top prediction.

    Returns:
        (cam_2d_float_in_0_1, explained_class_idx, explained_class_probability)
    """
    model.eval()
    x = image_tensor.detach().clone()
    if x.ndim == 3:
        x = x.unsqueeze(0)
    if x.ndim != 4 or x.size(0) != 1:
        raise ValueError(f"Expected single image tensor, got shape {tuple(x.shape)}.")

    device = next(model.parameters()).device
    x = x.to(device, dtype=torch.float32)

    activations: list[torch.Tensor] = []
    gradients: list[torch.Tensor] = []

    target_layer = model.backbone.layer4[-1]
    fwd_handle = target_layer.register_forward_hook(
        lambda _mod, _inp, out: activations.append(out.detach())
    )
    bwd_handle = target_layer.register_full_backward_hook(
        lambda _mod, _grad_in, grad_out: gradients.append(grad_out[0].detach())
    )

    try:
        with torch.enable_grad():
            x.requires_grad_(True)
            logits = model(x)
            probs = torch.softmax(logits, dim=1)
            pred_idx = int(torch.argmax(probs, dim=1).item())
            cls_idx = pred_idx if target_class is None else int(target_class)
            conf = float(probs[0, cls_idx].item())

            model.zero_grad(set_to_none=True)
            logits[0, cls_idx].backward()

        act = activations[0]  # (1, C, h, w)
        grad = gradients[0]  # (1, C, h, w)
        weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = torch.sum(weights * act, dim=1, keepdim=True)  # (1, 1, h, w)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=(x.size(2), x.size(3)),
            mode="bilinear",
            align_corners=False,
        )
        cam_2d = cam.squeeze().cpu().numpy().astype(np.float32)
        max_val = float(np.max(cam_2d))
        if max_val > 1e-8:
            cam_2d = cam_2d / max_val
        else:
            cam_2d = np.zeros_like(cam_2d, dtype=np.float32)
        return np.clip(cam_2d, 0.0, 1.0), cls_idx, conf
    finally:
        fwd_handle.remove()
        bwd_handle.remove()
        model.zero_grad(set_to_none=True)


def render_gradcam_overlay(
    image_tensor: torch.Tensor,
    cam_2d: np.ndarray,
    scale: int = 8,
    alpha: float = 0.48,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over a grayscale X-ray and upscale crisply."""
    img_2d = image_tensor.detach().cpu().squeeze().numpy().astype(np.float32)
    img_rgb = np.stack([img_2d, img_2d, img_2d], axis=-1)

    cmap = colormaps.get_cmap("inferno")
    heat_rgb = cmap(np.clip(cam_2d, 0.0, 1.0))[..., :3].astype(np.float32)

    blended = np.clip((1.0 - alpha) * img_rgb + alpha * heat_rgb, 0.0, 1.0)
    blended_u8 = np.clip(np.rint(blended * 255.0), 0, 255).astype(np.uint8)
    pil_img = Image.fromarray(blended_u8, mode="RGB")
    if scale > 1:
        w, h = pil_img.size
        pil_img = pil_img.resize((w * scale, h * scale), resample=Image.Resampling.NEAREST)
    return np.asarray(pil_img)


def build_gradcam_comparison_figure(
    clean_tensor: torch.Tensor,
    adv_tensor: torch.Tensor,
    clean_cam: np.ndarray,
    adv_cam: np.ndarray,
    clean_title: str,
    adv_title: str,
) -> plt.Figure:
    """Plot Original Grad-CAM, Attacked Grad-CAM, and Attention Shift side-by-side."""
    clean_2d = clean_tensor.detach().cpu().squeeze().numpy()
    adv_2d = adv_tensor.detach().cpu().squeeze().numpy()
    cam_diff = adv_cam - clean_cam

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1), dpi=130, constrained_layout=True)

    axes[0].imshow(clean_2d, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    im0 = axes[0].imshow(clean_cam, cmap="inferno", vmin=0.0, vmax=1.0, alpha=0.50)
    axes[0].set_title(clean_title, fontsize=10, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(adv_2d, cmap="gray", vmin=0.0, vmax=1.0, interpolation="nearest")
    axes[1].imshow(adv_cam, cmap="inferno", vmin=0.0, vmax=1.0, alpha=0.50)
    axes[1].set_title(adv_title, fontsize=10, fontweight="bold")
    axes[1].axis("off")

    im2 = axes[2].imshow(cam_diff, cmap="coolwarm", vmin=-1.0, vmax=1.0, interpolation="nearest")
    axes[2].set_title("Attention Shift (Attacked − Original)", fontsize=10, fontweight="bold")
    axes[2].axis("off")

    cbar0 = fig.colorbar(im0, ax=axes[:2], fraction=0.025, pad=0.02)
    cbar0.set_label("Grad-CAM Importance [0, 1]", fontsize=8.5)
    cbar2 = fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)
    cbar2.set_label("Shift (Blue=Lost, Red=Gained)", fontsize=8.5)

    fig.suptitle(
        "Grad-CAM Spatial Attention Comparison (Layer4 Final Block)",
        fontsize=11.5,
        fontweight="bold",
    )
    return fig

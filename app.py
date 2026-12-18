"""AdvMed Lab — Interactive Gradio Web App (MVP + Change Inspector + Grad-CAM & Gallery)."""

from __future__ import annotations

import tempfile
from collections import OrderedDict
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch
from PIL import Image

from src.attacks import DEMO_MAX_PGD_STEPS, WEAK_ATTACK_NOTE, generate_adversarial_examples
from src.data import CLASS_NAMES
from src.gradcam import (
    build_gradcam_comparison_figure,
    compute_gradcam,
    render_gradcam_overlay,
)
from src.metrics import compute_perturbation_metrics
from src.models import NormalizedResNet18, load_checkpoint
from src.results_viz import (
    build_accuracy_vs_epsilon_figure,
    build_benchmark_table_rows,
    build_claims_table_rows,
    build_epsilon_sweep_rows,
)
from src.utils import (
    build_difference_heatmap_figure,
    build_perturbation_histogram_figure,
    export_image_pair_bundle,
    get_device,
    get_top_changed_pixels,
    inspect_pixel,
    load_curated_test_samples,
    load_json,
    make_difference_heatmap_array,
    make_magnified_noise_array,
    tensor_to_display_array,
)

DISCLAIMER_TEXT = (
    "Educational research demo. Not a medical device. Not for diagnosis or clinical use."
)
PRIVACY_TEXT = "No image uploads. No user data storage. No individual tracking."
DISPLAY_SCALE = 8

MODEL_LABELS = {
    "natural": "Natural (ResNet-18)",
    "adv_trained": "Adversarially Trained (PGD-7, eps=4/255)",
}
MODEL_KEY_BY_LABEL = {v: k for k, v in MODEL_LABELS.items()}

ATTACK_LABELS = {
    "fgsm": "FGSM (Fast 1-step)",
    "pgd": f"PGD ({DEMO_MAX_PGD_STEPS}-step iterative)",
}
ATTACK_KEY_BY_LABEL = {v: k for k, v in ATTACK_LABELS.items()}

CUSTOM_CSS = """
.disclaimer-banner {
    background: #1f2937;
    color: #f9fafb;
    border: 2px solid #f59e0b;
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 12px;
}
.pred-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 8px;
}
.pred-card {
    border-radius: 10px;
    padding: 14px 16px;
    border: 2px solid #475569;
    background: #0f172a;
    color: #f8fafc;
}
.pred-card-ok {
    border-color: #22c55e;
}
.pred-card-wrong {
    border-color: #ef4444;
    background: #2b1215;
}
.pred-badge {
    display: inline-block;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 0.85rem;
    margin-top: 6px;
}
.badge-ok {
    background: #14532d;
    color: #dcfce7;
    border: 1px solid #22c55e;
}
.badge-wrong {
    background: #7f1d1d;
    color: #fee2e2;
    border: 1px solid #ef4444;
}
@media (max-width: 720px) {
    .pred-grid { grid-template-columns: 1fr; }
}
"""


def _select_checkpoint(models_dir: Path, preferred_name: str, fallback_glob: str) -> Path:
    """Pick the full trained checkpoint if present, otherwise fall back cleanly."""
    preferred = models_dir / preferred_name
    if preferred.exists():
        return preferred
    candidates = sorted(models_dir.glob(fallback_glob))
    non_quick = [p for p in candidates if "quick" not in p.name]
    if non_quick:
        return non_quick[0]
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"No matching checkpoint found in '{models_dir}' for '{preferred_name}'."
    )


class AdvMedService:
    """Startup-loaded model, dataset sample, and cached inference service for the UI."""

    def __init__(
        self,
        models_dir: str | Path = "models",
        samples_path: str | Path = "assets/samples/pneumonia_test_samples_28.npz",
        results_path: str | Path = "results/results.json",
        multi_seed_path: str | Path = "results/multi_seed_summary.json",
        cache_size: int = 256,
    ) -> None:
        self.device = get_device()
        self.models_dir = Path(models_dir)
        self.cache_size = cache_size
        self._cache: OrderedDict[tuple[int, str, str, int], dict[str, Any]] = OrderedDict()

        nat_path = _select_checkpoint(
            self.models_dir, "resnet18_natural_img28_seed42.pt", "resnet18_natural*.pt"
        )
        adv_path = _select_checkpoint(
            self.models_dir, "resnet18_adv_eps4_img28_seed42.pt", "resnet18_adv*.pt"
        )

        self.models: dict[str, NormalizedResNet18] = {}
        self.model_meta: dict[str, dict[str, Any]] = {}
        self.checkpoint_paths: dict[str, str] = {}

        for key, ckpt_path in (("natural", nat_path), ("adv_trained", adv_path)):
            model, meta = load_checkpoint(ckpt_path, device=self.device)
            model.eval()
            self.models[key] = model
            self.model_meta[key] = meta
            self.checkpoint_paths[key] = ckpt_path.name

        images, labels, test_indices = load_curated_test_samples(samples_path=samples_path)
        self.samples_images = images
        self.samples_labels = labels
        self.samples_test_indices = test_indices
        self.image_height = int(images.shape[1])
        self.image_width = int(images.shape[2])
        self.sample_choices = [
            f"Sample {idx + 1:02d} (Test #{int(test_idx):03d}) — True: {CLASS_NAMES[int(lbl)]}"
            for idx, (lbl, test_idx) in enumerate(zip(labels, test_indices, strict=True))
        ]
        self.choice_to_pos = {label: i for i, label in enumerate(self.sample_choices)}

        self.results_path = Path(results_path)
        self.multi_seed_path = Path(multi_seed_path)
        self.claims_path = Path("results/claims_summary.json")
        self.precomputed_plot = self._safe_build_plot()
        self.precomputed_rows = self._safe_build_rows()
        self.claims_rows = self._safe_build_claims_rows()
        self.sweep_rows = self._safe_build_sweep_rows()
        self.claims_plot = self._safe_build_claims_plot()
        self.loaded_results_label = self._detect_results_source()

        self.gallery_dir = Path("assets/gallery")
        gallery_json = self.gallery_dir / "gallery_metadata.json"
        self.gallery_meta = load_json(gallery_json) if gallery_json.exists() else None
        self.gallery_samples_by_label: dict[str, dict[str, Any]] = {}
        self.gallery_choices: list[str] = []
        if self.gallery_meta:
            for item in self.gallery_meta.get("samples", []):
                lbl = f"{item['sample_id']} — True: {item['true_label']}"
                self.gallery_choices.append(lbl)
                self.gallery_samples_by_label[lbl] = item

    def _detect_results_source(self) -> str:
        if self.multi_seed_path.exists():
            return "results/multi_seed_summary.json (3-seed mean ± std) & results/results.json"
        if self.results_path.exists():
            return "results/results.json"
        return "No evaluation JSON found"

    def _safe_build_plot(self) -> Any:
        try:
            return build_accuracy_vs_epsilon_figure(self.results_path, self.multi_seed_path)
        except Exception:
            return None

    def _safe_build_rows(self) -> list[list[str]]:
        try:
            return build_benchmark_table_rows(self.results_path, self.multi_seed_path)
        except Exception:
            return []

    def _safe_build_claims_rows(self) -> list[list[str]]:
        try:
            return build_claims_table_rows(self.claims_path)
        except Exception:
            return []

    def _safe_build_sweep_rows(self) -> list[list[str]]:
        try:
            return build_epsilon_sweep_rows(self.claims_path)
        except Exception:
            return []

    def _safe_build_claims_plot(self) -> Any:
        try:
            if not self.claims_path.exists():
                return None
            from scripts.analyze_claims import build_claims_figure

            return build_claims_figure(load_json(self.claims_path))
        except Exception:
            return None

    @torch.no_grad()
    def _predict_single(self, model: NormalizedResNet18, x: torch.Tensor) -> tuple[int, float]:
        """Return (predicted_class_index, confidence_in_0_1) for one image tensor."""
        model.eval()
        probs = torch.softmax(model(x), dim=1)[0]
        pred_idx = int(torch.argmax(probs).item())
        conf = float(probs[pred_idx].item())
        return pred_idx, conf

    def evaluate_sample(
        self,
        sample_pos: int,
        model_key: str,
        attack_key: str,
        eps_255: int,
    ) -> dict[str, Any]:
        """Run or retrieve a cached single-image attack and compute display & metric data."""
        cache_key = (int(sample_pos), model_key, attack_key, int(eps_255))
        if cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        if model_key not in self.models:
            raise ValueError(f"Unknown model key '{model_key}'.")

        model = self.models[model_key]
        true_idx = int(self.samples_labels[sample_pos])
        clean_tensor = (
            torch.from_numpy(self.samples_images[sample_pos])
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
        )
        label_tensor = torch.tensor([true_idx], dtype=torch.long, device=self.device)

        clean_pred, clean_conf = self._predict_single(model, clean_tensor)
        adv_tensor = generate_adversarial_examples(
            model=model,
            images=clean_tensor,
            labels=label_tensor,
            attack_name=attack_key,
            eps_255=float(eps_255),
            steps=DEMO_MAX_PGD_STEPS,
            for_demo=True,
        )
        adv_pred, adv_conf = self._predict_single(model, adv_tensor)

        clean_cpu = clean_tensor[0].detach().cpu()
        adv_cpu = adv_tensor[0].detach().cpu()
        orig_img = tensor_to_display_array(clean_cpu, scale=DISPLAY_SCALE)
        adv_img = tensor_to_display_array(adv_cpu, scale=DISPLAY_SCALE)
        noise_img, max_abs_255, magnification = make_magnified_noise_array(
            clean_cpu, adv_cpu, scale=DISPLAY_SCALE
        )
        pert_metrics = compute_perturbation_metrics(clean_cpu, adv_cpu, eps_255=float(eps_255))

        result = {
            "sample_pos": sample_pos,
            "test_index": int(self.samples_test_indices[sample_pos]),
            "true_idx": true_idx,
            "true_label": CLASS_NAMES[true_idx],
            "model_key": model_key,
            "model_label": MODEL_LABELS[model_key],
            "checkpoint": self.checkpoint_paths[model_key],
            "attack_key": attack_key,
            "attack_label": ATTACK_LABELS[attack_key],
            "eps_255": int(eps_255),
            "clean_pred": clean_pred,
            "clean_label": CLASS_NAMES[clean_pred],
            "clean_conf": clean_conf,
            "adv_pred": adv_pred,
            "adv_label": CLASS_NAMES[adv_pred],
            "adv_conf": adv_conf,
            "clean_tensor": clean_cpu,
            "adv_tensor": adv_cpu,
            "orig_img": orig_img,
            "noise_img": noise_img,
            "adv_img": adv_img,
            "max_abs_255": max_abs_255,
            "magnification": magnification,
            "perturbation_metrics": pert_metrics,
        }

        self._cache[cache_key] = result
        if len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result


def _format_prediction_cards(res: dict[str, Any]) -> str:
    """Render high-contrast, non-color-only prediction comparison cards."""
    true_label = escape(res["true_label"])
    clean_ok = res["clean_pred"] == res["true_idx"]
    adv_ok = res["adv_pred"] == res["true_idx"]

    clean_cls = "pred-card pred-card-ok" if clean_ok else "pred-card pred-card-wrong"
    clean_badge_cls = "pred-badge badge-ok" if clean_ok else "pred-badge badge-wrong"
    clean_badge = "✓ CORRECT" if clean_ok else "✗ WRONG"

    adv_cls = "pred-card pred-card-ok" if adv_ok else "pred-card pred-card-wrong"
    adv_badge_cls = "pred-badge badge-ok" if adv_ok else "pred-badge badge-wrong"
    if adv_ok:
        adv_badge = "✓ STILL CORRECT"
    elif clean_ok:
        adv_badge = "⚠ FOOLED (WRONG)"
    else:
        adv_badge = "✗ WRONG"

    return f"""
<div style="margin-bottom:6px; font-size:0.95rem;">
  <strong>True Diagnosis (Ground Truth):</strong> {true_label}
  &nbsp;|&nbsp; <strong>Model:</strong> {escape(res["model_label"])}
  <span style="opacity:0.8;">({escape(res["checkpoint"])})</span>
</div>
<div class="pred-grid">
  <div class="{clean_cls}">
    <div style="font-size:0.85rem; opacity:0.85;">BEFORE ATTACK (Clean Image)</div>
    <div style="font-size:1.25rem; font-weight:700; margin-top:4px;">
      {escape(res["clean_label"])} ({res["clean_conf"] * 100:.1f}%)
    </div>
    <span class="{clean_badge_cls}">{clean_badge}</span>
  </div>
  <div class="{adv_cls}">
    <div style="font-size:0.85rem; opacity:0.85;">
      AFTER ATTACK ({escape(res["attack_label"])}, eps={res["eps_255"]}/255)
    </div>
    <div style="font-size:1.25rem; font-weight:700; margin-top:4px;">
      {escape(res["adv_label"])} ({res["adv_conf"] * 100:.1f}%)
    </div>
    <span class="{adv_badge_cls}">{adv_badge}</span>
  </div>
</div>
"""


def _format_plain_explanation(res: dict[str, Any]) -> str:
    """Generate a plain-English 'What is happening?' explanation for students & clinicians."""
    eps = res["eps_255"]
    pct_scale = (eps / 255.0) * 100.0
    true_lbl = res["true_label"]
    clean_lbl = res["clean_label"]
    adv_lbl = res["adv_label"]
    clean_ok = res["clean_pred"] == res["true_idx"]
    adv_ok = res["adv_pred"] == res["true_idx"]

    if eps == 0:
        return (
            "### What is happening?\n"
            "- **Epsilon is 0/255 (no noise added):** The attacked image is identical to the "
            "original X-ray (`max pixel change = 0.00 / 255`).\n"
            f"- The **{res['model_label']}** predicts **{clean_lbl}** "
            f"({res['clean_conf'] * 100:.1f}% confidence) for a true **{true_lbl}** scan.\n"
            "- Move the **Epsilon** slider above `0` to see how tiny pixel nudges affect the AI."
        )

    atk_desc = (
        "**FGSM** looks at the model's gradient once and nudges every pixel by up to "
        f"`±{eps}/255` in a single step."
        if res["attack_key"] == "fgsm"
        else f"**PGD ({DEMO_MAX_PGD_STEPS} steps)** takes {DEMO_MAX_PGD_STEPS} smaller guided "
        f"steps inside the `±{eps}/255` budget, making it much better at finding weak spots."
    )

    visibility_note = (
        "\n- **Stress-test mode note:** Because `eps > 8/255`, this perturbation exceeds the "
        "standard imperceptible budget and is meant for demonstrating when noise becomes visible."
        if eps > 8
        else ""
    )

    if clean_ok and not adv_ok:
        outcome_line = (
            f"**Result — Model was fooled:** On the untouched X-ray, the AI got it right "
            f"(**{clean_lbl}**, {res['clean_conf'] * 100:.1f}%). After changing pixels by at most "
            f"**{res['max_abs_255']:.2f} / 255** (~{pct_scale:.2f}% of full brightness), "
            f"the scan looks similar to human eyes, yet the AI flipped to **{adv_lbl}** "
            f"({res['adv_conf'] * 100:.1f}% confidence)."
        )
    elif clean_ok and adv_ok:
        conf_diff = (res["adv_conf"] - res["clean_conf"]) * 100.0
        outcome_line = (
            f"**Result — Model resisted this attack:** The AI stayed **✓ CORRECT ({adv_lbl})** "
            f"with confidence changing by `{conf_diff:+.1f}%` (from {res['clean_conf'] * 100:.1f}% "
            f"to {res['adv_conf'] * 100:.1f}%). Try increasing epsilon or switching between "
            "Natural and Adversarially Trained models to compare."
        )
    else:
        outcome_line = (
            f"**Result — Clean image was already misclassified:** Even before adding noise, "
            f"this model predicted **{clean_lbl}** instead of **{true_lbl}**. After the attack, "
            f"it predicted **{adv_lbl}** ({res['adv_conf'] * 100:.1f}%)."
        )

    return (
        "### What is happening?\n"
        f"- {atk_desc}\n"
        f"- {outcome_line}\n"
        "- **Noise panel note:** Real pixel changes of `1–8 / 255` are nearly invisible, so the "
        f"middle panel is **magnified ~{res['magnification']:.0f}× for display** "
        "(blue = darkened pixel, gray = unchanged, red = brightened pixel)."
        f"{visibility_note}"
    )


def _format_pixel_readout_html(pixel_info: dict[str, Any]) -> str:
    """Render accessible readout card for a single inspected (row, col) pixel."""
    sign_str = f"{pixel_info['delta_255']:+.3f}"
    changed_flag = abs(pixel_info["delta_255"]) > 1e-4
    card_cls = "pred-card pred-card-wrong" if changed_flag else "pred-card"
    u8_note = (
        f"{pixel_info['orig_uint8']} → {pixel_info['adv_uint8']} ({pixel_info['uint8_diff']:+d})"
    )
    return f"""
<div class="{card_cls}" role="region" aria-label="Inspected Pixel Details">
  <div style="font-size:0.9rem; opacity:0.88;">
    <strong>Inspected Pixel Coordinate:</strong> Row {pixel_info['row']}, Col {pixel_info['col']}
  </div>
  <div style="display:grid; grid-template-columns:repeat(4, minmax(110px, 1fr));
              gap:8px; margin-top:8px;">
    <div>
      <div style="font-size:0.78rem; opacity:0.8;">Original (/255)</div>
      <div style="font-size:1.15rem; font-weight:700;">{pixel_info['orig_255']:.2f}</div>
      <div style="font-size:0.75rem; opacity:0.75;">float: {pixel_info['orig_01']:.4f}</div>
    </div>
    <div>
      <div style="font-size:0.78rem; opacity:0.8;">Attacked (/255)</div>
      <div style="font-size:1.15rem; font-weight:700;">{pixel_info['adv_255']:.2f}</div>
      <div style="font-size:0.75rem; opacity:0.75;">float: {pixel_info['adv_01']:.4f}</div>
    </div>
    <div>
      <div style="font-size:0.78rem; opacity:0.8;">Signed Change (1/255)</div>
      <div style="font-size:1.15rem; font-weight:700;">{sign_str}</div>
      <div style="font-size:0.75rem; opacity:0.75;">|Δ|: {pixel_info['abs_delta_255']:.3f}</div>
    </div>
    <div>
      <div style="font-size:0.78rem; opacity:0.8;">8-bit PNG Value</div>
      <div style="font-size:1.1rem; font-weight:700;">{u8_note}</div>
      <div style="font-size:0.75rem; opacity:0.75;">nearest integer 0–255</div>
    </div>
  </div>
</div>
"""


def _format_metrics_rows(m: dict[str, Any]) -> list[list[str]]:
    """Convert perturbation metrics dict into readable table rows."""
    budget = m["eps_budget_255"]
    budget_str = f"{budget:.1f} / 255" if budget is not None else "—"
    psnr_str = "∞ (identical)" if np.isinf(m["psnr_db"]) else f"{m['psnr_db']:.2f} dB"
    return [
        ["L-inf (Max Single-Pixel Change)", f"{m['linf_255']:.3f} / 255", f"Budget: {budget_str}"],
        ["L2 Norm (Euclidean Distance)", f"{m['l2_255']:.2f} / 255", f"{m['l2_01']:.4f} in [0,1]"],
        ["Mean Absolute Change (MAE)", f"{m['mae_255']:.3f} / 255", f"{m['mae_01']:.5f} in [0,1]"],
        [
            "Pixels Changed (> 1e-6)",
            f"{m['pct_changed']:.1f}%",
            f"{m['n_changed']} of {m['n_pixels']} pixels",
        ],
        ["SSIM (Structural Similarity)", f"{m['ssim']:.5f}", "1.00000 = visually identical"],
        ["PSNR (Signal-to-Noise)", psnr_str, "Higher = less distortion"],
        [
            "8-bit PNG Survival Rate",
            f"{m['uint8_survived_pct']:.1f}%",
            f"{m['uint8_changed_pixels']} pixels differ after rounding",
        ],
    ]


def _outcome_label(true_idx: int, clean_pred: int, adv_pred: int) -> str:
    """Accessible non-color-only outcome string for comparison table."""
    if adv_pred == true_idx:
        return "✓ Still Correct"
    if clean_pred == true_idx:
        return "⚠ Fooled (Wrong)"
    return "✗ Wrong (Clean & Adv)"


def build_demo(service: AdvMedService | None = None) -> tuple[gr.Blocks, AdvMedService]:
    """Construct the Stage 5 Gradio interface (MVP + Change Inspector)."""
    svc = service or AdvMedService()
    export_dir = Path(tempfile.gettempdir()) / "advmed_lab_exports"

    def run_single_attack(
        sample_choice: str,
        model_label: str,
        attack_label: str,
        eps_255: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str, str, str]:
        try:
            pos = svc.choice_to_pos.get(sample_choice, 0)
            model_key = MODEL_KEY_BY_LABEL[model_label]
            attack_key = ATTACK_KEY_BY_LABEL[attack_label]
            res = svc.evaluate_sample(pos, model_key, attack_key, int(eps_255))

            noise_caption = (
                f"**Noise (magnified for display):** Max change = `{res['max_abs_255']:.2f} / 255` "
                f"| Scale = `~{res['magnification']:.1f}×` "
                "(Blue = darker, Gray = 0 change, Red = brighter)"
            )
            return (
                res["orig_img"],
                res["noise_img"],
                res["adv_img"],
                noise_caption,
                _format_prediction_cards(res),
                _format_plain_explanation(res),
            )
        except Exception as exc:
            err_html = (
                f"<div class='pred-card pred-card-wrong'>"
                f"<strong>Error running attack:</strong> {escape(str(exc))}</div>"
            )
            return None, None, None, "Error generating noise visualization.", err_html, str(exc)

    def compare_both_models(
        sample_choice: str,
        attack_label: str,
        eps_255: int,
    ) -> tuple[list[list[str]], str]:
        try:
            pos = svc.choice_to_pos.get(sample_choice, 0)
            attack_key = ATTACK_KEY_BY_LABEL[attack_label]
            rows: list[list[str]] = []
            for key in ("natural", "adv_trained"):
                res = svc.evaluate_sample(pos, key, attack_key, int(eps_255))
                clean_str = f"{res['clean_label']} ({res['clean_conf'] * 100:.1f}%)"
                adv_str = f"{res['adv_label']} ({res['adv_conf'] * 100:.1f}%)"
                outcome = _outcome_label(res["true_idx"], res["clean_pred"], res["adv_pred"])
                rows.append(
                    [
                        MODEL_LABELS[key],
                        clean_str,
                        adv_str,
                        outcome,
                        f"{res['max_abs_255']:.2f} / 255",
                    ]
                )
            true_name = CLASS_NAMES[int(svc.samples_labels[pos])]
            note = (
                f"Compared both models on **{sample_choice}** "
                f"(True label: **{true_name}**) under **{attack_label}** "
                f"at `eps={int(eps_255)}/255`."
            )
            return rows, note
        except Exception as exc:
            return [], f"Error comparing models: {exc}"

    def run_change_inspector(
        sample_choice: str,
        model_label: str,
        attack_label: str,
        eps_255: int,
        amplified: bool,
        row: int,
        col: int,
    ) -> tuple[
        str,
        np.ndarray | None,
        Any,
        str,
        list[list[str]],
        list[list[str]],
        Any,
    ]:
        try:
            pos = svc.choice_to_pos.get(sample_choice, 0)
            model_key = MODEL_KEY_BY_LABEL[model_label]
            attack_key = ATTACK_KEY_BY_LABEL[attack_label]
            res = svc.evaluate_sample(pos, model_key, attack_key, int(eps_255))
            clean_t = res["clean_tensor"]
            adv_t = res["adv_tensor"]
            rc = (int(row), int(col))

            clickable_map, max_abs_255, mag = make_difference_heatmap_array(
                clean_t, adv_t, amplified=bool(amplified), scale=DISPLAY_SCALE, highlight_rc=rc
            )
            heatmap_fig = build_difference_heatmap_figure(
                clean_t, adv_t, amplified=bool(amplified), highlight_rc=rc
            )
            hist_fig = build_perturbation_histogram_figure(clean_t, adv_t)
            pixel_info = inspect_pixel(clean_t, adv_t, int(row), int(col))
            metrics_rows = _format_metrics_rows(res["perturbation_metrics"])
            top_rows = get_top_changed_pixels(clean_t, adv_t, top_k=10)

            scale_text = (
                f"Amplified (~{mag:.1f}×)"
                if amplified
                else "True 1× (±255/255 — shows why changes look invisible)"
            )
            header = (
                f"**Inspecting:** {sample_choice} | **Model:** {model_label} | "
                f"**Attack:** {attack_label} @ `eps={int(eps_255)}/255` | "
                f"**Heatmap:** {scale_text} | **Max |Δ|:** `{max_abs_255:.2f}/255`"
            )
            return (
                header,
                clickable_map,
                heatmap_fig,
                _format_pixel_readout_html(pixel_info),
                metrics_rows,
                top_rows,
                hist_fig,
            )
        except Exception as exc:
            err = (
                "<div class='pred-card pred-card-wrong'>"
                f"Inspector error: {escape(str(exc))}</div>"
            )
            return f"Error: {exc}", None, None, err, [], [], None

    def on_map_select(evt: gr.SelectData) -> tuple[int, int]:
        """Map a click on the upscaled pixel map back to original (row, col) coordinates."""
        if evt.index is None:
            return 0, 0
        x_px, y_px = int(evt.index[0]), int(evt.index[1])
        col = max(0, min(x_px // DISPLAY_SCALE, svc.image_width - 1))
        row = max(0, min(y_px // DISPLAY_SCALE, svc.image_height - 1))
        return row, col

    def jump_to_max_pixel(
        sample_choice: str,
        model_label: str,
        attack_label: str,
        eps_255: int,
    ) -> tuple[int, int]:
        pos = svc.choice_to_pos.get(sample_choice, 0)
        res = svc.evaluate_sample(
            pos, MODEL_KEY_BY_LABEL[model_label], ATTACK_KEY_BY_LABEL[attack_label], int(eps_255)
        )
        delta = (res["adv_tensor"] - res["clean_tensor"]).squeeze().numpy()
        r, c = np.unravel_index(int(np.argmax(np.abs(delta))), delta.shape)
        return int(r), int(c)

    def export_pair_files(
        sample_choice: str,
        model_label: str,
        attack_label: str,
        eps_255: int,
    ) -> tuple[list[str], str]:
        pos = svc.choice_to_pos.get(sample_choice, 0)
        model_key = MODEL_KEY_BY_LABEL[model_label]
        attack_key = ATTACK_KEY_BY_LABEL[attack_label]
        res = svc.evaluate_sample(pos, model_key, attack_key, int(eps_255))
        prefix = f"sample{pos + 1:02d}_{model_key}_{attack_key}_eps{int(eps_255)}"
        paths = export_image_pair_bundle(
            res["clean_tensor"], res["adv_tensor"], out_dir=export_dir, prefix=prefix
        )
        note = (
            f"Exported 5 files for `{prefix}`: lossless PNGs + raw float32 `.npy` arrays. "
            "**Important:** Changes smaller than `~0.5/255` can vanish when rounded to 8-bit PNG; "
            "the `.npy` files preserve exact floating-point pixel values."
        )
        return paths, note

    def run_gradcam_view(
        sample_choice: str,
        model_label: str,
        attack_label: str,
        eps_255: int,
    ) -> tuple[np.ndarray | None, np.ndarray | None, Any, str]:
        try:
            pos = svc.choice_to_pos.get(sample_choice, 0)
            model_key = MODEL_KEY_BY_LABEL[model_label]
            attack_key = ATTACK_KEY_BY_LABEL[attack_label]
            res = svc.evaluate_sample(pos, model_key, attack_key, int(eps_255))
            model = svc.models[model_key]

            clean_cam, c_cls, c_conf = compute_gradcam(model, res["clean_tensor"])
            adv_cam, a_cls, a_conf = compute_gradcam(model, res["adv_tensor"])
            clean_overlay = render_gradcam_overlay(
                res["clean_tensor"], clean_cam, scale=DISPLAY_SCALE
            )
            adv_overlay = render_gradcam_overlay(
                res["adv_tensor"], adv_cam, scale=DISPLAY_SCALE
            )

            clean_title = f"Original: {CLASS_NAMES[c_cls]} ({c_conf * 100:.1f}%)"
            adv_title = f"Attacked: {CLASS_NAMES[a_cls]} ({a_conf * 100:.1f}%)"
            fig = build_gradcam_comparison_figure(
                res["clean_tensor"],
                res["adv_tensor"],
                clean_cam,
                adv_cam,
                clean_title,
                adv_title,
            )

            mean_shift = float(np.mean(np.abs(adv_cam - clean_cam)))
            max_shift = float(np.max(np.abs(adv_cam - clean_cam)))
            flipped_txt = (
                "The model's prediction **flipped**—notice how red/yellow Grad-CAM hotspots "
                "shifted to different image regions."
                if c_cls != a_cls
                else "The model kept the same prediction; compare how strongly attention shifted "
                "between the lung fields and background."
            )
            summary = (
                f"### Grad-CAM Attention Analysis ({model_label})\n"
                f"- **True Label:** {res['true_label']} | **Before:** {clean_title} | "
                f"**After:** {adv_title}\n"
                f"- **Spatial Attention Shift:** Mean |ΔCAM| = `{mean_shift:.3f}`, "
                f"Max |ΔCAM| = `{max_shift:.3f}` (on [0, 1] heatmap scale).\n"
                f"- {flipped_txt}"
            )
            return clean_overlay, adv_overlay, fig, summary
        except Exception as exc:
            return None, None, None, f"Grad-CAM error: {exc}"

    def _load_gallery_png(rel_path: str) -> np.ndarray | None:
        p = svc.gallery_dir / rel_path
        if not p.exists():
            return None
        pil = Image.open(p).convert("RGB")
        w, h = pil.size
        pil = pil.resize(
            (w * DISPLAY_SCALE, h * DISPLAY_SCALE), resample=Image.Resampling.NEAREST
        )
        return np.asarray(pil)

    def run_gallery_view(
        gallery_choice: str,
        model_label: str,
        attack_label: str,
    ) -> tuple[
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        np.ndarray | None,
        list[list[str]],
        str,
    ]:
        if not svc.gallery_meta or gallery_choice not in svc.gallery_samples_by_label:
            return (
                None,
                None,
                None,
                None,
                None,
                [],
                "Pre-computed gallery not found. Run `python scripts/make_gallery.py`.",
            )

        item = svc.gallery_samples_by_label[gallery_choice]
        model_key = MODEL_KEY_BY_LABEL[model_label]
        attack_key = ATTACK_KEY_BY_LABEL[attack_label]

        clean_img = _load_gallery_png(item["clean_image_path"])
        c_info = item["clean_predictions"][model_key]
        rows: list[list[str]] = [
            [
                "0 / 255 (Clean)",
                c_info["pred_label"],
                f"{c_info['confidence'] * 100:.1f}%",
                "✓ Correct" if c_info["correct"] else "✗ Wrong",
                "0.00",
                "0.00",
                "1.0000",
                "∞",
            ]
        ]

        eps_imgs: list[np.ndarray | None] = []
        variants = item["variants"][model_key][attack_key]
        for eps in ("1", "2", "4", "8"):
            v = variants[eps]
            eps_imgs.append(_load_gallery_png(v["image_path"]))
            status = (
                "✓ Still Correct"
                if v["correct"]
                else ("⚠ Fooled (Wrong)" if v["fooled"] else "✗ Wrong")
            )
            m = v["metrics"]
            rows.append(
                [
                    f"{eps} / 255",
                    v["pred_label"],
                    f"{v['confidence'] * 100:.1f}%",
                    status,
                    f"{m['linf_255']:.2f}",
                    f"{m['l2_255']:.2f}",
                    f"{m['ssim']:.4f}",
                    f"{m['psnr_db']:.2f}",
                ]
            )

        header = (
            f"**Gallery Sample:** `{item['sample_id']}` (True: **{item['true_label']}**) | "
            f"**Model:** {model_label} | **Attack:** {attack_label} (20-step PGD / 1-step FGSM, "
            "pre-computed in `assets/gallery/gallery_metadata.json`)"
        )
        return clean_img, eps_imgs[0], eps_imgs[1], eps_imgs[2], eps_imgs[3], rows, header

    def toggle_stress_epsilon(unlock_stress: bool, current_eps: int) -> Any:
        new_max = 64 if unlock_stress else 8
        new_val = min(int(current_eps), new_max)
        return gr.update(maximum=new_max, value=new_val)

    with gr.Blocks(
        analytics_enabled=False, title="AdvMed Lab — Medical AI Robustness Demo"
    ) as demo:
        gr.HTML(
            f"""
<div class="disclaimer-banner" role="region" aria-label="Medical and Privacy Disclaimer">
  <div style="font-size:1.05rem; font-weight:700;">
    ⚠️ {escape(DISCLAIMER_TEXT)}
  </div>
  <div style="font-size:0.88rem; margin-top:4px; opacity:0.92;">
    {escape(PRIVACY_TEXT)} &nbsp;|&nbsp; Dataset: PneumoniaMNIST (CC BY 4.0, 28×28 grayscale)
  </div>
</div>
"""
        )

        gr.Markdown(
            "# AdvMed Lab: Seeing Invisible Adversarial Changes in Medical AI\n"
            "Explore how tiny pixel changes (1–8 parts out of 255) flip a chest X-ray "
            "classifier, inspect exact changed pixels, and compare adversarial training."
        )

        with gr.Tabs():
            with gr.Tab("1. Attack Simulator"):
                with gr.Row():
                    with gr.Column(scale=1):
                        sample_dd = gr.Dropdown(
                            choices=svc.sample_choices,
                            value=svc.sample_choices[0],
                            label="1. Pick a PneumoniaMNIST Test Image (No Uploads Allowed)",
                        )
                        model_radio = gr.Radio(
                            choices=list(MODEL_LABELS.values()),
                            value=MODEL_LABELS["natural"],
                            label="2. Choose Classifier Model",
                        )
                        attack_radio = gr.Radio(
                            choices=list(ATTACK_LABELS.values()),
                            value=ATTACK_LABELS["pgd"],
                            label="3. Choose Attack Method",
                        )
                        eps_slider = gr.Slider(
                            minimum=0,
                            maximum=8,
                            step=1,
                            value=4,
                            label="4. Perturbation Budget Epsilon (in /255 pixel units)",
                        )
                        stress_checkbox = gr.Checkbox(
                            value=False,
                            label="Mentor visibility demo: unlock epsilon up to 64/255 "
                            "(visible noise above 8/255)",
                        )
                        with gr.Row():
                            run_btn = gr.Button("Run Attack", variant="primary")
                            compare_btn = gr.Button("Compare Both Models", variant="secondary")

                    with gr.Column(scale=2):
                        with gr.Row():
                            orig_out = gr.Image(
                                label="Original Test X-Ray (28×28 upscaled)",
                                format="png",
                                interactive=False,
                                sources=[],
                                buttons=["fullscreen"],
                            )
                            noise_out = gr.Image(
                                label="Noise (magnified for display)",
                                format="png",
                                interactive=False,
                                sources=[],
                                buttons=["fullscreen"],
                            )
                            adv_out = gr.Image(
                                label="Attacked X-Ray",
                                format="png",
                                interactive=False,
                                sources=[],
                                buttons=["fullscreen"],
                            )
                        noise_caption_md = gr.Markdown("")
                        pred_cards_html = gr.HTML("")
                        explain_md = gr.Markdown("")

                gr.Markdown("### Side-by-Side Model Comparison")
                compare_note_md = gr.Markdown(
                    "Click **Compare Both Models** to test Natural vs. Adversarially Trained "
                    "on the current image, attack, and epsilon."
                )
                compare_df = gr.Dataframe(
                    headers=[
                        "Model",
                        "Clean Prediction",
                        "After Attack",
                        "Outcome",
                        "Max Change (/255)",
                    ],
                    interactive=False,
                    wrap=True,
                    label="Natural vs. Adversarially Trained Comparison",
                )

            with gr.Tab("2. Change Inspector"):
                gr.Markdown(
                    "### Pixel-Level Proof: Where & How Much Did the Image Change?\n"
                    "Click any pixel on the difference map—or use the keyboard sliders below—to "
                    "inspect exact original vs. attacked pixel values in `1/255` units."
                )
                inspector_header_md = gr.Markdown("")
                with gr.Row():
                    amplified_toggle = gr.Checkbox(
                        value=True,
                        label="Amplified heatmap (uncheck for true 1× scale ±255/255)",
                    )
                    row_slider = gr.Slider(
                        minimum=0,
                        maximum=svc.image_height - 1,
                        step=1,
                        value=14,
                        label="Inspect Row (y: 0–27)",
                    )
                    col_slider = gr.Slider(
                        minimum=0,
                        maximum=svc.image_width - 1,
                        step=1,
                        value=14,
                        label="Inspect Column (x: 0–27)",
                    )
                    max_pixel_btn = gr.Button("Jump to Max-Changed Pixel", variant="secondary")

                pixel_readout_html = gr.HTML("")

                with gr.Row():
                    clickable_diff_img = gr.Image(
                        label="Click Any Pixel to Inspect (Yellow Box = Selected Pixel)",
                        format="png",
                        interactive=False,
                        sources=[],
                        buttons=["fullscreen"],
                    )
                    diff_legend_plot = gr.Plot(
                        format="png",
                        label="Difference Heatmap with Colorbar Legend (1/255 units)",
                    )

                with gr.Row():
                    pert_metrics_df = gr.Dataframe(
                        headers=["Metric", "Measured Value", "Reference / Detail"],
                        interactive=False,
                        wrap=True,
                        label="Exact Perturbation & Visual Similarity Metrics",
                    )
                    pert_hist_plot = gr.Plot(
                        format="png",
                        label="Histogram of Per-Pixel Changes (1/255 units)",
                    )

                top_pixels_df = gr.Dataframe(
                    headers=[
                        "Pixel (Row, Col)",
                        "Original (/255)",
                        "Attacked (/255)",
                        "Signed Change (/255)",
                        "8-bit PNG (Orig → Adv)",
                    ],
                    interactive=False,
                    wrap=True,
                    label="Top 10 Most-Changed Pixels",
                )

                gr.Markdown("### Export Lossless Pair + Exact Float Arrays")
                gr.Markdown(
                    "> **8-bit PNG Rounding Note:** Lossless PNG stores integers `0..255`. "
                    "Tiny floating-point perturbations smaller than `~0.5/255` can vanish after "
                    "8-bit rounding, so we export both lossless PNGs and exact `float32` `.npy` "
                    "arrays (`clean.npy`, `attacked.npy`, `delta_255.npy`)."
                )
                with gr.Row():
                    export_btn = gr.Button("Export Lossless PNG + .npy Bundle", variant="primary")
                export_note_md = gr.Markdown("")
                export_files_out = gr.File(
                    file_count="multiple",
                    interactive=False,
                    label="Downloadable Image Pair & Float Arrays",
                )

            with gr.Tab("3. Grad-CAM Attention"):
                gr.Markdown(
                    "### Where Is the AI Looking Before vs. After the Attack?\n"
                    "Uses **Grad-CAM** on ResNet-18's final convolutional block (`layer4`) "
                    "to highlight regions driving the current prediction (uses the sample, "
                    "model, attack, and epsilon selected in **Tab 1**)."
                )
                gradcam_summary_md = gr.Markdown("")
                with gr.Row():
                    gradcam_clean_img = gr.Image(
                        label="Original X-Ray + Grad-CAM",
                        format="png",
                        interactive=False,
                        sources=[],
                        buttons=["fullscreen"],
                    )
                    gradcam_adv_img = gr.Image(
                        label="Attacked X-Ray + Grad-CAM",
                        format="png",
                        interactive=False,
                        sources=[],
                        buttons=["fullscreen"],
                    )
                gradcam_fig_plot = gr.Plot(
                    format="png",
                    label="Grad-CAM Spatial Attention & Shift Map",
                )

            with gr.Tab("4. Paired Gallery"):
                gr.Markdown(
                    "### Pre-Computed Paired Gallery (`eps = 1, 2, 4, 8 / 255`)\n"
                    "Browse pre-computed lossless PNG pairs and exact metadata saved by "
                    "`scripts/make_gallery.py` (`PGD-20` & `FGSM` across both models)."
                )
                with gr.Row():
                    gal_sample_dd = gr.Dropdown(
                        choices=svc.gallery_choices,
                        value=svc.gallery_choices[0] if svc.gallery_choices else None,
                        label="Gallery Sample",
                    )
                    gal_model_radio = gr.Radio(
                        choices=list(MODEL_LABELS.values()),
                        value=MODEL_LABELS["natural"],
                        label="Model",
                    )
                    gal_attack_radio = gr.Radio(
                        choices=list(ATTACK_LABELS.values()),
                        value=ATTACK_LABELS["pgd"],
                        label="Attack",
                    )
                gal_header_md = gr.Markdown("")
                with gr.Row():
                    gal_clean_img = gr.Image(
                        label="Original (0/255)",
                        format="png",
                        interactive=False,
                        sources=[],
                    )
                    gal_eps1_img = gr.Image(
                        label="eps = 1/255",
                        format="png",
                        interactive=False,
                        sources=[],
                    )
                    gal_eps2_img = gr.Image(
                        label="eps = 2/255",
                        format="png",
                        interactive=False,
                        sources=[],
                    )
                    gal_eps4_img = gr.Image(
                        label="eps = 4/255",
                        format="png",
                        interactive=False,
                        sources=[],
                    )
                    gal_eps8_img = gr.Image(
                        label="eps = 8/255",
                        format="png",
                        interactive=False,
                        sources=[],
                    )
                gal_meta_df = gr.Dataframe(
                    headers=[
                        "Epsilon",
                        "Predicted",
                        "Confidence",
                        "Outcome",
                        "L-inf (/255)",
                        "L2 (/255)",
                        "SSIM",
                        "PSNR (dB)",
                    ],
                    interactive=False,
                    wrap=True,
                    label="Pre-Computed Gallery Predictions & Metrics",
                )

            with gr.Tab("5. Benchmarks & Results"):
                gr.Markdown(
                    "### Measured Robustness on Official PneumoniaMNIST Test Split (`n=624`)\n"
                    f"All numbers and curves are loaded from `{svc.loaded_results_label}` "
                    "— never hardcoded."
                )
                gr.Plot(
                    value=svc.precomputed_plot,
                    format="png",
                    label="Accuracy & Balanced Accuracy vs. Epsilon (Loaded from JSON)",
                )
                gr.Markdown(f"> **Why strong attacks matter:** {WEAK_ATTACK_NOTE}")
                gr.Dataframe(
                    value=svc.precomputed_rows,
                    headers=[
                        "Model",
                        "Attack",
                        "Epsilon",
                        "Accuracy",
                        "Balanced Acc",
                        "ROC-AUC",
                        "Majority Baseline",
                    ],
                    interactive=False,
                    wrap=True,
                    label="Full Evaluation Table (Loaded from JSON)",
                )
                gr.Markdown(
                    "### Paper Claims Tested in This Project "
                    "(Loaded from `results/claims_summary.json`)"
                )
                gr.Dataframe(
                    value=svc.claims_rows,
                    headers=["ID", "Paper Claim Tested", "Measured Result (Real Data)", "Verdict"],
                    interactive=False,
                    wrap=True,
                    label="Claim-by-Claim Empirical Findings",
                )
                gr.Plot(
                    value=svc.claims_plot,
                    format="png",
                    label="Training-Epsilon Sweep & Weak-Attack Overstatement (Loaded from JSON)",
                )
                gr.Dataframe(
                    value=svc.sweep_rows,
                    headers=[
                        "Training Mode",
                        "GPU Time",
                        "Clean Acc",
                        "Clean Bal Acc",
                        "Clean AUC",
                        "PGD-50 @4/255",
                        "PGD-50 @8/255",
                        "FGSM @8/255",
                    ],
                    interactive=False,
                    wrap=True,
                    label="Effect of Training Epsilon (Seed 42, Official Test Split n=624)",
                )

            with gr.Tab("6. About"):
                gr.Markdown(
                    """
### What is an adversarial example?
An **adversarial example** is a normal image (here, a chest X-ray) with tiny, carefully
calculated pixel tweaks added to it. The changes are bounded (for example, at most
`4/255`—less than 1.6% of full white), so the X-ray looks unchanged to a human doctor or
student, yet the neural network's prediction flips completely.

### White-box vs. Black-box attacks
In a **white-box attack** (used in this educational lab), the attacker has full access to
the model's architecture and weights, allowing them to compute exact gradients via
backpropagation (`FGSM` or `PGD`) to find the smallest change that fools the classifier.
In a **black-box attack**, the attacker only sees input-output predictions (or uses a
separate surrogate model) and must search or transfer perturbations without seeing
internal gradients; white-box testing serves as a stricter worst-case stress test.

### Why are medical images a special case?
- **High stakes:** A flipped decision between *Normal* and *Pneumonia* affects triage,
  follow-up imaging, or patient anxiety.
- **Subtle visual cues:** Unlike photos of cars or dogs, clinical findings depend on
  faint lung opacities and low-contrast grayscale textures—tiny perturbations can mimic
  or mask those textures.
- **Class imbalance:** Medical datasets often have unequal disease prevalence (in
  PneumoniaMNIST, ~74% of training images and 62.5% of test images are *Pneumonia*), so
  accuracy must always be judged alongside the majority baseline, balanced accuracy,
  and ROC-AUC.

### What is adversarial training? (The min-max idea in simple words)
Standard training only teaches the model to classify clean images. **Adversarial
training** turns training into a two-step game (**min-max optimization**):
1. **Inner max (Attack step):** For each training batch, run PGD to find the
   *worst-case* tiny change inside `±4/255` that tries to fool the current model.
2. **Outer min (Learn step):** Update the model weights so it still predicts the true
   diagnosis correctly *even on those worst-case perturbed images*.

Over epochs, this smooths the model's decision boundary so tiny invisible nudges can no
longer flip its predictions as easily—though at the cost of slower training (~5.7×
longer on GPU) and a small drop in clean accuracy.
"""
                )

            with gr.Tab("7. Disclaimer, Limitations & Ethics"):
                gr.Markdown(
                    f"""
### Medical & Research Disclaimer
**{DISCLAIMER_TEXT}**

### Privacy & Data Policy
- **{PRIVACY_TEXT}**
- Only curated test images from the public **PneumoniaMNIST** dataset (`CC BY 4.0`) can
  be selected.

### Known Limitations (Read Honestly)
1. **Low-resolution public dataset:** PneumoniaMNIST uses `28×28` grayscale thumbnails
   downsampled from pediatric chest X-rays. Real clinical radiology uses high-resolution
   DICOM scans with full clinical context.
2. **Small research model:** Both classifiers are 1-channel ResNet-18 models trained by a
   student/researcher on PneumoniaMNIST—not clinical-grade models.
3. **Not representative of real clinical systems:** Results show how small neural
   networks behave under white-box attacks and should not be extrapolated to
   FDA-cleared or hospital CAD tools.
4. **Attack coverage:** Only `L-inf` FGSM, 20-step PGD, and a 50-step multi-restart PGD
   sanity check are evaluated (note: Torchattacks `AutoAttack` fails with `IndexError`
   on 2-class logits). Real-world threats could include physical artifacts, scanner
   noise, or other perturbation norms (`L2`, patch attacks).
5. **Class imbalance:** PneumoniaMNIST test data is `62.5%` Pneumonia (`390/624`), so
   plain accuracy can look higher than true balanced performance. We always report
   majority baseline, balanced accuracy, and ROC-AUC.
6. **Detector limits (planned Stage 10):** Any single-image adversarial detector added
   later is probabilistic, can make mistakes, and works best only on attacks similar to
   those seen during training.

### Ethics Note
This project exists strictly for **studying AI robustness, safety, and failure modes** in
an academic setting. Using adversarial perturbations to deceive real diagnostic systems,
commit insurance fraud, or tamper with patient records is harmful and illegal.
"""
                )

        attack_inputs = [sample_dd, model_radio, attack_radio, eps_slider]
        attack_outputs = [
            orig_out,
            noise_out,
            adv_out,
            noise_caption_md,
            pred_cards_html,
            explain_md,
        ]
        compare_inputs = [sample_dd, attack_radio, eps_slider]
        compare_outputs = [compare_df, compare_note_md]

        inspector_inputs = [
            sample_dd,
            model_radio,
            attack_radio,
            eps_slider,
            amplified_toggle,
            row_slider,
            col_slider,
        ]
        inspector_outputs = [
            inspector_header_md,
            clickable_diff_img,
            diff_legend_plot,
            pixel_readout_html,
            pert_metrics_df,
            top_pixels_df,
            pert_hist_plot,
        ]

        stress_checkbox.change(
            fn=toggle_stress_epsilon,
            inputs=[stress_checkbox, eps_slider],
            outputs=[eps_slider],
        )

        run_btn.click(fn=run_single_attack, inputs=attack_inputs, outputs=attack_outputs)
        for ctrl in attack_inputs:
            ctrl.change(fn=run_single_attack, inputs=attack_inputs, outputs=attack_outputs)

        for ctrl in inspector_inputs:
            ctrl.change(
                fn=run_change_inspector, inputs=inspector_inputs, outputs=inspector_outputs
            )

        clickable_diff_img.select(fn=on_map_select, outputs=[row_slider, col_slider])
        max_pixel_btn.click(
            fn=jump_to_max_pixel, inputs=attack_inputs, outputs=[row_slider, col_slider]
        )
        export_btn.click(
            fn=export_pair_files,
            inputs=attack_inputs,
            outputs=[export_files_out, export_note_md],
        )

        compare_btn.click(fn=compare_both_models, inputs=compare_inputs, outputs=compare_outputs)

        gradcam_outputs = [gradcam_clean_img, gradcam_adv_img, gradcam_fig_plot, gradcam_summary_md]
        for ctrl in attack_inputs:
            ctrl.change(fn=run_gradcam_view, inputs=attack_inputs, outputs=gradcam_outputs)
        run_btn.click(fn=run_gradcam_view, inputs=attack_inputs, outputs=gradcam_outputs)

        gallery_inputs = [gal_sample_dd, gal_model_radio, gal_attack_radio]
        gallery_outputs = [
            gal_clean_img,
            gal_eps1_img,
            gal_eps2_img,
            gal_eps4_img,
            gal_eps8_img,
            gal_meta_df,
            gal_header_md,
        ]
        for ctrl in gallery_inputs:
            ctrl.change(fn=run_gallery_view, inputs=gallery_inputs, outputs=gallery_outputs)

        demo.load(fn=run_single_attack, inputs=attack_inputs, outputs=attack_outputs)
        demo.load(fn=compare_both_models, inputs=compare_inputs, outputs=compare_outputs)
        demo.load(fn=run_change_inspector, inputs=inspector_inputs, outputs=inspector_outputs)
        demo.load(fn=run_gradcam_view, inputs=attack_inputs, outputs=gradcam_outputs)
        demo.load(fn=run_gallery_view, inputs=gallery_inputs, outputs=gallery_outputs)

    return demo, svc


if __name__ == "__main__":
    app_demo, _ = build_demo()
    app_demo.launch(
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        show_error=True,
    )

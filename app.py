"""AdvMed Lab — Interactive Gradio Web App (MVP, Stage 4)."""

from __future__ import annotations

from collections import OrderedDict
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import torch

from src.attacks import DEMO_MAX_PGD_STEPS, WEAK_ATTACK_NOTE, generate_adversarial_examples
from src.data import CLASS_NAMES
from src.models import NormalizedResNet18, load_checkpoint
from src.results_viz import (
    build_accuracy_vs_epsilon_figure,
    build_benchmark_table_rows,
)
from src.utils import (
    get_device,
    load_curated_test_samples,
    make_magnified_noise_array,
    tensor_to_display_array,
)

DISCLAIMER_TEXT = (
    "Educational research demo. Not a medical device. Not for diagnosis or clinical use."
)
PRIVACY_TEXT = "No image uploads. No user data storage. No individual tracking."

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
        self.sample_choices = [
            f"Sample {idx + 1:02d} (Test #{int(test_idx):03d}) — True: {CLASS_NAMES[int(lbl)]}"
            for idx, (lbl, test_idx) in enumerate(zip(labels, test_indices, strict=True))
        ]
        self.choice_to_pos = {label: i for i, label in enumerate(self.sample_choices)}

        self.results_path = Path(results_path)
        self.multi_seed_path = Path(multi_seed_path)
        self.precomputed_plot = self._safe_build_plot()
        self.precomputed_rows = self._safe_build_rows()
        self.loaded_results_label = self._detect_results_source()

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
        """Run or retrieve a cached single-image attack and return display outputs."""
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

        orig_img = tensor_to_display_array(clean_tensor[0], scale=8)
        adv_img = tensor_to_display_array(adv_tensor[0], scale=8)
        noise_img, max_abs_255, magnification = make_magnified_noise_array(
            clean_tensor[0], adv_tensor[0], scale=8
        )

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
            "orig_img": orig_img,
            "noise_img": noise_img,
            "adv_img": adv_img,
            "max_abs_255": max_abs_255,
            "magnification": magnification,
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
            f"- **Epsilon is 0/255 (no noise added):** The attacked image is identical to the "
            f"original X-ray (`max pixel change = 0.00 / 255`).\n"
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

    if clean_ok and not adv_ok:
        outcome_line = (
            f"**Result — Model was fooled:** On the untouched X-ray, the AI got it right "
            f"(**{clean_lbl}**, {res['clean_conf'] * 100:.1f}%). After changing pixels by at most "
            f"**{res['max_abs_255']:.2f} / 255** (~{pct_scale:.2f}% of full brightness), "
            f"the scan still looks unchanged to human eyes, yet the AI flipped to **{adv_lbl}** "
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
    )


def _outcome_label(true_idx: int, clean_pred: int, adv_pred: int) -> str:
    """Accessible non-color-only outcome string for comparison table."""
    if adv_pred == true_idx:
        return "✓ Still Correct"
    if clean_pred == true_idx:
        return "⚠ Fooled (Wrong)"
    return "✗ Wrong (Clean & Adv)"


def build_demo(service: AdvMedService | None = None) -> tuple[gr.Blocks, AdvMedService]:
    """Construct the Stage 4 MVP Gradio interface."""
    svc = service or AdvMedService()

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
            "Explore how tiny pixel changes (as small as 1–8 parts out of 255) can flip a "
            "chest X-ray classifier's prediction—and how adversarial training helps defend."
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

            with gr.Tab("2. Benchmarks & Results"):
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

            with gr.Tab("3. About"):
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

            with gr.Tab("4. Disclaimer, Limitations & Ethics"):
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

        run_btn.click(fn=run_single_attack, inputs=attack_inputs, outputs=attack_outputs)
        for ctrl in attack_inputs:
            ctrl.change(fn=run_single_attack, inputs=attack_inputs, outputs=attack_outputs)

        compare_btn.click(fn=compare_both_models, inputs=compare_inputs, outputs=compare_outputs)

        demo.load(
            fn=run_single_attack,
            inputs=attack_inputs,
            outputs=attack_outputs,
        )
        demo.load(
            fn=compare_both_models,
            inputs=compare_inputs,
            outputs=compare_outputs,
        )

    return demo, svc


if __name__ == "__main__":
    app_demo, _ = build_demo()
    app_demo.launch(
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        show_error=True,
    )

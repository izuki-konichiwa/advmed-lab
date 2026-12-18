# AdvMed Lab — Progress Log

## Stage 1: Project Structure, Data Loading & Quick-Mode Natural Training
### Done
- Created folder structure (`src/`, `scripts/`, `models/`, `results/`, `assets/`, `tests/`, `docs/`).
- Added `LICENSE` (MIT), `.gitignore`, `requirements.txt`, `Makefile`.
- Implemented `src/utils.py` (seed fixing, device auto-detection, JSON helpers).
- Implemented `src/data.py` (official PneumoniaMNIST train/val/test splits, parameterized `image_size`, majority-class baseline, official license lookup).
- Implemented `src/models.py` (1-channel ResNet-18 with `[0, 1]` input expectation and built-in normalization).
- Implemented `src/metrics.py` (accuracy, balanced accuracy, ROC-AUC, majority baseline, confusion matrix).
- Implemented `scripts/train.py` (natural training + `--quick` mode, checkpoint & metrics JSON export).
- Added Stage 1 unit tests in `tests/test_stage1.py`.

### Verified
- `pytest -v`: **3 passed in 5.19s** (`test_majority_baseline_manual`, `test_classification_metrics_manual`, `test_resnet18_1ch_shapes_and_eval_probabilities`).
- Verified `PneumoniaMNIST` official license from `medmnist`: **CC BY 4.0**.
- Verified `scripts/train.py --mode natural --quick --seed 42` on CPU (`15.32s`, 2 epochs, subset):
  - `Test Clean Acc = 0.6328` (equals `Majority Baseline = 0.6328`)
  - `Balanced Accuracy = 0.5000`, `ROC-AUC = 0.8501`, `Confusion Matrix = {tn: 0, fp: 94, fn: 0, tp: 162}`
  - *Honest finding:* In 2 quick epochs on imbalanced data (~74% Pneumonia), the model already ranks classes well (`AUC = 0.8501`) but still predicts the majority class at the `0.5` threshold—demonstrating why majority baseline and balanced accuracy must always be reported.

### Open Issues / Notes
- Quick mode (`2 epochs`, `512` train images) is intentionally under-trained (pipeline smoke test only); full epochs + optional class weighting/threshold calibration will be evaluated in Stage 3.

## Stage 2: FGSM/PGD Attacks, Unit Tests & Evaluation Script
### Done
- Implemented `src/attacks.py`: Torchattacks `FGSM` and `PGD` wrappers operating on `[0, 1]` images, forcing `model.eval()`, projecting onto the L-inf box and `[0, 1]`, and capping live demo PGD steps at `10`.
- Implemented `scripts/evaluate.py`: evaluates clean, FGSM, and 20-step PGD across `eps = 1, 2, 4, 8 / 255` and writes `results/results.json` with accuracy, balanced accuracy, ROC-AUC, majority baseline, confusion matrix, and `max_linf`.
- Added `pyproject.toml` (Ruff & Pytest configuration) and `tests/test_stage2.py` (perturbation bounds, `[0, 1]` bounds, probability validity, `eval()` enforcement during attacks, zero-eps identity, demo PGD step cap).

### Verified
- `ruff check .`: **All checks passed!**
- `pytest -v`: **15 passed in 14.74s** (Stage 1 + Stage 2 tests).
- Ran `scripts/evaluate.py --quick` (256 test images, CPU) on the Stage 1 quick natural model:
  - `CLEAN`: `acc=0.6328`, `bal_acc=0.5000`, `auc=0.8501` (`majority_baseline=0.6328`)
  - `FGSM` (`eps = 1, 2, 4, 8 / 255`): `auc = 0.7749 -> 0.6804 -> 0.4893 -> 0.1675`; `max_linf` matched exact `eps` (`0.003922`, `0.007843`, `0.015686`, `0.031373`).
  - `PGD-20` (`eps = 1, 2, 4, 8 / 255`): `auc = 0.7709 -> 0.6590 -> 0.4046 -> 0.0353` (stronger collapse than FGSM).
  - Generated `results/results.json`.

### Open Issues / Notes
- Because the Stage 1 quick model only trained 2 epochs on 512 samples, its `0.5` threshold still predicted all Pneumonia (`acc=0.6328 = majority_baseline`), so adversarial collapse is visible in `ROC-AUC` (`0.8501 -> 0.0353`); full 15-epoch models in Stage 3 (via Colab GPU) will measure full accuracy, balanced accuracy, and AUC drops on the complete 624-image test split.
- Full 624-image PGD-20 CPU evaluation takes ~10+ minutes; Stage 3 adds `colab_train.ipynb` for fast GPU runs.

## Stage 3: PGD Adversarial Training, Strong-Attack Sanity Check & Multi-Seed Pipeline
### Done
- Updated `src/attacks.py`: added `pgd_strong` (50-step PGD with multiple random restarts keeping highest-loss sample per input) and `WEAK_ATTACK_NOTE` documenting why `torchattacks.AutoAttack` fails on 2-class PneumoniaMNIST (`IndexError` in targeted DLR loss requiring >=4 classes) and why multi-restart 50-step PGD prevents false robustness claims.
- Updated `scripts/train.py`: implemented `--mode adv` (PGD adversarial training, default `eps=4/255`, `pgd_steps=7`, random start, crafting attacks in `eval()` before `.train()` updates) and best-checkpoint selection combining clean & adversarial validation balanced accuracy.
- Updated `scripts/evaluate.py`: added `pgd_strong` evaluation (`--strong-steps`, `--strong-restarts`, `--skip-strong`, `--max-samples`) alongside clean, FGSM, and PGD-20.
- Created `scripts/aggregate_seeds.py`: combines per-seed evaluation JSON reports into `results/multi_seed_summary.json` (mean ± std across seeds).
- Created `colab_train.ipynb`: one-click GPU notebook to train 3 seeds (`42, 123, 456`) for 15 epochs (natural & PGD-7 adv), run optional `2/255 vs 4/255 vs 8/255` epsilon sweep, evaluate all models, and download weights/results.
- Added `tests/test_stage3.py`: unit tests for strong multi-restart PGD bounds/`eval()` mode, adversarial training weight updates, and manual mean/std seed aggregation.

### Verified
- `ruff check .`: **All checks passed!**
- `pytest -v`: **18 passed in 21.62s** (Stages 1–3).
- Ran `scripts/train.py --mode adv --eps 4 --pgd-steps 7 --quick --seed 42` on CPU: `147.04s` (~9.6x slower than natural quick mode `15.32s`), clean test `ROC-AUC = 0.8489`.
- Ran `scripts/evaluate.py --quick --max-samples 64 --epsilons 4 --strong-steps 50 --strong-restarts 2`:
  - `natural` (`n=64`, `majority_baseline=0.6250`): clean AUC `0.9016` -> FGSM `0.5687` -> PGD-20 `0.4885` -> PGD-Strong `0.4833`.
  - `adv_trained` (`n=64`, 2-epoch quick): clean AUC `0.9021` -> FGSM `0.5417` -> PGD-20 `0.4094` -> PGD-Strong `0.3969`.
  - *Honest finding:* 2 epochs on 512 samples is too short for PGD adversarial training to converge, while `PGD_STRONG` consistently lowers AUC further than FGSM/PGD-20.

### Verified (Colab T4 GPU — Full 15-Epoch, 3-Seed Run)
- **3-seed Natural (`42, 123, 456`, ~65–66s/seed on T4 GPU):**
  - Mean Clean Accuracy = `0.8745 ± 0.0145` (vs `0.6250` majority baseline), Mean Balanced Accuracy = `0.8386 ± 0.0184`.
  - Under attack (seed 42): `eps=4/255` drops accuracy from `0.8894` -> FGSM `0.2660` -> PGD-20 `0.0817` -> PGD-50 w/ 3 restarts `0.0753`; at `eps=8/255`, accuracy hits `0.0000`.
- **3-seed PGD-7 Adversarial Training (`eps=4/255`, `42, 123, 456`, ~371s/seed on T4 GPU):**
  - Mean Clean Accuracy = `0.8520 ± 0.0231`, Mean Balanced Accuracy = `0.8075 ± 0.0336` (~5.7x training time cost, ~2.25% clean accuracy drop).
  - Under `PGD_STRONG` (50 steps, 3 restarts): at `eps=4/255`, holds `0.7516` (seed 42), `0.7724` (seed 123), `0.7660` (seed 456); at `eps=8/255`, holds `0.6490`, `0.6346`, `0.6474`.
- **Optional Training-Epsilon Sweep (seed 42):**
  - `eps=2/255`: Clean Acc `0.8574`, PGD-Strong (`4/255`) `0.6699`, PGD-Strong (`8/255`) `0.2885` (FGSM at `8/255` overstated robustness at `0.5240` vs `0.2885` under PGD-Strong).
  - `eps=8/255`: Clean Acc `0.8349`, PGD-Strong (`4/255`) `0.7901`, PGD-Strong (`8/255`) `0.7035`.

### Open Issues / Next Manual Step
- Colab 15-epoch, 3-seed checkpoints and JSON results are extracted locally in `models/` and `results/`.

## Stage 4: MVP Gradio Web Application
### Done
- Updated `src/utils.py`: added crisp nearest-neighbor `tensor_to_display_array`, diverging `make_magnified_noise_array` (with exact `max_abs_255` and magnification factor), and curated test-sample export/load helpers.
- Exported 20 balanced official PneumoniaMNIST test images (10 Normal, 10 Pneumonia) into `assets/samples/pneumonia_test_samples_28.npz`.
- Created `src/results_viz.py`: loads `results/multi_seed_summary.json` and `results/results.json` dynamically (never hardcoded) to plot Accuracy & Balanced Accuracy vs. Epsilon (with `± 1 std` bands, distinct markers/line styles, and majority baseline) plus a full benchmark table.
- Built `app.py` (Gradio 6.8.0):
  - Startup model loading (`resnet18_natural_img28_seed42.pt` and `resnet18_adv_eps4_img28_seed42.pt`), bounded LRU result caching, `for_demo=True` 10-step PGD cap, `analytics_enabled=False`, no image uploads.
  - Persistent top Disclaimer & Privacy banner visible on every tab.
  - Tab 1 (`Attack Simulator`): test image picker, model/attack/epsilon (`0–8/255`) controls, side-by-side Original / Noise (magnified for display) / Attacked images, accessible Before/After prediction cards (icons + text + borders, never color-only), dynamic plain-English "What is happening?" panel, and "Compare Both Models" table.
  - Tab 2 (`Benchmarks & Results`): dynamic plots & table from JSON + weak-attack callout.
  - Tab 3 (`About`) & Tab 4 (`Disclaimer, Limitations & Ethics`): plain-English concepts, all limitations, `CC BY 4.0` license note, and ethics policy.
- Added `tests/test_stage4.py`: tests dynamic JSON chart/table loading, service startup/caching/zero-eps identity, and `build_demo()`.

### Verified
- `ruff check .`: **All checks passed!**
- `pytest -v`: **21 passed in 28.31s** (Stages 1–4).
- Live Gradio server smoke test (`127.0.0.1:7865`): returned **HTTP 200** (`has_title: True`, 374,122 bytes).

### Open Issues / Notes
- Grad-CAM heatmaps and paired gallery are scheduled for Stage 6.

## Stage 5: Change Inspector & Perturbation Metrics
### Done
- Updated `src/metrics.py`: implemented `compute_perturbation_metrics` (`L-inf`, `L2`, `MAE`, `% pixels changed`, `SSIM`, `PSNR`, and `8-bit PNG survival rate`).
- Updated `src/utils.py`: implemented `make_difference_heatmap_array` (amplified vs. true `1×` scale + selected pixel crosshair), `build_difference_heatmap_figure` (with `1/255` colorbar legend), `build_perturbation_histogram_figure`, `inspect_pixel`, `get_top_changed_pixels`, and `export_image_pair_bundle` (lossless PNGs + `float32` `.npy` arrays).
- Updated `app.py`: added **Tab 2: Change Inspector** (clickable difference map + keyboard `(row, col)` sliders + "Jump to Max-Changed Pixel" button, amplified toggle, pixel readout card, perturbation metrics table, top-10 changed pixels table, per-pixel change histogram, lossless PNG + `.npy` export with explicit 8-bit rounding note) plus an optional mentor-demo toggle unlocking `eps` up to `64/255` for visible-noise intuition.
- Added `tests/test_stage5.py`: manual `4×4` calculation tests for all perturbation metrics, pixel inspector checks, heatmap/histogram generation, PNG vs. `.npy` 8-bit rounding test (`0.2/255` vanishes in PNG, preserved in `.npy`), and UI build verification.

### Verified
- `ruff check .`: **All checks passed!**
- `pytest -v`: **26 passed** (Stages 1–5).
- Live Gradio server probe (`127.0.0.1:7866`): returned **HTTP 200** (`has_inspector: True`).

### Open Issues / Notes
- Grad-CAM heatmaps and paired gallery added in Stage 6.

## Stage 6: Paired Gallery & Grad-CAM Attention Heatmaps
### Done
- Implemented `src/gradcam.py`: PyTorch-native Grad-CAM on `model.backbone.layer4[-1]` (`eval()` enforced, hooks cleaned up in `try/finally`), `render_gradcam_overlay`, and `build_gradcam_comparison_figure` (Original vs. Attacked Grad-CAM + Attention Shift).
- Implemented `scripts/make_gallery.py`: pre-computes balanced test samples across `FGSM` & `PGD-20` (`eps = 1, 2, 4, 8 / 255`) against both `Natural` and `Adv-Trained` models, saving lossless PNGs and `assets/gallery/gallery_metadata.json` (true labels, predictions, confidences, fooled flags, `L-inf`, `L2`, `MAE`, `SSIM`, `PSNR`, 8-bit survival).
- Generated the gallery: `6` samples (`3` Normal, `3` Pneumonia) and `96` attacked variants (`assets/gallery/`).
- Updated `app.py`: added **Tab 3: Grad-CAM Attention** (live Original vs. Attacked overlays + attention shift figure) and **Tab 4: Paired Gallery** (instant browsing of pre-computed pairs + metadata table).
- Added `tests/test_stage6.py`: tests Grad-CAM shape/`[0, 1]`/`eval()`/no hook leaks, gallery generator, and Stage 6 UI loading.

### Verified
- `scripts/make_gallery.py --per-class 3`: built `6` samples, `96` attacked variants -> `assets/gallery/gallery_metadata.json`.
- `ruff check .`: **All checks passed!**
- `pytest -v`: **29 passed** (Stages 1–6).
- Live Gradio server probe (`127.0.0.1:7867`): returned **HTTP 200** (`has_gradcam: True`, `has_gallery: True`).

### Open Issues / Notes
- Paper-claim analysis and technical report added in Stage 7.

## Stage 7: Paper-Claim Experiments, Technical Report & Website Integration
### Done
- Implemented `scripts/analyze_claims.py`: computes verified claim verdicts (`C1`–`C4`) and seed-42 training-epsilon ablation (`0` vs `2/255` vs `4/255` vs `8/255`) directly from `results/*.json`, saving `results/claims_summary.json` and `assets/figures/claims_summary.png`.
- Updated `src/results_viz.py` and `app.py` (**Tab 5: Benchmarks & Results**): added live JSON-loaded **Paper Claims Tested** table, **Training-Epsilon Sweep & Weak-Attack Overstatement** plot, and **Training-Epsilon Ablation** table directly on the website.
- Wrote `docs/paper_claims.md`: structured mapping of Claims `C1`–`C4` to literature placeholders, experimental setup, real `mean ± std` measurements (`n=624`), and honest `Matched` / `Partially Matched` verdicts.
- Wrote `docs/technical_report.md`: rigorous technical report covering methodology, class-imbalance protocol, 3-seed results, training-epsilon ablation, real failure cases from `assets/gallery/gallery_metadata.json`, 8-bit PNG quantization loss, and honest limitations.
- Added `tests/test_stage7.py`: tests real-JSON claim computation, figure creation, docs existence, and Stage 7 UI integration.

### Verified
- `scripts/analyze_claims.py`: generated `results/claims_summary.json` and `assets/figures/claims_summary.png` (`C1–C3 MATCHED`, `C4 PARTIALLY MATCHED`).
- `ruff check .`: **All checks passed!**
- `pytest -v`: **32 passed** (Stages 1–7).

### Open Issues / Notes
- `docs/paper_claims.md` contains `[Fill in paper name]` placeholders in the "Paper Source (Lit Review)" column so you can insert the exact authors/titles from Part 1 of your literature review.
- Next: Stage 8 (polish, `README.md`, `CITATIONS.md`, model/dataset cards, `Dockerfile`, GitHub Actions CI).

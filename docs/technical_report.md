# AdvMed Lab — Technical Report

**Project:** Adversarial Vulnerability & Defense in Medical Image Classification  
**Dataset:** PneumoniaMNIST (`CC BY 4.0`, `28×28` grayscale, official train/val/test splits)  
**Disclaimer:** *Educational research demo. Not a medical device. Not for diagnosis or clinical use.*

---

## 1. Problem Statement & Motivation
Deep learning models achieve strong accuracy on medical screening benchmarks, yet small, human-imperceptible input perturbations (`L-inf` changes of `1–8 / 255` pixel levels) can flip predictions with high confidence. In healthcare, silent misclassifications—especially false negatives on pneumonia scans—pose safety risks and undermine clinical trust.

**AdvMed Lab** pairs an empirical evaluation (testing 3 core literature claims plus an optional training-epsilon ablation across multiple random seeds) with an interactive, transparent web application where students and clinicians can inspect exact pixel changes (`1/255` units), SSIM/PSNR metrics, Grad-CAM spatial attention shifts, and adversarial training trade-offs.

---

## 2. Method & Experimental Setup

### 2.1 Dataset & Class Imbalance Handling
We use the official splits of **PneumoniaMNIST** (`medmnist`, `CC BY 4.0`), binary-labeled `Normal (0)` vs. `Pneumonia (1)`:
- **Train (`n=4,708`):** `1,214` Normal (`25.8%`), `3,494` Pneumonia (`74.2%` majority baseline).
- **Validation (`n=524`):** `135` Normal (`25.8%`), `389` Pneumonia (`74.2%` majority baseline).
- **Test (`n=624`):** `234` Normal (`37.5%`), `390` Pneumonia (**`62.5%` majority baseline**).

Because `62.5%` of test images are `Pneumonia`, plain accuracy alone can mask poor minority-class recall. Every experiment therefore reports **Majority-Class Baseline (`62.5%`)**, **Balanced Accuracy**, and **ROC-AUC** alongside raw Accuracy.

### 2.2 Model Architecture & Input Normalization
We adapt `torchvision.models.resnet18(weights=None, num_classes=2)` (`NormalizedResNet18`) for 1-channel small medical images:
- Replace the `7×7` stride-2 stem with a `3×3` stride-1 convolution (`padding=1`) and `nn.Identity()` in place of initial max-pooling so `28×28` spatial resolution is preserved.
- Images remain in `[0, 1]` pixel space; channel normalization (`mean=0.5, std=0.5`) happens **inside `forward()`** so Torchattacks perturbations and classifier inputs share identical scaling.

### 2.3 Training & Evaluation Protocol
All main experiments are run on a Google Colab T4 GPU across **3 fixed seeds (`42, 123, 456`)** for `15` epochs (`Adam`, `lr=1e-3`, `CosineAnnealingLR`, batch size `128`):
- **Natural (`natural`):** Standard cross-entropy on clean images; checkpoint selected by highest validation balanced accuracy.
- **Adversarially Trained (`adv_trained`):** PGD-7 adversarial training (`eps=4/255`, `alpha=1/255`, random start); inner PGD examples crafted in `model.eval()` before `.train()` updates; checkpoint selected by `0.5 * val_clean_bal_acc + 0.5 * val_adv_bal_acc`.
- **Attacks (`eps = 1, 2, 4, 8 / 255`):**
  1. **FGSM** (1-step fast gradient sign)
  2. **PGD-20** (20 steps, `alpha = eps/4`, random start)
  3. **PGD-50 with 3 random restarts (`pgd_strong`):** Selects the highest-loss perturbation per sample across 3 independent 50-step runs (`alpha = eps/10`) to detect gradient masking.  
     *(Implementation note: Torchattacks `AutoAttack` raises `IndexError: index -3 is out of bounds` on 2-class PneumoniaMNIST because `APGDT.dlr_loss_targeted` indexes `>= 4` logits; multi-restart 50-step PGD avoids this binary-logit crash while providing a strict sanity check.)*

---

## 3. Quantitative Results (3 Seeds, Official Test Split `n=624`)

Majority-class test baseline = **`62.5%`**. Values below report `mean ± std` across seeds `42, 123, 456` (from `results/multi_seed_summary.json`).

| Model | Condition / Attack | `eps` (`/255`) | Accuracy | Balanced Acc | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Natural ResNet-18** | Clean | `0` | **`87.4% ± 1.4%`** | **`83.9% ± 1.8%`** | **`0.952 ± 0.006`** |
| **(`65.5s ± 0.4s` / seed)** | FGSM | `1` | `76.6% ± 1.1%` | `71.1% ± 1.4%` | `0.789 ± 0.006` |
| | FGSM | `2` | `61.2% ± 3.1%` | `55.3% ± 3.6%` | `0.505 ± 0.034` |
| | FGSM | `4` | `22.3% ± 3.9%` | `19.5% ± 3.0%` | `0.073 ± 0.013` |
| | FGSM | `8` | `0.3% ± 0.3%` | `0.3% ± 0.3%` | `0.000 ± 0.000` |
| | PGD-20 | `2` | `57.3% ± 3.1%` | `51.6% ± 3.7%` | `0.430 ± 0.036` |
| | PGD-20 | `4` | `6.8% ± 1.4%` | `6.4% ± 1.4%` | `0.012 ± 0.003` |
| | PGD-50 (3 restarts) | `4` | **`6.2% ± 1.5%`** | **`5.9% ± 1.5%`** | **`0.011 ± 0.003`** |
| | PGD-50 (3 restarts) | `8` | **`0.0% ± 0.0%`** | **`0.0% ± 0.0%`** | **`0.000 ± 0.000`** |
| **PGD-7 Adv-Trained** | Clean | `0` | **`85.2% ± 2.3%`** | **`80.8% ± 3.4%`** | **`0.947 ± 0.010`** |
| **(`eps=4/255`, `371.3s ± 0.7s`)** | FGSM | `4` | `77.1% ± 0.9%` | `71.1% ± 1.4%` | `0.841 ± 0.022` |
| | FGSM | `8` | `67.8% ± 0.3%` | `61.2% ± 0.3%` | `0.669 ± 0.034` |
| | PGD-20 | `4` | `76.3% ± 1.1%` | `70.4% ± 1.6%` | `0.829 ± 0.024` |
| | PGD-20 | `8` | `64.5% ± 0.9%` | `57.6% ± 0.5%` | `0.572 ± 0.041` |
| | PGD-50 (3 restarts) | `1` | `83.1% ± 2.1%` | `78.3% ± 3.0%` | `0.926 ± 0.012` |
| | PGD-50 (3 restarts) | `2` | `81.0% ± 1.9%` | `75.8% ± 2.7%` | `0.900 ± 0.016` |
| | PGD-50 (3 restarts) | `4` | **`76.3% ± 1.1%`** | **`70.4% ± 1.6%`** | **`0.828 ± 0.024`** |
| | PGD-50 (3 restarts) | `8` | **`64.4% ± 0.8%`** | **`57.5% ± 0.4%`** | **`0.568 ± 0.041`** |

### 3.1 Training-Epsilon Ablation (`2/255` vs. `4/255` vs. `8/255`, Seed 42)
From `results/claims_summary.json` (all trained 15 epochs with PGD-7 on T4 GPU):

| Model (`seed=42`) | GPU Time | Clean Acc | Clean Bal Acc | PGD-50 `@2/255` | PGD-50 `@4/255` | PGD-50 `@8/255` | FGSM `@8/255` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Natural (`0/255`) | `65.0s` | `88.9%` | `85.7%` | `60.4%` | `7.5%` | `0.0%` | `0.0%` |
| Adv (`2/255`) | `370.5s` | `85.7%` | `81.3%` | `77.4%` | `67.0%` | `28.8%` | `52.4%` |
| Adv (`4/255`) | `370.5s` | `82.5%` | `76.9%` | `78.8%` | `75.2%` | `64.9%` | `68.1%` |
| Adv (`8/255`) | `371.3s` | `83.5%` | `78.8%` | `81.4%` | `79.0%` | `70.4%` | `72.3%` |

---

## 4. Claim-by-Claim Findings
1. **Claim 1 (Natural collapse — MATCHED):** At `eps=2/255`, the natural model already drops below the `62.5%` majority baseline (`57.3% ± 3.1%`); at `4/255` it drops to `6.2% ± 1.5%`, and at `8/255` it reaches `0.0%` on every seed.
2. **Claim 2 (AT robustness vs. time & clean accuracy — MATCHED):** PGD-7 adversarial training raises `4/255` PGD-50 accuracy by **`+70.1 pp`** (`6.2% -> 76.3%`) and `8/255` accuracy by **`+64.4 pp`** (`0.0% -> 64.4%`), while increasing GPU training time **`5.67×`** (`65.5s -> 371.3s`) and reducing mean clean accuracy by **`2.24 pp`** (`87.4% -> 85.2%`, with `±2.3%` vs `±1.4%` seed variance).
3. **Claim 3 (Weak attacks overstate robustness — MATCHED):** FGSM overestimated accuracy by **`+16.0 pp`** on Natural (`4/255`) and **`+23.6 pp`** on `train_eps=2/255` (`8/255`), and hid a `0.101` ROC-AUC drop on `train_eps=4/255` (`8/255`: FGSM `0.669` vs. PGD-50 `0.568`). Crucially, `PGD-50 (3 restarts)` matched `PGD-20` within `~0.1 pp` on the `4/255` and `8/255` adversarially trained models, confirming genuine robustness rather than gradient masking.
4. **Claim 4 (Small-epsilon training — PARTIALLY MATCHED):** Training at `2/255` preserved more clean accuracy (`85.7%` vs `82.5%`/`83.5%` on seed 42, still below Natural `88.9%`), but left the model brittle against `8/255` attacks (`28.8%` vs `70.4%`).

---

## 5. Failure Cases & Practical Nuances
From the pre-computed paired gallery (`assets/gallery/gallery_metadata.json`, `PGD-20` at `eps=4/255`, seed 42):
- **Silent False Positive (`sample_01_test054`, True: `Normal`):** Natural model predicts `Normal (100.0%)` cleanly, then flips to **`Pneumonia (99.9%)`** at `SSIM = 0.9911` (visually indistinguishable); Adv-Trained stays `Normal (97.0%)`.
- **Silent False Negative (`sample_12_test241` & `sample_13_test260`, True: `Pneumonia`):** Natural model predicts `Pneumonia (99.9%–100.0%)` cleanly, then flips to **`Normal (100.0%)`** at `SSIM = 0.969–0.973` (dangerous missed pneumonia); Adv-Trained stays `Pneumonia (98.4%–100.0%)`.
- **Failure of Defense (`sample_03_test058`, True: `Normal`):** Even the `eps=4/255` adversarially trained model is fooled on this scan (`Pneumonia 99.0%` after `4/255` PGD-20), reflecting the honest ~24–25% remaining error rate under `4/255` attacks (`75.2%` accuracy on seed 42).
- **8-bit PNG Quantization Loss:** Saving adversarial images as standard 8-bit PNGs rounds float pixel values to integers `0..255`, erasing perturbations smaller than `~0.5/255`. Our Change Inspector preserves exact `float32` `.npy` arrays alongside lossless PNGs and explicitly reports the 8-bit survival rate.

---

## 6. Limitations & Honest Conclusions
1. **Low-resolution public dataset:** `28×28` grayscale thumbnails lack fine radiographic markers present in clinical DICOM X-rays (`image_size` is parameterized in `src/data.py` for future `64×64`/`128×128` studies).
2. **White-box `L-inf` focus:** Only `L-inf` FGSM/PGD attacks were evaluated; `L2`, sparse/patch attacks, and physical acquisition noise remain untested.
3. **Clean vs. robust trade-off & class imbalance:** Even after adversarial training, `eps=8/255` balanced accuracy drops to `57.5% ± 0.4%`, barely above random balanced chance (`50%`), showing that single-epsilon PGD training does not make small medical classifiers universally safe.
4. **Conclusion:** White-box adversarial attacks readily break standard medical image classifiers with visually imperceptible perturbations (`SSIM > 0.97`). PGD adversarial training provides substantial, non-masked robustness within its trained threat radius (`~76%` vs. `6%` at `4/255`), but demands ~`5.7×` training compute, introduces a modest clean accuracy drop, and still leaves ~24% of cases vulnerable—underscoring that adversarial training is only one layer of medical AI safety, never a standalone clinical guarantee.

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
- Quick mode (`2 epochs`, `512` train images) is intentionally under-trained (pipeline smoke test only); full epochs + optional class weighting/threshold calibration will be evaluated in Stage 2–3.

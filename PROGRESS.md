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
- Syntax compilation (`py_compile`) checked across all `src/`, `scripts/`, and `tests/` files.

### Open Issues / Pending User Run
- Dependency installation (`pip install -r requirements.txt`), pytest execution, and PneumoniaMNIST download require internet access / local package installation and are left for the user to run locally (or in Colab) and verify real training output.

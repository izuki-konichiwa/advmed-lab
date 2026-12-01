PYTHON ?= .venv/Scripts/python.exe
PIP ?= .venv/Scripts/pip.exe

.PHONY: setup train-quick evaluate demo test lint reproduce

setup:
	python -m venv --system-site-packages .venv
	$(PIP) install -r requirements.txt

train-quick:
	$(PYTHON) scripts/train.py --mode natural --quick --seed 42

evaluate:
	$(PYTHON) scripts/evaluate.py

demo:
	$(PYTHON) app.py

test:
	$(PYTHON) -m pytest -v

lint:
	$(PYTHON) -m ruff check .

reproduce:
	$(PYTHON) scripts/train.py --mode natural --epochs 15 --seed 42
	$(PYTHON) scripts/train.py --mode adv --epochs 15 --eps 4 --pgd-steps 7 --seed 42
	$(PYTHON) scripts/evaluate.py
	$(PYTHON) scripts/make_gallery.py

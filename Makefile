PY=python

setup:
	$(PY) -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt

test:
	PYTHONPATH=src $(PY) -m pytest -q

demo:            # offline, synthetic data, no internet needed
	PYTHONPATH=src $(PY) scripts/run_pipeline.py --offline

run:             # real Yahoo Finance data
	PYTHONPATH=src $(PY) scripts/run_pipeline.py

phase-%:
	PYTHONPATH=src $(PY) scripts/run_pipeline.py --until $*

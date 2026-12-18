PY ?= python
export PYTHONPATH := src:.

.PHONY: install data train evaluate monitor ledger results serve mlflow test docker clean

install:        ## install dependencies
	$(PY) -m pip install -r requirements-dev.txt

data:           ## download the latest F1DB release
	$(PY) -c "from f1predict import data; print(data.download(force=True))"

train:          ## train, evaluate, promote if the evaluation gate passes
	$(PY) -m f1predict.train

evaluate:       ## train + evaluate only (no promotion); exits 1 if the gate fails
	$(PY) -m f1predict.train --dry-run --fail-on-gate

monitor:        ## drift + live-accuracy report -> reports/monitoring.json
	$(PY) -m f1predict.monitor

ledger:         ## score saved forecasts on new results, save forecasts for the next races
	$(PY) -m f1predict.ledger

results:        ## held-out results + charts -> reports/results.json, docs/results-*.png
	$(PY) -m f1predict.results

serve:          ## API + frontend on http://localhost:8000
	$(PY) -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

mlflow:         ## MLflow UI on http://localhost:5000
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

test:
	$(PY) -m pytest -q

docker:
	docker compose up --build

clean:
	rm -rf data models mlflow.db mlruns
	find reports -mindepth 1 -maxdepth 1 ! -name forecasts -exec rm -rf {} +   # keep the forecast ledger

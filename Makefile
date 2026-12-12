# Linux / macOS / Git Bash shortcuts. On Windows PowerShell, run the python commands directly (see README).
PY ?= python

.PHONY: install test lint all figures notebook demo docker clean synergy logprob logprob-prod self-scoring

install:
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .

test:
	$(PY) -m pytest -q

lint:
	ruff check src tests app

all:            ## every experiment + figures + MLflow runs
	$(PY) -m ragattr.run_all

figures:
	$(PY) -m ragattr.figures

notebook:       ## execute the commented notebook top to bottom
	jupyter nbconvert --to notebook --execute --inplace notebooks/rapport_attribution.ipynb

demo:
	$(PY) -m uvicorn app.server:app --port 8000

docker:
	docker build -t smartara-attribution . && docker run --rm -p 8000:8000 smartara-attribution

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

synergy:        ## synergy case on the Groq LLM (needs GROQ_API_KEY in .env, cached after the first run)
	$(PY) -m ragattr.experiments.synergy

logprob:        ## paper's utility: log-likelihood of the reference with Qwen2.5-0.5B on CPU
	$(PY) -m ragattr.experiments.logprob

logprob-prod:   ## probability of the system's own answer (no reference), Qwen2.5-0.5B on CPU
	$(PY) -m ragattr.experiments.logprob_production

self-scoring:   ## Qwen2.5-0.5B writes the reply and scores it itself (no reference), CPU
	$(PY) -m ragattr.experiments.self_scoring

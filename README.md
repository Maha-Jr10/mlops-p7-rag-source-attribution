# Source attribution in a support RAG, with Shapley values

MLOps final project, subject 7 (ENSA Fès, ISDIA3, 2026/2027). Muhammed John, Allah N'duigum Japhet.

A RAG assistant shows sources under its answers, but citing a passage does not prove the answer depends on it.
This repo builds a small customer support RAG for **Smartara** (smartara.co), measures how much each retrieved
passage really contributes to each answer (exact Shapley, Leave One Out, Monte Carlo, KernelSHAP), raises an
alert when no passage carries the answer, and checks whether the displayed citations can be trusted.

| Result (test split) | |
|---|---|
| Monte Carlo, 8 permutations vs exact (k = 8) | ~49 generator calls instead of 256, Spearman 0.85, top passage agrees 95% |
| Hallucination alert, `v(N) - v(empty) < 0.58` | 8% false positives, 9% false negatives |
| Citations by rank (top 3) vs real sources | precision 0.37 |
| Sources with at least 20% of the Shapley contribution | precision 0.95, recall 0.95 |
| TMC-Shapley, 8 permutations (paper's method) | Spearman 0.85 like Monte Carlo, in 32 calls instead of 49 |
| Paper's utility (log-likelihood, Qwen2.5-0.5B, k = 4) | top passage is the gold one for 49/49 questions (cosine: 47/49) |

The work follows the five points of the subject: (1) 50 questions with k = 8 passages, (2) an answer measure with
Leave One Out, Monte Carlo and KernelSHAP, (3) exact Shapley as the reference (rank correlation and generator calls),
(4) hallucination cases with an alert threshold and its false positives and negatives, (5) cited sources against the
sources that really contributed. The full write-up is in `reports/Rapport_Projet7_Attribution_Sources_RAG.pdf` (French) and the commented notebook
`notebooks/rapport_attribution.ipynb`.

## Install

Python 3.10 to 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

The embedding model (`sentence-transformers/all-MiniLM-L6-v2`, 90 MB) downloads on first use. To run offline,
copy it to `models/all-MiniLM-L6-v2/` (it is used first when present).

## Rerun everything

```bash
python -m ragattr.run_all        # 3 experiments + the paper's extra methods, results in reports/results, figures in reports/figures (about 1 min on CPU)
dvc repro                        # same, but only when data, code or params.yaml changed
pytest -q                        # 23 tests: Shapley axioms, determinism, cache, scenarios, new methods
jupyter nbconvert --to notebook --execute --inplace notebooks/rapport_attribution.ipynb
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse the runs
```

`make all`, `make test`, `make demo` do the same on Linux, macOS or Git Bash.

## Demo

```bash
uvicorn app.server:app
# open http://localhost:8000
```

On Windows, double-click `start_demo.bat`: it starts the server from `.venv` and opens the browser.

**Source check** (`/`): ask any question or pick one of the six demo cases. The page shows the verdict
(supported, outdated source, not supported), the answer with the number of the page each sentence comes from, the
source support score `v(N) - v(empty)` against the alert line, and a bar chart of each page's Shapley share. Method
(exact, LOO, Monte Carlo, KernelSHAP, TMC-Shapley, ContextCite) and k can be switched live. `#healthy`, `#stale`, `#oos` and the other case
ids in the URL open a case directly.

**Support chat** (`/chat`, needs a Groq key, see below): a support conversation where every reply is checked the
same way. Past conversations stay in the sidebar (saved in the browser) and can be reopened with their checks;
"New chat" starts a new one without losing the others.

Docker: `docker build -t smartara-attribution . && docker run --rm -p 8000:8000 smartara-attribution`

## How it works

* **Corpus** (`data/corpus/faq.jsonl`): 74 passages from smartara.co (FAQ, terms, refund and privacy pages, services,
  products) and the knowledge base of Smartara's current chatbot. 16 passages are not on the site and are marked
  `illustrative`. 9 are `outdated` versions of a current page, used only to build the misleading cases.
* **Questions** (`data/questions/`): 50 questions with a reference answer and gold passages (30 tune, 20 test), plus
  12 out of scope questions.
* **Retriever**: all-MiniLM-L6-v2, cosine over "title. text", top k (gold passage in the top 8 for 100% of questions).
* **Generator**: extractive and deterministic. It copies the sentences closest to the question. When the context
  does not hold the answer it invents, like an LLM that will not say "I don't know": a loose sentence stretched
  with a made up claim (`blend`) or a fully made up answer (`fallback`). It cites the top 3 retrieved passages.
* **Game**: players are the k passages, `v(S)` is the quality of the answer generated from S only.
  `sim_ref` compares it to the reference answer (evaluation); `sim_full` compares it to the final answer
  (reference free, used for the alert, the citations and the demo). Every coalition is generated once (cache).
* **Alert**: `v(N) - v(empty)` below a threshold picked on the tune split, plus a "stale source" rule when the top
  contributing passage is marked outdated.

## Layout

```
params.yaml                 every setting (k, generator thresholds, budgets, seeds)
dvc.yaml                    pipeline: data + code + params -> results, metrics, figures
src/ragattr/
  corpus.py retriever.py generator.py embed.py game.py utility.py
  attribution/              exact.py loo.py monte_carlo.py kernel_shap.py tmc.py beta_shapley.py context_cite.py
  scenarios.py detector.py metrics.py
  experiments/              fidelity.py detection.py (alert + citations) llm_calibration.py synergy.py logprob.py logprob_production.py self_scoring.py
                            llm_bonus.py (Ollama, optional)
  run_all.py figures.py
app/                        FastAPI server + static UI (no framework)
notebooks/                  commented notebook (French)
reports/                    report (docx, pdf), results, figures
tests/                      pytest
.github/workflows/ci.yml    ruff + pytest on every push
```

## Support chatbot on a real LLM (Groq)

```bash
cp .env.example .env              # then put your GROQ_API_KEY in it (optional: GROQ_MODEL)
uvicorn app.server:app
# open http://localhost:8000/chat
```

A multi turn support chatbot (default `openai/gpt-oss-20b`, any Groq chat model works). Each reply arrives after
one LLM call; then the reply is traced: it is rewritten from every subset of the k retrieved documents (2^k calls,
16 at k = 4) and each document gets its Shapley share. The conversation so far stays fixed in the prompt, only the
documents change. Every LLM reply is cached on disk (`data/cache/llm/`), so a coalition is paid for once.
The Source check page also has a "Groq LLM" option (k capped at 5).

Two changes against the extractive lab, both measured:

* **Utility `f1_full`** (token F1 to the final reply) instead of `sim_full`. The embedding rates "I have no
  information on Blueprint" close to a real answer about Blueprint (same topic); shared content words do not.
* **A "not covered" verdict**: the model often says the documents do not cover the question. That honest answer is
  detected by its phrasing and shown as such, not as a hallucination.

Calibration (`python -m ragattr.experiments.llm_calibration`, 2 calls per instance, k = 4, gpt-oss-120b): normal,
no-document and out of scope instances, threshold picked on tune. On test, 85% of the replies with no backing
document are flagged (not covered or alert) for 15% false alarms on backed replies. Results in
`reports/results/llm_calibration.json`; the server uses that threshold when it was computed for the current model.

## Extensions from Nematov et al. (2025)

The reference paper compares more methods and one more case than the subject asks for. All of them are
in the repo, with results in `reports/results/` and runs in MLflow.

**Three more attribution methods** (`src/ragattr/attribution/`, run by `run_all` in experiments 1 to 3):

* `tmc.py`, **TMC-Shapley** (Ghorbani and Zou 2019): Monte Carlo that stops a permutation as soon as
  v(S) is within 5% of v(N). At k = 8, 8 permutations reach Spearman 0.85 in 32 calls instead of 49.
* `beta_shapley.py`, **Beta Shapley** (Kwon and Zou 2022): weights small coalitions more, Beta(16, 1).
  It is a different value (exact Beta vs exact Shapley: Spearman 0.93) and it gives up efficiency, so
  its citations are worse (precision 0.73) and it cannot carry the total contribution alert.
* `context_cite.py`, **ContextCite** (Cohen-Wang et al. 2024): random ablations plus a Lasso
  surrogate. Close to KernelSHAP: 0.77 at 32 ablations (KernelSHAP 0.76), citations precision 0.92.

**Synergy case on the real LLM** (`python -m ragattr.experiments.synergy`, needs `GROQ_API_KEY`):
20 fictional two-hop questions (`data/synergy/synergy.jsonl`) where passage A links the question to
passage B, which holds the value. k = 4, both orders (A first, B first), exact Shapley = 640 cached
Groq calls. Exact Shapley ranks A and B as the top two in 78% of instances, but B gets 0.30 against
0.17 for A (balance 0.50, 1 would be an equal split): like the paper, the passage holding the final
value takes most of the credit. Cheap methods drift further (balance 0.29 to 0.39). Small position
effect: the passage in first place wins 60% of the time.

Word overlap gives B partial credit even when the value is wrong, so the experiment also scores
**correctness** (`key_match` utility: 1 if the answer contains the expected value, a regex per item).
In 22/40 instances the LLM finds the value from B alone (it guesses the link), so B does deserve more
there. On the 14 true synergies (neither page alone, both together), exact Shapley's balance goes from
0.70 (F1) to 0.89 (correctness); Monte Carlo 0.93, TMC 0.90. The pairwise **Shapley interaction
index** (`attribution/interaction.py`) names A and B as the strongest pair in 100% of those cases
(mean 0.93, other pairs 0.00), so an interface can cite the two pages together.

**The paper's utility** (`python -m ragattr.experiments.logprob`, downloads Qwen2.5-0.5B-Instruct,
about 1 GB, CPU, about 15 minutes the first time): v(S) = log-likelihood of the reference answer
with teacher forcing. At k = 4 on the 50 questions, the top passage is the gold passage for 49/49
questions where it was retrieved (sim_ref: 0.96, sim_full: 0.86). Cheap methods stay close to exact
(ContextCite 12 ablations 0.94, KernelSHAP 12 coalitions 0.91, Monte Carlo 4 permutations 0.88).

**The probability score in production** (`python -m ragattr.experiments.logprob_production`): no
reference answer, v(S) = mean token log-probability of the system's own final answer given S, as
ContextCite does. k = 4 on the 177 instances, threshold on tune, rates on test (72):

| v(S), k = 4 | alert F1 | false positives | false negatives | citations P / R |
|---|---|---|---|---|
| log-probability of the final answer | 0.92 | 14% | 3% | 0.98 / 0.95 |
| cosine with the final answer | 0.92 | 8% | 8% | 0.98 / 0.92 |

Same F1 with no reference at all, fewer missed hallucinations, more false alarms. Limit: the scorer
(Qwen) is not the generator; with a hosted LLM the same model would write and score.

**The same model writes and scores** (`python -m ragattr.experiments.self_scoring`): Qwen2.5-0.5B, run
locally, is the chatbot (same prompt as the Groq chatbot), then scores its own reply. Same instances and
labels as the Groq calibration (normal, no_doc, out_of_scope, k = 4, 112 cases, 46 on test):

| signal | caught | false alarms | AUC |
|---|---|---|---|
| log-probability of its own reply | 88% | 40% | 0.79 |
| word overlap (the Groq chatbot's signal) | 100% | 100% | 0.55 |

Probability still separates invented replies (example: "Yes, Smartara has an office in Paris", total 0.26
against 1.75 on average for backed replies) and the top passage is the gold one in 90% of backed replies,
but a 0.5B model never says "I don't know" and gives 40% false alarms: a larger hosted model is needed.

`make synergy`, `make logprob`, `make logprob-prod`, `make self-scoring` and `dvc repro` (stages `synergy`,
`logprob`, `logprob_production` and `self_scoring`) do the same.

## Optional: a real LLM (Ollama, offline script)

```bash
ollama pull llama3.2
python -m ragattr.experiments.llm_bonus     # 10 questions, k = 4, exact vs LOO / MC / KernelSHAP
```

## Limits

The extractive generator is a controlled lab where provenance is known; with an LLM every coalition is a model call.
Embedding similarity is a coarse utility. Shapley says where an answer came from, not whether that source is right:
an outdated or off topic passage that was used is "well attributed".

References: Nematov et al., *Source Attribution in Retrieval-Augmented Generation*, arXiv:2507.04480, 2025.
Ghorbani and Zou, *Data Shapley*, ICML 2019. Kwon and Zou, *Beta Shapley*, AISTATS 2022.
Cohen-Wang et al., *ContextCite: Attributing Model Generation to Context*, NeurIPS 2024.

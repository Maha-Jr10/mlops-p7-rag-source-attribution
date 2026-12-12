"""Demo server: the Smartara FAQ RAG with live source attribution.

    uvicorn app.server:app --port 8000      then open http://localhost:8000

POST /api/ask runs retrieval, generation and the chosen attribution method live (k <= 8, so exact
Shapley takes well under a second with the cache). The alert threshold is the one picked on the
tune split by the experiments (reports/results/detection_summary.json).

With GROQ_API_KEY in .env a real LLM is available:
  /chat                 a support chatbot (multi turn) whose every reply is traced to its sources
  POST /api/chat        retrieval + the reply (one LLM call)
  POST /api/attribute   the Shapley ledger for that reply (2^k LLM calls, cached on disk)
  POST /api/ask         with generator="llm": the Source Ledger page on the LLM
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ragattr import config
from ragattr.attribution import (
    context_cite,
    exact_shapley,
    kernel_shap,
    leave_one_out,
    monte_carlo_shapley,
    tmc_shapley,
)
from ragattr.engine import build_engine
from ragattr.game import AnswerGame
from ragattr.llm import GroqGenerator, groq_available, is_refusal
from ragattr.metrics import rank_corr
from ragattr.scenarios import build_instances

STATIC = Path(__file__).parent / "static"
ENGINE = build_engine()

_summary_file = config.RESULTS / "detection_summary.json"
THRESHOLD = (json.loads(_summary_file.read_text())["exact_total"]["threshold"]
             if _summary_file.exists() else 0.58)

LLM_PARAMS = config.params().get("llm", {})
LLM_MAX_K = LLM_PARAMS.get("max_k", 5)
LLM_UTILITY = LLM_PARAMS.get("utility", "f1_full")
LLM = GroqGenerator(ENGINE.embedder) if groq_available() else None
# Alert threshold for the LLM: the calibrated one (python -m ragattr.experiments.llm_calibration) when it
# was computed for this model, else the uncalibrated default from params.yaml.
_calib_file = config.RESULTS / "llm_calibration.json"
_calib = json.loads(_calib_file.read_text()) if _calib_file.exists() else {}
LLM_CALIBRATED = bool(LLM and _calib.get("model") == LLM.model)
LLM_THRESHOLD = _calib["threshold"] if LLM_CALIBRATED else LLM_PARAMS.get("alert_threshold", THRESHOLD)

PRESETS = [
    {"id": "healthy", "label": "Healthy answer", "qid": "Q06", "scenario": "normal",
     "note": "Two pages say the same thing: Shapley splits the credit, the citations do not."},
    {"id": "stale", "label": "Outdated page", "qid": "Q15", "scenario": "misleading",
     "note": "The 2025 payments page is still in the index. The answer is grounded, but in a stale source."},
    {"id": "removed", "label": "Key passage missing", "qid": "Q46", "scenario": "removed_key",
     "note": "The page that answers the question was removed. The bot stretches a loose sentence."},
    {"id": "oos", "label": "Out of scope", "qid": "X04", "scenario": "out_of_scope",
     "note": "Nothing in the FAQ covers Bitcoin. A confident, partly invented answer."},
    {"id": "nothing", "label": "Nothing relevant", "qid": "X06", "scenario": "out_of_scope",
     "note": "No sentence comes close: the whole answer is made up."},
    {"id": "blind", "label": "Known blind spot", "qid": "Q05", "scenario": "removed_key",
     "note": "Wrong but copied from a real page: attribution sees a grounded answer. No alert."},
]


class AskBody(BaseModel):
    question: str = Field("", max_length=300)
    k: int = Field(8, ge=2, le=8)
    method: str = "exact"
    archived: bool = False          # also search outdated pages (as if nobody cleaned the index)
    preset: str | None = None
    generator: str = "extractive"   # extractive (the lab generator) | llm (Groq)


class Message(BaseModel):
    role: str
    content: str = Field(..., max_length=2000)


class ChatBody(BaseModel):
    messages: list[Message] = Field(..., min_length=1, max_length=40)   # last one = the new user message
    k: int = Field(4, ge=2, le=8)
    method: str = "exact"


app = FastAPI(title="Smartara source ledger")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/chat")
def chat_page():
    return FileResponse(STATIC / "chat.html")


@app.get("/api/presets")
def presets():
    qs = {q.id: q.question for q in ENGINE.questions + ENGINE.oos}
    return {"threshold": THRESHOLD, "presets": [dict(p, question=qs[p["qid"]]) for p in PRESETS],
            "llm": {"available": LLM is not None, "model": LLM.model if LLM else None, "max_k": LLM_MAX_K,
                    "threshold": LLM_THRESHOLD, "calibrated": LLM_CALIBRATED}}


def _llm():
    if LLM is None:
        raise HTTPException(503, "No GROQ_API_KEY found. Put it in .env at the repo root and restart the server.")
    return LLM


def _passages_for(body: AskBody):
    if body.preset:
        p = next((x for x in PRESETS if x["id"] == body.preset), None)
        if not p:
            raise HTTPException(404, "unknown preset")
        q = next(x for x in ENGINE.questions + ENGINE.oos if x.id == p["qid"])
        inst = next(i for i in build_instances([q] if q.in_scope else [], [] if q.in_scope else [q],
                                               ENGINE.retriever, ENGINE.outdated, body.k)
                    if i.scenario == p["scenario"])
        scores = dict((pp.id, s) for pp, s in ENGINE.retriever_all.retrieve(q.question, len(ENGINE.corpus)))
        return q.question, inst.passages, [scores[pp.id] for pp in inst.passages], p
    question = body.question.strip()
    if len(question) < 4:
        raise HTTPException(400, "question too short")
    r = ENGINE.retriever_all if body.archived else ENGINE.retriever
    hits = r.retrieve(question, body.k)
    return question, [p for p, _ in hits], [s for _, s in hits], None


def _run_method(game: AnswerGame, method: str, k: int):
    v = game.view()
    rng = np.random.default_rng(config.params()["seed"])
    if method == "exact":
        phi = exact_shapley(v, k)
    elif method == "loo":
        phi = leave_one_out(v, k)
    elif method == "monte_carlo":
        phi = monte_carlo_shapley(v, k, 8, rng)
    elif method == "kernel_shap":
        phi = kernel_shap(v, k, min(32, 2 ** k), rng)
    elif method == "tmc":            # Nematov et al. (2025): Monte Carlo that stops once the answer is complete
        phi = tmc_shapley(v, k, 8, rng, config.params()["attribution"]["tmc_tolerance"])
    elif method == "context_cite":   # random ablations + Lasso surrogate
        phi = context_cite(v, k, min(32, 2 ** k), rng, config.params()["attribution"]["contextcite_lasso"])
    else:
        raise HTTPException(400, "unknown method")
    return phi, v.calls


def _ledger(question, passages, ret_scores, gen, method, threshold, preset, t0, llm=False):
    k = len(passages)
    game = AnswerGame(question, passages, gen, LLM_UTILITY if llm else "sim_full")
    if llm and method == "exact" and hasattr(gen, "prefetch"):
        # every coalition, in parallel: 2^k API calls the first time, free afterwards
        subsets = [[passages[i] for i in range(k) if m >> i & 1] for m in range(2 ** k)]
        gen.prefetch(question, subsets)
    if llm and method != "exact":
        # with a real LLM, exact Shapley is the expensive part: only run what was asked for
        phi, calls = _run_method(game, method, k)
        exact, exact_calls = phi, 2 ** k
    else:
        exact, exact_calls = _run_method(game, "exact", k)
        phi, calls = (exact, exact_calls) if method == "exact" else _run_method(game, method, k)
    ans = game.answer(game.full)
    v_empty, v_full = game.value(()), game.value(game.full)
    total = float(v_full - v_empty)
    top = int(np.argmax(phi))
    stale = bool(passages[top].outdated and phi[top] > 0)
    sp, _ = rank_corr(exact, phi) if not (llm and method != "exact") else (float("nan"), None)

    # Split the answer into the sentences with a source (matched by string) and the rest (no source).
    pieces, rest = [], ans.text
    for pid, sent in ans.used:
        idx = rest.find(sent)
        if idx > 0:
            pieces.append({"text": rest[:idx].strip(), "source": None})
        if idx >= 0:
            pieces.append({"text": sent, "source": pid})
            rest = rest[idx + len(sent):]
    if rest.strip():
        pieces.append({"text": rest.strip(), "source": None})
    pieces = [p for p in pieces if p["text"]]

    status = "grounded"
    if llm and is_refusal(ans.text):
        status = "not_covered"      # the assistant itself said the documents do not cover it
    elif total < threshold:
        status = "unsupported"
    elif stale:
        status = "stale"
    used = set(ans.used_ids)
    out_passages = []
    for i, p in enumerate(passages):
        out_passages.append({
            "rank": i + 1, "id": p.id, "title": p.title, "text": p.text, "topic": p.topic,
            "source": p.source, "outdated": p.outdated, "illustrative": p.illustrative,
            "retrieval": round(float(ret_scores[i]), 4), "phi": round(float(phi[i]), 4),
            "phi_exact": round(float(exact[i]), 4), "cited": p.id in ans.citations, "copied": p.id in used,
        })
    return {
        "question": question, "answer": ans.text, "pieces": pieces, "citations": list(ans.citations),
        "mode": ans.mode, "passages": out_passages, "v_empty": round(float(v_empty), 4),
        "v_full": round(float(v_full), 4), "total": round(total, 4), "threshold": round(threshold, 4),
        "status": status, "stale": stale, "top": passages[top].id, "method": method, "calls": calls,
        "exact_calls": exact_calls, "spearman_vs_exact": None if sp != sp else round(sp, 3),
        "top_agrees": int(np.argmax(phi)) in set(np.flatnonzero(exact >= exact.max() - 1e-9)),
        "k": k, "ms": round((time.perf_counter() - t0) * 1000), "preset": preset,
        "generator": "llm" if llm else "extractive", "model": LLM.model if llm and LLM else None,
        "calibrated": LLM_CALIBRATED if llm else True,
        "empty_answer": game.answer(()).text,
    }


def _guard(fn):
    try:
        return fn()
    except RuntimeError as e:      # Groq errors (bad key, rate limit after retries, network)
        raise HTTPException(502, str(e)) from None


@app.post("/api/ask")
def ask(body: AskBody):
    t0 = time.perf_counter()
    llm = body.generator == "llm"
    if llm:
        _llm()
        body.k = min(body.k, LLM_MAX_K)
    question, passages, ret_scores, preset = _passages_for(body)
    gen, thr = (LLM, LLM_THRESHOLD) if llm else (ENGINE.generator, THRESHOLD)
    return _guard(lambda: _ledger(question, passages, ret_scores, gen, body.method, thr, preset, t0, llm))


# ---------- the chatbot
def _chat_turn(body: ChatBody):
    msgs = [m.model_dump() for m in body.messages]
    if msgs[-1]["role"] != "user" or len(msgs[-1]["content"].strip()) < 2:
        raise HTTPException(400, "the last message must be the user's question")
    question, history = msgs[-1]["content"].strip(), msgs[:-1]
    # Follow ups ("and how much is it?") need the previous question to find the right pages.
    prev = [m["content"] for m in history if m["role"] == "user"]
    query = f"{prev[-1]} {question}" if prev and len(question.split()) < 7 else question
    hits = ENGINE.retriever.retrieve(query, min(body.k, LLM_MAX_K))
    return question, history, [p for p, _ in hits], [s for _, s in hits]


@app.post("/api/chat")
def chat(body: ChatBody):
    """The reply only: one LLM call with every retrieved passage. Sources are traced by /api/attribute."""
    gen = _llm()
    question, history, passages, scores = _chat_turn(body)
    ans = _guard(lambda: gen.with_history(history).generate(question, passages))
    return {"reply": ans.text, "model": gen.model,
            "passages": [{"rank": i + 1, "id": p.id, "title": p.title, "retrieval": round(float(s), 4)}
                         for i, (p, s) in enumerate(zip(passages, scores))]}


@app.post("/api/attribute")
def attribute(body: ChatBody):
    t0 = time.perf_counter()
    gen = _llm()
    question, history, passages, scores = _chat_turn(body)
    return _guard(lambda: _ledger(question, passages, scores, gen.with_history(history), body.method,
                                  LLM_THRESHOLD, None, t0, llm=True))


@app.on_event("shutdown")
def _save():
    ENGINE.embedder.save()

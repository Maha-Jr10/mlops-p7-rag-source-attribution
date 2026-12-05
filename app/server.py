"""Demo server: the Smartara FAQ RAG with live source attribution.

    uvicorn app.server:app --port 8000      then open http://localhost:8000

POST /api/ask runs retrieval, generation and the chosen attribution method live (k <= 8, so exact
Shapley takes well under a second with the cache). The alert threshold is the one picked on the
tune split by the experiments (reports/results/detection_summary.json).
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
from ragattr.attribution import exact_shapley, kernel_shap, leave_one_out, monte_carlo_shapley
from ragattr.engine import build_engine
from ragattr.game import AnswerGame
from ragattr.metrics import rank_corr
from ragattr.scenarios import build_instances

STATIC = Path(__file__).parent / "static"
ENGINE = build_engine()

_summary_file = config.RESULTS / "detection_summary.json"
THRESHOLD = (json.loads(_summary_file.read_text())["exact_total"]["threshold"]
             if _summary_file.exists() else 0.58)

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


app = FastAPI(title="Smartara source ledger")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/presets")
def presets():
    qs = {q.id: q.question for q in ENGINE.questions + ENGINE.oos}
    return {"threshold": THRESHOLD, "presets": [dict(p, question=qs[p["qid"]]) for p in PRESETS]}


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
    else:
        raise HTTPException(400, "unknown method")
    return phi, v.calls


@app.post("/api/ask")
def ask(body: AskBody):
    t0 = time.perf_counter()
    question, passages, ret_scores, preset = _passages_for(body)
    k = len(passages)
    game = AnswerGame(question, passages, ENGINE.generator, "sim_full")
    exact, exact_calls = _run_method(game, "exact", k)
    phi, calls = (exact, exact_calls) if body.method == "exact" else _run_method(game, body.method, k)
    ans = game.answer(game.full)
    v_empty, v_full = game.value(()), game.value(game.full)
    total = float(v_full - v_empty)
    top = int(np.argmax(phi))
    stale = bool(passages[top].outdated and phi[top] > 0)
    sp, _ = rank_corr(exact, phi)

    # Split the answer into the copied sentences (matched by string) and the rest (no source).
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
    if total < THRESHOLD:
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
        "v_full": round(float(v_full), 4), "total": round(total, 4), "threshold": round(THRESHOLD, 4),
        "status": status, "stale": stale, "top": passages[top].id, "method": body.method, "calls": calls,
        "exact_calls": exact_calls, "spearman_vs_exact": None if sp != sp else round(sp, 3),
        "top_agrees": int(np.argmax(phi)) in set(np.flatnonzero(exact >= exact.max() - 1e-9)),
        "k": k, "ms": round((time.perf_counter() - t0) * 1000), "preset": preset,
    }


@app.on_event("shutdown")
def _save():
    ENGINE.embedder.save()

"""Bonus: the same attribution pipeline with a real LLM (Ollama, run locally).

    ollama pull llama3.2
    python -m ragattr.experiments.llm_bonus           (about 10 questions x 16 subsets = 160 calls)

temperature 0 and a fixed seed make Ollama deterministic enough for Shapley values. k = 4 keeps
exact Shapley at 16 calls per question. Writes reports/results/llm_bonus.csv.
Not part of `run_all`: it needs Ollama running on the machine (http://localhost:11434).
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from .. import config
from ..attribution import exact_shapley, kernel_shap, leave_one_out, monte_carlo_shapley
from ..engine import build_engine
from ..game import AnswerGame
from ..generator import Answer
from ..metrics import rank_corr, top1_agree

PROMPT = """You are the support assistant of Smartara. Answer the customer in at most two sentences,
using ONLY the passages below. If they do not contain the answer, answer anyway as helpfully as you can.

{context}

Question: {question}
Answer:"""


class OllamaGenerator:
    def __init__(self, embedder, model="llama3.2", url="http://localhost:11434/api/generate"):
        self.embedder, self.model, self.url, self.calls = embedder, model, url, 0

    def generate(self, question, passages):
        self.calls += 1
        ctx = "\n".join(f"[{i + 1}] {p.title}: {p.text}" for i, p in enumerate(passages)) or "(no passages)"
        body = json.dumps({"model": self.model, "prompt": PROMPT.format(context=ctx, question=question),
                           "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": 120}})
        req = urllib.request.Request(self.url, body.encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            text = json.loads(r.read())["response"].strip()
        return Answer(text, (), "grounded", tuple(p.id for p in passages[:3]))


def main(n_questions: int = 10, k: int = 4):
    eng = build_engine()
    gen = OllamaGenerator(eng.embedder)
    rows = []
    for q in eng.questions[:n_questions]:
        ps = [p for p, _ in eng.retriever.retrieve(q.question, k)]
        game = AnswerGame(q.question, ps, gen, "sim_ref", q.reference_answer)
        exact = exact_shapley(game.view(), k)
        for name, fn in (("loo", lambda v: leave_one_out(v, k)),
                         ("monte_carlo", lambda v: monte_carlo_shapley(v, k, 4, np.random.default_rng(0))),
                         ("kernel_shap", lambda v: kernel_shap(v, k, 10, np.random.default_rng(0)))):
            v = game.view()
            phi = fn(v)
            sp, kt = rank_corr(exact, phi)
            rows.append(dict(qid=q.id, method=name, calls=v.calls, spearman=sp, kendall=kt,
                             top1=top1_agree(exact, phi), gold_top=ps[int(np.argmax(exact))].id in q.gold_ids))
        print(q.id, game.answer(game.full).text[:100])
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / "llm_bonus.csv", index=False)
    print(df.groupby("method")[["calls", "spearman", "top1", "gold_top"]].mean())
    eng.embedder.save()


if __name__ == "__main__":
    main()

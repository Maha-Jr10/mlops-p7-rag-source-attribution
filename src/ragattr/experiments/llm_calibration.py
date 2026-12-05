"""Calibrate the hallucination alert for the real LLM (Groq) used by the chatbot.

    python -m ragattr.experiments.llm_calibration

Two checks, in this order:
  1. not covered   the reply itself says the knowledge base does not cover the question
                   (an honest "I don't know", detected by phrasing: llm.is_refusal)
  2. alert         otherwise, the documents changed the reply too little: total = v(N) - v(empty)
                   with v(S) = token F1(reply from S, reply from all N documents), below a threshold.
Only two LLM calls per instance are needed (all documents, no documents), not the 2^k of Shapley.

Instances (k = llm.calib_k, default 4, the chatbot's default):
  normal        in scope question, normal retrieval
  no_doc        in scope question, every passage of its topic removed
  out_of_scope  a question the FAQ cannot answer
Label "backed": a normal instance whose gold passage was retrieved (the documents hold the answer).
no_doc and out_of_scope instances are "not backed" (the positive class).

The threshold is picked on the tune split (best F1, refusals excluded since they are flagged anyway),
error rates are reported on the test split. Writes reports/results/llm_calibration.json (read by the
server) and llm_calibration.csv. Replies are cached in data/cache/llm/, so a rerun costs nothing.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .. import config
from ..detector import alert_metrics, choose_threshold
from ..engine import build_engine
from ..llm import GroqGenerator, build_messages, is_refusal
from ..scenarios import build_instances
from ..utility import cosine, token_f1

OUT_JSON = config.RESULTS / "llm_calibration.json"


def main():
    P = config.params()
    k = P.get("llm", {}).get("calib_k", 4)
    eng = build_engine()
    gen = GroqGenerator(eng.embedder)
    insts = build_instances(eng.questions, eng.oos, eng.retriever, eng.outdated, k,
                            scenarios=("normal", "no_doc", "out_of_scope"))
    print(f"{len(insts)} instances, k={k}, model {gen.model}: {2 * len(insts)} LLM calls (cached ones are free)")

    jobs = [build_messages(i.question, i.passages) for i in insts] + [build_messages(i.question, []) for i in insts]
    done = [0]

    def call(m):
        out = gen.complete(m)
        done[0] += 1
        if done[0] % 20 == 0:
            print(f"  {done[0]}/{len(jobs)}", flush=True)
        return out

    with ThreadPoolExecutor(gen.workers) as ex:
        list(ex.map(call, jobs))

    rows = []
    for inst in insts:
        full = gen.generate(inst.question, inst.passages)
        empty = gen.generate(inst.question, [])
        gold_in = bool(set(inst.gold_ids) & {p.id for p in inst.passages})
        rows.append(dict(qid=inst.qid, scenario=inst.scenario, split=inst.split,
                         backed=inst.scenario == "normal" and gold_in,
                         refusal=is_refusal(full.text),
                         total=round(1.0 - token_f1(empty.text, full.text), 4),
                         total_cosine=round(1.0 - cosine(eng.embedder, empty.text, full.text), 4),
                         reply=full.text, reply_no_docs=empty.text))
    eng.embedder.save()
    df = pd.DataFrame(rows)
    df.to_csv(config.RESULTS / "llm_calibration.csv", index=False)

    y = ~df["backed"]
    tune, test, nr = df["split"] == "tune", df["split"] == "test", ~df["refusal"]
    thr = choose_threshold(df.loc[tune & nr, "total"], y[tune & nr])
    flagged = df["refusal"] | (df["total"] < thr)

    def rates(m):
        return {"caught_not_backed": round(float(flagged[m & y].mean()), 3),
                "false_alarm_on_backed": round(float(flagged[m & ~y].mean()), 3),
                "n_backed": int((m & ~y).sum()), "n_not_backed": int((m & y).sum()),
                "threshold_only": alert_metrics(df.loc[m, "total"], y[m], thr)}

    def auc(col):
        pos, neg = df.loc[y & nr, col].to_numpy(), df.loc[~y & nr, col].to_numpy()
        pairs = [(n > p) + 0.5 * (n == p) for p in pos for n in neg]
        return round(float(np.mean(pairs)), 3) if pairs else None

    res = {"model": gen.model, "k": k, "utility": "f1_full", "threshold": thr, "n": len(df),
           "tune": rates(tune), "test": rates(test),
           "refusal_rate": {s: round(float(g["refusal"].mean()), 3) for s, g in df.groupby("scenario")},
           "auc_without_refusals": {"f1_full": auc("total"), "sim_full": auc("total_cosine")}}
    OUT_JSON.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

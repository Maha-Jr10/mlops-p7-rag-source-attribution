"""Experiment 7: one self-hosted LLM writes the reply AND scores it (the probability score in production).

    python -m ragattr.experiments.self_scoring

Experiment 6 scored the extractive generator's answer with Qwen, so the scorer was not the writer. Here
Qwen2.5-0.5B-Instruct, run locally on CPU, is the support chatbot: it writes its reply with the same prompt
as the Groq chatbot (llm.build_messages), greedy decoding, then scores that same reply with the same prompt:

    v(S) = mean log P(token of the reply | question, passages in S)        (teacher forcing, per token)

Same protocol and labels as the Groq calibration (llm_calibration.py), k = 4:
  instances   normal, no_doc, out_of_scope; "backed" = normal with the gold passage retrieved
  1. not covered   the reply says the base does not cover the question (llm.is_refusal): flagged
  2. alert         otherwise total = v(N) - v(empty) below a threshold chosen on tune (best F1)
Compared with the text signal the Groq chatbot uses, total = 1 - F1(reply without documents, reply),
which needs a second generation. Citations: on backed replies, is the passage with the largest exact
Shapley value the gold passage? Replies are cached in data/cache/qwen_gen/, scores in data/cache/logprob/.
"""
from __future__ import annotations

import hashlib
import json

import mlflow
import numpy as np
import pandas as pd

from .. import config
from ..attribution import exact_shapley
from ..detector import alert_metrics, choose_threshold
from ..engine import build_engine
from ..llm import build_messages, is_refusal
from ..scenarios import build_instances
from ..utility import token_f1
from .logprob import MODEL, LogProbScorer

K = 4
MAX_NEW = 96


class QwenChat:
    """Greedy replies of the local model, cached on disk."""

    def __init__(self, scorer: LogProbScorer):
        self.s = scorer
        self.cache = config.CACHE_DIR / "qwen_gen"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def reply(self, question: str, passages) -> str:
        msgs = build_messages(question, list(passages))
        key = hashlib.sha256(json.dumps([MODEL, MAX_NEW, msgs]).encode()).hexdigest()
        f = self.cache / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["text"]
        self.s._load()
        import torch
        tok, model = self.s._tok, self.s._model
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        with torch.no_grad():
            out = model.generate(ids, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        f.write_text(json.dumps({"model": MODEL, "text": text}), encoding="utf-8")
        self.calls += 1
        return text


class SelfGame:
    """v(S) = mean token log-probability of the model's own reply given the passages of S."""

    def __init__(self, scorer: LogProbScorer, question: str, passages, reply: str):
        self.scorer, self.question, self.passages, self.reply = scorer, question, list(passages), reply
        self.n = len(passages)
        self.full = tuple(range(self.n))
        scorer._load()
        self.n_tok = max(len(scorer._tok(reply, add_special_tokens=False).input_ids), 1)
        self._values: dict[tuple[int, ...], float] = {}

    def value(self, coalition) -> float:
        key = tuple(sorted(coalition))
        if key not in self._values:
            lp = self.scorer.score(self.question, [self.passages[i] for i in key], self.reply)
            self._values[key] = lp / self.n_tok
        return self._values[key]

    def view(self):
        from ..game import CountingView
        return CountingView(self)


def main():
    scorer = LogProbScorer()
    chat = QwenChat(scorer)
    eng = build_engine()
    insts = build_instances(eng.questions, eng.oos, eng.retriever, eng.outdated, K,
                            scenarios=("normal", "no_doc", "out_of_scope"))
    print(f"{len(insts)} instances, k={K}, {MODEL} writes and scores its own replies (cached are free)")
    rows = []
    for n, inst in enumerate(insts, 1):
        full = chat.reply(inst.question, inst.passages)
        empty = chat.reply(inst.question, [])
        gold_in = bool(set(inst.gold_ids) & {p.id for p in inst.passages})
        backed = inst.scenario == "normal" and gold_in
        refusal = is_refusal(full)
        g = SelfGame(scorer, inst.question, inst.passages, full)
        top_gold = None
        if backed and not refusal:
            phi = exact_shapley(g.view(), K)
            top_gold = inst.passages[int(np.argmax(phi))].id in set(inst.gold_ids)
        rows.append(dict(qid=inst.qid, scenario=inst.scenario, split=inst.split, backed=backed, refusal=refusal,
                         total_logprob=round(float(g.value(g.full) - g.value(())), 4),
                         total_f1=round(1.0 - token_f1(empty, full), 4), top_is_gold=top_gold,
                         reply=full, reply_no_docs=empty))
        if n % 10 == 0:
            print(f"  {n}/{len(insts)} instances", flush=True)
    df = pd.DataFrame(rows)
    R = config.RESULTS
    df.to_csv(R / "self_scoring.csv", index=False)

    y = ~df["backed"]
    tune, test, nr = df["split"] == "tune", df["split"] == "test", ~df["refusal"]
    res = {"model": MODEL, "k": K, "n": len(df), "n_test": int(test.sum()),
           "refusal_rate": {s: round(float(gr["refusal"].mean()), 3) for s, gr in df.groupby("scenario")}}
    for sig in ("total_logprob", "total_f1"):
        thr = choose_threshold(df.loc[tune & nr, sig], y[tune & nr])
        flagged = df["refusal"] | (df[sig] < thr)

        def rates(m, flagged=flagged, sig=sig, thr=thr):
            return {"caught_not_backed": round(float(flagged[m & y].mean()), 3),
                    "false_alarm_on_backed": round(float(flagged[m & ~y].mean()), 3),
                    "n_backed": int((m & ~y).sum()), "n_not_backed": int((m & y).sum()),
                    "threshold_only": alert_metrics(df.loc[m, sig], y[m], thr)}

        pos, neg = df.loc[y & nr, sig].to_numpy(), df.loc[~y & nr, sig].to_numpy()
        auc = float(np.mean([(b > a) + 0.5 * (b == a) for a in pos for b in neg])) if len(pos) and len(neg) else None
        res[sig] = {"threshold": thr, "tune": rates(tune), "test": rates(test),
                    "auc_without_refusals": None if auc is None else round(auc, 3)}
    tg = df["top_is_gold"].dropna()
    res["citations"] = {"top_passage_is_gold": round(float(tg.astype(bool).mean()), 3), "n": int(len(tg))}
    (R / "self_scoring_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    prod_f, calib_f = R / "logprob_production_summary.json", R / "llm_calibration.json"
    if prod_f.exists() and calib_f.exists():   # the comparison figure needs experiment 6 and the Groq calibration
        from ..figures import fig_probability
        fig_probability(json.loads(prod_f.read_text()), json.loads(calib_f.read_text()), res,
                        config.FIGURES / "fig10_probability.png")
    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("rag-source-attribution")
    with mlflow.start_run(run_name="exp7_self_scoring"):
        mlflow.log_params({"model": MODEL, "k": K, "utility": "log-likelihood of the model's own reply"})
        for sig in ("total_logprob", "total_f1"):
            t = res[sig]["test"]
            mlflow.log_metrics({f"{sig}.caught": t["caught_not_backed"],
                                f"{sig}.false_alarm": t["false_alarm_on_backed"],
                                f"{sig}.threshold": res[sig]["threshold"]})
        mlflow.log_metric("citations.top_is_gold", res["citations"]["top_passage_is_gold"])
        mlflow.log_artifact(str(R / "self_scoring_summary.json"))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

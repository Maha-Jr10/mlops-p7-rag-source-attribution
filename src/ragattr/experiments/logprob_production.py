"""Experiment 6: the probability score in production, with no reference answer.

    python -m ragattr.experiments.logprob_production

Experiment 5 scored the REFERENCE answer, which does not exist in production. Here v(S) is the
probability of the system's OWN final answer F (the answer written with all k passages):

    v(S) = mean log P(token of F | question, passages in S)      (per token, so answers of different
                                                                    lengths are comparable)

Like ContextCite, it needs no human answer. It is computed by Qwen2.5-0.5B-Instruct on CPU, while F
comes from the extractive generator, so we know exactly where F came from (the scorer is not the
generator: a limit, stated in the report).

Same instances as experiments 2 and 3 but k = 4 (cached in data/cache/logprob/):
  alert      total contribution v(N) - v(empty) below a threshold chosen on tune; error rates on test
  citations  passages carrying at least a share of the total, on the healthy system's grounded answers
Both are compared with the similarity utility sim_full on exactly the same instances.
"""
from __future__ import annotations

import json

import mlflow
import numpy as np
import pandas as pd

from .. import config
from ..attribution import exact_shapley
from ..detector import alert_metrics, choose_threshold
from ..engine import build_engine
from ..metrics import set_prf
from ..scenarios import build_instances, is_supported
from .logprob import MODEL, LogProbScorer

K = 4
SHARES = (0.1, 0.2, 0.3)


class OwnAnswerGame:
    """v(S) = mean token log-probability of the fixed final answer, given the passages of S."""

    def __init__(self, scorer: LogProbScorer, question: str, passages, answer: str, n_tokens: int):
        self.scorer, self.question, self.passages, self.answer = scorer, question, list(passages), answer
        self.n = len(passages)
        self.full = tuple(range(self.n))
        self.n_tokens = max(n_tokens, 1)
        self._values: dict[tuple[int, ...], float] = {}

    def value(self, coalition) -> float:
        key = tuple(sorted(coalition))
        if key not in self._values:
            lp = self.scorer.score(self.question, [self.passages[i] for i in key], self.answer)
            self._values[key] = lp / self.n_tokens
        return self._values[key]

    def view(self):
        from ..game import CountingView
        return CountingView(self)


def contributors(phi, share):
    phi = np.asarray(phi, float)
    tot = phi.sum()
    return {i for i, x in enumerate(phi) if tot > 0 and x >= share * tot}


def main():
    scorer = LogProbScorer()
    scorer._load()
    eng = build_engine()
    insts = build_instances(eng.questions, eng.oos, eng.retriever, eng.outdated, K)
    print(f"{len(insts)} instances, k={K}, model {MODEL}: 16 passes for grounded normal answers, "
          "2 otherwise (cached are free)")
    rows = []
    for n, inst in enumerate(insts, 1):
        g_sim = eng.game(inst, "sim_full")
        ans = g_sim.answer(g_sim.full)
        n_tok = len(scorer._tok(ans.text, add_special_tokens=False).input_ids)
        g_lp = OwnAnswerGame(scorer, inst.question, inst.passages, ans.text, n_tok)
        # Full Shapley values are needed only for the citations (healthy system, grounded answers); the
        # alert needs only v(N) and v(empty), 2 passes instead of 16.
        need_phi = inst.scenario == "normal" and ans.mode == "grounded"
        phi_lp = exact_shapley(g_lp.view(), K) if need_phi else np.full(K, np.nan)
        phi_sim = exact_shapley(g_sim.view(), K)
        used = sorted({i for i, p in enumerate(inst.passages) if p.id in set(ans.used_ids)})
        rows.append(dict(qid=inst.qid, scenario=inst.scenario, split=inst.split, mode=ans.mode,
                         fabricated=ans.fabricated,
                         supported=is_supported(inst, ans.used_ids) and not ans.fabricated,
                         total_logprob=float(g_lp.value(g_lp.full) - g_lp.value(())),
                         total_sim=float(g_sim.value(g_sim.full) - g_sim.value(())),
                         phi_logprob=[None if np.isnan(x) else round(float(x), 5) for x in phi_lp],
                         phi_sim=phi_sim.round(5).tolist(), used=used))
        if n % 20 == 0:
            print(f"  {n}/{len(insts)} instances", flush=True)
    eng.embedder.save()
    df = pd.DataFrame(rows)
    R = config.RESULTS
    df.to_json(R / "logprob_production.json", orient="records", indent=1)

    tune, test, y = df["split"] == "tune", df["split"] == "test", df["fabricated"]
    alert = {}
    for sig in ("total_logprob", "total_sim"):
        t = choose_threshold(df.loc[tune, sig], y[tune])
        alert[sig] = {"threshold": t, "test": alert_metrics(df.loc[test, sig], y[test], t)}

    items = df[(df["scenario"] == "normal") & (df["mode"] == "grounded")]
    cites = {}
    for col in ("phi_logprob", "phi_sim"):
        def score(part, share, col=col):
            pr = [set_prf(contributors(r[col], share), set(r["used"])) for _, r in part.iterrows()]
            p = np.nanmean([a for a, _ in pr])
            r = np.nanmean([b for _, b in pr])
            return p, r

        tune_items = items[items["split"] == "tune"]
        share = max(SHARES, key=lambda s: (lambda p, r: 2 * p * r / (p + r) if p + r else 0)(*score(tune_items, s)))
        p, r = score(items, share)
        cites[col] = {"share": share, "precision": round(float(p), 3), "recall": round(float(r), 3)}
    top3 = [set_prf({0, 1, 2}, set(r["used"])) for _, r in items.iterrows()]
    cites["citations_top3"] = {"precision": round(float(np.mean([a for a, _ in top3])), 3),
                               "recall": round(float(np.mean([b for _, b in top3])), 3)}

    summ = {"model": MODEL, "k": K, "n": len(df), "n_test": int(test.sum()), "n_grounded_normal": len(items),
            "alert": alert, "citations": cites}
    (R / "logprob_production_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("rag-source-attribution")
    with mlflow.start_run(run_name="exp6_logprob_production"):
        mlflow.log_params({"model": MODEL, "k": K, "utility": "log-likelihood of the system's own answer"})
        for sig, a in alert.items():
            mlflow.log_metrics({f"{sig}.threshold": a["threshold"], **{f"{sig}.test.{m}": v
                                for m, v in a["test"].items() if isinstance(v, (int, float))}})
        for col, c in cites.items():
            mlflow.log_metrics({f"cite.{col}.{m}": v for m, v in c.items()})
        mlflow.log_artifact(str(R / "logprob_production_summary.json"))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

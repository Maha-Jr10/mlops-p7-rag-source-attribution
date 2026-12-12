"""Experiment 5: the paper's utility, the log-likelihood of the reference answer (Nematov et al. 2025, Eq. 2).

    python -m ragattr.experiments.logprob

v(S) = log P(reference answer | question, passages in S), computed with teacher forcing by a small
open LLM (Qwen2.5-0.5B-Instruct, about 1 GB, CPU): the model reads the prompt with the passages of S
and the reference answer already written as the assistant's reply, and we add up the log-probability
of every answer token. Nothing is generated, so there is no wording noise. This needs the model's
token probabilities, which is why the main experiments use text similarity instead (the extractive
generator has no probabilities, and chat APIs do not score a given text).

Setup: the 50 questions of the healthy system, k = 4 (16 coalitions, 800 forward passes, cached in
data/cache/logprob/). Two questions:
  1. fidelity   with this utility, how close are the cheap methods to exact Shapley (the paper's
                experiment 1, Precision@1 included)?
  2. gold       does the top passage under this utility match the gold passage, compared with our
                text-similarity utilities (sim_ref, sim_full) on the same instances?
"""
from __future__ import annotations

import hashlib
import json

import mlflow
import numpy as np
import pandas as pd

from .. import config
from ..attribution import (
    beta_shapley,
    context_cite,
    exact_shapley,
    kernel_shap,
    leave_one_out,
    monte_carlo_shapley,
    tmc_shapley,
)
from ..engine import build_engine
from ..game import CountingView
from ..llm import SYSTEM
from ..metrics import rank_corr, top1_agree
from ..scenarios import build_instances

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
K = 4
REPS = 5


class LogProbScorer:
    """Teacher-forced log-likelihood of a target answer, cached on disk."""

    def __init__(self, model_name: str = MODEL):
        self.model_name = model_name
        self.cache_dir = config.CACHE_DIR / "logprob"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tok = self._model = None
        self.calls = 0

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            torch.set_num_threads(max(1, torch.get_num_threads()))
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch.float32)
            self._model.eval()

    @staticmethod
    def messages(question: str, passages) -> list[dict]:
        ctx = "\n".join(f"[{i + 1}] {p.title}: {p.text}" for i, p in enumerate(passages)) or "(no passages)"
        return [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Knowledge base passages:\n{ctx}\n\nCustomer: {question}"}]

    def score(self, question: str, passages, target: str) -> float:
        msgs = self.messages(question, passages)
        key = hashlib.sha256(json.dumps([self.model_name, msgs, target]).encode()).hexdigest()
        f = self.cache_dir / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["logprob"]
        self._load()
        import torch
        prompt = self._tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        p_ids = self._tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
        t_ids = self._tok(target, return_tensors="pt", add_special_tokens=False).input_ids
        ids = torch.cat([p_ids, t_ids], dim=1)
        with torch.no_grad():
            logits = self._model(ids).logits[0, :-1].float()
        logp = torch.log_softmax(logits, dim=-1)
        start = p_ids.shape[1] - 1                       # logits at position t predict token t + 1
        tgt = ids[0, p_ids.shape[1]:]
        lp = float(logp[start:start + len(tgt)].gather(1, tgt[:, None]).sum())
        f.write_text(json.dumps({"model": self.model_name, "logprob": lp, "n_tokens": int(len(tgt))}), encoding="utf-8")
        self.calls += 1
        return lp


class LogProbGame:
    """v(S) = log P(reference | question, S). Same interface as AnswerGame for the attribution methods."""

    def __init__(self, scorer: LogProbScorer, question: str, passages, target: str):
        self.scorer, self.question, self.passages, self.target = scorer, question, list(passages), target
        self.n = len(passages)
        self._values: dict[tuple[int, ...], float] = {}

    def value(self, coalition) -> float:
        key = tuple(sorted(coalition))
        if key not in self._values:
            self._values[key] = self.scorer.score(self.question, [self.passages[i] for i in key], self.target)
        return self._values[key]

    def view(self) -> CountingView:
        return CountingView(self)


def approximations(game, seed: int) -> list[tuple[str, int, int, np.ndarray, int]]:
    """(method, budget, rep, phi, calls) for every cheap method, with budgets that make sense at k = 4."""
    A = config.params()["attribution"]
    ab = A["beta"]
    out = []
    v = game.view()
    out.append(("loo", K + 1, 0, leave_one_out(v, K), v.calls))
    for r in range(REPS):
        rng = lambda b: np.random.default_rng(seed + 1000 * r + b)  # noqa: E731
        for m in (1, 2, 4):
            v = game.view()
            out.append(("monte_carlo", m, r, monte_carlo_shapley(v, K, m, rng(m)), v.calls))
            v = game.view()
            out.append(("tmc", m, r, tmc_shapley(v, K, m, rng(m), A["tmc_tolerance"]), v.calls))
        for b in (8, 12):
            v = game.view()
            out.append(("kernel_shap", b, r, kernel_shap(v, K, b, rng(b)), v.calls))
            v = game.view()
            out.append(("context_cite", b, r, context_cite(v, K, b, rng(b), A["contextcite_lasso"]), v.calls))
        for s in (1, 2):
            v = game.view()
            out.append(("beta_shapley", s, r, beta_shapley(v, K, s, rng(s), ab["alpha"], ab["beta"]), v.calls))
    return out


def main():
    P = config.params()
    seed = P["seed"]
    eng = build_engine()
    scorer = LogProbScorer()
    insts = build_instances(eng.questions, [], eng.retriever, eng.outdated, K, scenarios=("normal",))
    print(f"{len(insts)} questions, k={K}, model {MODEL}: {len(insts) * 2 ** K} forward passes (cached ones are free)")

    fid, gold = [], []
    for n, inst in enumerate(insts, 1):
        game = LogProbGame(scorer, inst.question, inst.passages, inst.reference)
        exact = exact_shapley(game.view(), K)
        for method, budget, rep, phi, calls in approximations(game, seed):
            sp, kt = rank_corr(exact, phi)
            fid.append(dict(qid=inst.qid, method=method, budget=budget, rep=rep, calls=calls, spearman=sp,
                            kendall=kt, top1=top1_agree(exact, phi)))
        gold_pos = {i for i, p in enumerate(inst.passages) if p.id in set(inst.gold_ids)}
        row = dict(qid=inst.qid, split=inst.split, gold_in_k=bool(gold_pos), v_empty=game.value(()),
                   v_full=game.value(tuple(range(K))), phi_logprob=exact.round(4).tolist())
        for util in ("sim_ref", "sim_full"):
            g = eng.game(inst, util)
            ph = exact_shapley(g.view(), K)
            row[f"phi_{util}"] = ph.round(4).tolist()
            row[f"spearman_logprob_vs_{util}"] = rank_corr(exact, ph)[0]
            row[f"top1_gold_{util}"] = bool(gold_pos) and int(np.argmax(ph)) in gold_pos
        row["top1_gold_logprob"] = bool(gold_pos) and int(np.argmax(exact)) in gold_pos
        gold.append(row)
        if n % 10 == 0:
            print(f"  {n}/{len(insts)} questions", flush=True)
    eng.embedder.save()

    R = config.RESULTS
    fd, gd = pd.DataFrame(fid), pd.DataFrame(gold)
    fd.to_csv(R / "logprob_fidelity_raw.csv", index=False)
    gd.to_json(R / "logprob_gold.json", orient="records", indent=1)
    fs = (fd.groupby(["method", "budget"]).agg(calls=("calls", "mean"), spearman=("spearman", "mean"),
                                               kendall=("kendall", "mean"), top1=("top1", "mean"))
          .reset_index().round(3))
    fs.to_csv(R / "logprob_fidelity_summary.csv", index=False)
    g_in = gd[gd["gold_in_k"]]
    summ = {"model": MODEL, "k": K, "n_questions": len(gd), "n_gold_in_k": int(len(g_in)),
            "mean_v_empty": round(float(gd["v_empty"].mean()), 3),
            "mean_v_full": round(float(gd["v_full"].mean()), 3),
            "top1_is_gold": {u: round(float(g_in[f"top1_gold_{u}"].mean()), 3)
                             for u in ("logprob", "sim_ref", "sim_full")},
            "spearman_logprob_vs": {u: round(float(gd[f"spearman_logprob_vs_{u}"].mean()), 3)
                                    for u in ("sim_ref", "sim_full")},
            "fidelity": fs.to_dict(orient="records")}
    (R / "logprob_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("rag-source-attribution")
    with mlflow.start_run(run_name="exp5_logprob_utility"):
        mlflow.log_params({"model": MODEL, "k": K, "utility": "log-likelihood of the reference"})
        mlflow.log_metrics({f"top1_is_gold.{u}": v for u, v in summ["top1_is_gold"].items()})
        for _, r in fs.iterrows():
            mlflow.log_metrics({f"{r.method}.b{int(r.budget)}.spearman": float(r.spearman),
                                f"{r.method}.b{int(r.budget)}.top1": float(r.top1)})
        mlflow.log_artifact(str(R / "logprob_summary.json"))
    print(json.dumps({k: v for k, v in summ.items() if k != "fidelity"}, indent=2))
    print(fs.to_string())


if __name__ == "__main__":
    main()

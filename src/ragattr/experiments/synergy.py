"""Experiment 4: the synergy case of Nematov et al. (2025, section 3.4.3), on the real LLM (Groq).

    python -m ragattr.experiments.synergy

Each of the 20 fictional two-hop questions (data/synergy/synergy.jsonl) needs TWO passages together:
  A  links the question to B          "Clients in Banjul are served by the West Africa desk."
  B  holds the value the answer needs  "The West Africa desk is managed by Awa Sowe."
Neither passage answers alone. The extractive generator cannot combine two facts, so the generator
here is the LLM. Each question gets k = 4 passages: A, B and the two closest real FAQ passages as
distractors. To test the position bias reported in the paper, every question is run twice:
A in first position, then B in first position. Exact Shapley = 2^4 = 16 LLM calls per instance
(640 in all, cached on disk); every cheaper method reuses those cached answers.

Two utilities, on the same cached answers:
  f1_ref     token F1 of the answer from S to the reference answer. It favours the passage whose words
             end up in the answer (B), so the linking passage A is underrated.
  key_match  correctness: 1 if the answer states the expected final value (a regex per question), else 0.
             When neither passage alone gives the value, Shapley's symmetry splits the credit equally.
Plus the Shapley interaction index of every pair: positive for A and B when they only work together.
What we measure, per method:
  both_top2   A and B are the two passages with the largest values
  balance     min(phi_A, phi_B) / max(phi_A, phi_B): 1 means the credit is split equally, which is
              the fair answer when both are needed (Shapley's symmetry axiom)
  a_wins      share of instances where A (the link) gets more credit than B (the final value)
  first_wins  share of instances where the passage in first position gets more credit
And a check that the questions really are synergistic: v(A), v(B) alone against v(A + B).
"""
from __future__ import annotations

import json
from itertools import combinations

import mlflow
import numpy as np
import pandas as pd

from .. import config
from ..attribution import (
    beta_shapley_exact,
    context_cite,
    exact_shapley,
    interaction_matrix,
    kernel_shap,
    leave_one_out,
    monte_carlo_shapley,
    tmc_shapley,
)
from ..corpus import Passage, split_sentences
from ..engine import build_engine
from ..game import AnswerGame
from ..llm import GroqGenerator

DATA = config.DATA / "synergy" / "synergy.jsonl"
K = 4
REPS = 5
METHODS = ("exact", "loo", "monte_carlo", "kernel_shap", "tmc", "beta_shapley", "context_cite")
UTILITIES = ("f1_ref", "key_match")   # word overlap, then correctness


def _passage(d: dict) -> Passage:
    return Passage(id=d["id"], topic="synergy", version="current", source="illustrative (synergy test)",
                   illustrative=True, title=d["title"], text=d["text"], sentences=tuple(split_sentences(d["text"])))


def load_items() -> list[dict]:
    with open(DATA, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(engine) -> list[dict]:
    out = []
    for it in load_items():
        a, b = _passage(it["doc_a"]), _passage(it["doc_b"])
        d = [p for p, _ in engine.retriever.retrieve(it["question"], 2)]
        for order, ps in (("a_first", [a, d[0], b, d[1]]), ("b_first", [b, d[0], a, d[1]])):
            out.append(dict(item=it, order=order, passages=ps,
                            pos_a=[p.id for p in ps].index(a.id), pos_b=[p.id for p in ps].index(b.id)))
    return out


def attributions(game: AnswerGame, seed: int) -> dict[str, list[np.ndarray]]:
    A = config.params()["attribution"]
    ab = A["beta"]
    res = {"exact": [exact_shapley(game.view(), K)], "loo": [leave_one_out(game.view(), K)],
           "beta_shapley": [beta_shapley_exact(game.view(), K, ab["alpha"], ab["beta"])]}
    res["monte_carlo"] = [monte_carlo_shapley(game.view(), K, 2, np.random.default_rng(seed + r)) for r in range(REPS)]
    res["tmc"] = [tmc_shapley(game.view(), K, 2, np.random.default_rng(seed + r), A["tmc_tolerance"])
                  for r in range(REPS)]
    res["kernel_shap"] = [kernel_shap(game.view(), K, 8, np.random.default_rng(seed + r)) for r in range(REPS)]
    res["context_cite"] = [context_cite(game.view(), K, 8, np.random.default_rng(seed + r), A["contextcite_lasso"])
                           for r in range(REPS)]
    return res


def main():
    P = config.params()
    seed = P["seed"]
    eng = build_engine()
    gen = GroqGenerator(eng.embedder)
    insts = build(eng)
    print(f"{len(insts)} instances, k={K}, model {gen.model}: {len(insts) * 2 ** K} LLM calls (cached ones are free)")
    for n, inst in enumerate(insts, 1):
        subsets = [[inst["passages"][i] for i in S] for s in range(K + 1) for S in combinations(range(K), s)]
        gen.prefetch(inst["item"]["question"], subsets)
        if n % 5 == 0:
            print(f"  {n}/{len(insts)} instances cached", flush=True)

    rows, checks, inter = [], [], []
    for inst in insts:
        it, pa, pb = inst["item"], inst["pos_a"], inst["pos_b"]
        base = AnswerGame(it["question"], inst["passages"], gen, "f1_ref", it["reference_answer"], it["key"])
        for util in UTILITIES:
            game = base.with_utility(util)
            if util == "f1_ref":
                checks.append(dict(qid=it["id"], order=inst["order"], split=it["split"], v_empty=game.value(()),
                                   v_a=game.value((pa,)), v_b=game.value((pb,)),
                                   v_ab=game.value(tuple(sorted((pa, pb)))), v_full=game.value(game.full),
                                   answer=game.answer(game.full).text))
            im = interaction_matrix(game.view(), K)
            pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
            best = max(pairs, key=lambda q: im[q])
            inter.append(dict(qid=it["id"], order=inst["order"], utility=util, i_ab=float(im[min(pa, pb), max(pa, pb)]),
                              i_others=float(np.mean([im[q] for q in pairs if set(q) != {pa, pb}])),
                              top_pair_is_ab=set(best) == {pa, pb},
                              v_a=game.value((pa,)), v_b=game.value((pb,)), v_ab=game.value(tuple(sorted((pa, pb))))))
            for method, phis in attributions(game, seed).items():
                for rep, phi in enumerate(phis):
                    top2 = set(np.argsort(-phi, kind="stable")[:2].tolist())
                    hi, lo = max(phi[pa], phi[pb]), min(phi[pa], phi[pb])
                    first = 0
                    rows.append(dict(qid=it["id"], order=inst["order"], split=it["split"], utility=util, method=method,
                                     rep=rep, phi_a=float(phi[pa]), phi_b=float(phi[pb]),
                                     phi_distractors=float(sum(phi[i] for i in range(K) if i not in (pa, pb))),
                                     both_top2=top2 == {pa, pb},
                                     balance=float(lo / hi) if hi > 1e-9 else np.nan,
                                     a_wins=bool(phi[pa] > phi[pb] + 1e-9),
                                     first_wins=bool(phi[first] > phi[pb if first == pa else pa] + 1e-9)))
    eng.embedder.save()
    df, ck, ix = pd.DataFrame(rows), pd.DataFrame(checks), pd.DataFrame(inter)
    R = config.RESULTS
    df.to_csv(R / "synergy.csv", index=False)
    ck.to_csv(R / "synergy_checks.csv", index=False)
    ix.to_csv(R / "synergy_interaction.csv", index=False)

    ck["synergistic"] = (ck["v_ab"] - np.maximum(ck["v_a"], ck["v_b"])) >= 0.10
    summ = {"model": gen.model, "k": K, "n_questions": int(ck["qid"].nunique()), "n_instances": len(ck),
            "utility": "f1_ref",
            "check": {c: round(float(ck[c].mean()), 3) for c in ("v_empty", "v_a", "v_b", "v_ab", "v_full")}
            | {"share_synergistic": round(float(ck["synergistic"].mean()), 3)},
            "methods": {}}
    def per_method(util):
        out = {}
        for m in METHODS:
            d = df[(df["method"] == m) & (df["utility"] == util)]
            out[m] = {"both_top2": round(float(d["both_top2"].mean()), 3),
                      "balance": round(float(d["balance"].mean()), 3),
                      "a_wins": round(float(d["a_wins"].mean()), 3),
                      "first_wins": round(float(d["first_wins"].mean()), 3),
                      "mean_phi_a": round(float(d["phi_a"].mean()), 3),
                      "mean_phi_b": round(float(d["phi_b"].mean()), 3),
                      "mean_phi_distractors": round(float(d["phi_distractors"].mean()), 3)}
        return out

    summ["methods"] = per_method("f1_ref")
    km = ix[ix["utility"] == "key_match"]
    summ["key_match"] = {
        "check": {"v_a": round(float(km["v_a"].mean()), 3), "v_b": round(float(km["v_b"].mean()), 3),
                  "v_ab": round(float(km["v_ab"].mean()), 3)},
        "methods": per_method("key_match")}
    # Strict synergy: neither passage alone gives the value, both together do. In the other cases the LLM
    # often fills in the link itself from B alone, so B really does deserve more credit there.
    strict_mask = (km["v_a"] == 0) & (km["v_b"] == 0) & (km["v_ab"] == 1)
    b_alone = (km["v_a"] == 0) & (km["v_b"] == 1)
    strict = set(zip(km.loc[strict_mask, "qid"], km.loc[strict_mask, "order"]))
    is_strict = [(q, o) in strict for q, o in zip(df["qid"], df["order"])]
    ds = df[is_strict]
    ixs = ix[[(q, o) in strict for q, o in zip(ix["qid"], ix["order"])]]
    summ["strict_synergy"] = {
        "n": int(strict_mask.sum()), "b_alone_enough": int(b_alone.sum()), "of": int(len(km)),
        "balance": {u: {m: round(float(g["balance"].mean()), 3) for m, g in ds[ds["utility"] == u].groupby("method")}
                    for u in UTILITIES},
        "both_top2": {u: {m: round(float(g["both_top2"].mean()), 3)
                          for m, g in ds[ds["utility"] == u].groupby("method")} for u in UTILITIES},
        "interaction": {u: {"mean_i_ab": round(float(g["i_ab"].mean()), 3),
                            "top_pair_is_ab": round(float(g["top_pair_is_ab"].mean()), 3)}
                        for u, g in ixs.groupby("utility")}}
    summ["interaction"] = {u: {"mean_i_ab": round(float(g["i_ab"].mean()), 3),
                               "mean_i_other_pairs": round(float(g["i_others"].mean()), 3),
                               "top_pair_is_ab": round(float(g["top_pair_is_ab"].mean()), 3)}
                           for u, g in ix.groupby("utility")}
    (R / "synergy_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(f"sqlite:///{config.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("rag-source-attribution")
    with mlflow.start_run(run_name="exp4_synergy"):
        mlflow.log_params({"model": gen.model, "k": K, "utility": "f1_ref", "n_instances": len(ck)})
        mlflow.log_metrics({f"check.{a}": b for a, b in summ["check"].items()})
        for m, vals in summ["methods"].items():
            mlflow.log_metrics({f"{m}.{a}": b for a, b in vals.items()})
        for m, vals in summ["key_match"]["methods"].items():
            mlflow.log_metrics({f"key_match.{m}.{a}": b for a, b in vals.items()})
        for u, vals in summ["interaction"].items():
            mlflow.log_metrics({f"interaction.{u}.{a}": b for a, b in vals.items()})
        mlflow.log_artifact(str(R / "synergy_summary.json"))

    from ..figures import fig_synergy, fig_synergy_strict
    fig_synergy(summ, config.FIGURES / "fig8_synergy.png")
    fig_synergy_strict(summ, config.FIGURES / "fig9_synergy_strict.png")
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()

"""Experiment 1: how close are LOO, Monte Carlo, KernelSHAP (and TMC-Shapley, Beta Shapley, ContextCite,
the other methods of Nematov et al. 2025) to exact Shapley, and at what cost.

For every question (healthy system) and k in {4, 6, 8}: exact Shapley (2^k calls) is the reference.
Every approximation is run with several budgets and 5 seeds; we record Spearman, Kendall, top 1
agreement, mean absolute error and the number of distinct generator calls.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config
from ..attribution import (
    beta_shapley,
    beta_shapley_exact,
    context_cite,
    exact_shapley,
    kernel_shap,
    leave_one_out,
    monte_carlo_shapley,
    tmc_shapley,
)
from ..metrics import rank_corr, top1_agree
from ..scenarios import build_instances


def run(engine, utility: str | None = None) -> pd.DataFrame:
    P = config.params()
    utility = utility or P["attribution"]["utility"]
    seed, reps = P["seed"], P["attribution"]["repeats"]
    rows = []
    for k in P["retrieval"]["k_fidelity"]:
        insts = build_instances(engine.questions, [], engine.retriever, engine.outdated, k, scenarios=("normal",))
        for inst in insts:
            game = engine.game(inst, utility)
            v = game.view()
            exact = exact_shapley(v, k)
            base = dict(qid=inst.qid, k=k, utility=utility, exact_calls=v.calls)

            def record(method, budget, rep, phi, calls, exact=exact, base=base):
                sp, kt = rank_corr(exact, phi)
                rows.append(dict(base, method=method, budget=budget, rep=rep, calls=calls, spearman=sp,
                                 kendall=kt, top1=top1_agree(exact, phi), mae=float(np.abs(phi - exact).mean())))

            v = game.view()
            record("loo", k + 1, 0, leave_one_out(v, k), v.calls)
            for m in P["attribution"]["mc_permutations"]:
                for r in range(reps):
                    v = game.view()
                    phi = monte_carlo_shapley(v, k, m, np.random.default_rng(seed + 1000 * r + m))
                    record("monte_carlo", m, r, phi, v.calls)
            for b_eff in sorted({min(b, 2 ** k) for b in P["attribution"]["kernel_budgets"]}):
                b = b_eff
                for r in range(reps):
                    v = game.view()
                    phi = kernel_shap(v, k, b_eff, np.random.default_rng(seed + 1000 * r + b))
                    record("kernel_shap", b_eff, r, phi, v.calls)
            A = P["attribution"]
            for m in A["mc_permutations"]:
                for r in range(reps):
                    v = game.view()
                    phi = tmc_shapley(v, k, m, np.random.default_rng(seed + 1000 * r + m), A["tmc_tolerance"])
                    record("tmc", m, r, phi, v.calls)
            ab = A["beta"]
            v = game.view()
            record("beta_exact", 2 ** k, 0, beta_shapley_exact(v, k, ab["alpha"], ab["beta"]), v.calls)
            for sp in A["beta_samples"]:
                for r in range(reps):
                    v = game.view()
                    phi = beta_shapley(v, k, sp, np.random.default_rng(seed + 1000 * r + sp), ab["alpha"], ab["beta"])
                    record("beta_shapley", sp, r, phi, v.calls)
            for b_eff in sorted({min(b, 2 ** k) for b in A["contextcite_budgets"]}):
                for r in range(reps):
                    v = game.view()
                    phi = context_cite(v, k, b_eff, np.random.default_rng(seed + 1000 * r + b_eff),
                                       A["contextcite_lasso"])
                    record("context_cite", b_eff, r, phi, v.calls)
    engine.embedder.save()
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Mean metrics per (k, method, budget). Questions with constant exact values have NaN correlations
    and are left out of the correlation means (their count is reported)."""
    g = df.groupby(["k", "method", "budget"])
    out = g.agg(calls=("calls", "mean"), spearman=("spearman", "mean"), kendall=("kendall", "mean"),
                top1=("top1", "mean"), mae=("mae", "mean"), n=("qid", "nunique"),
                n_ranked=("spearman", lambda s: int(s.notna().sum()))).reset_index()
    return out

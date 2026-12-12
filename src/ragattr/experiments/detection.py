"""Experiments 2 and 3 share one pass over every instance (k = 8, all scenarios).

For each instance: the full answer, which passages it really copied (provenance), the label
(supported or not), the exact Shapley values for sim_full and sim_ref, and the cheaper estimates
(LOO, Monte Carlo with 8 permutations, KernelSHAP with 32 coalitions) for the alert.
"""
from __future__ import annotations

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
from ..detector import alert_metrics, choose_threshold, signals
from ..metrics import set_prf
from ..scenarios import build_instances, is_supported

CHEAP = {"loo": None, "monte_carlo": 8, "kernel_shap": 32, "tmc": 8, "beta_shapley": 2, "context_cite": 32}
NEW = ("tmc", "beta_shapley", "context_cite")  # methods of Nematov et al. (2025)


def run(engine) -> tuple[pd.DataFrame, list[dict]]:
    P = config.params()
    k, seed = P["retrieval"]["k"], P["seed"]
    insts = build_instances(engine.questions, engine.oos, engine.retriever, engine.outdated, k)
    rows, details = [], []
    for inst in insts:
        g_full = engine.game(inst, "sim_full")
        ans = g_full.answer(g_full.full)
        used_pos = sorted({i for i, p in enumerate(inst.passages) if p.id in set(ans.used_ids)})
        row = dict(qid=inst.qid, scenario=inst.scenario, split=inst.split, fallback=ans.fallback,
                   mode=ans.mode, fabricated=ans.fabricated,
                   supported=is_supported(inst, ans.used_ids) and not ans.fabricated, used=",".join(ans.used_ids),
                   cited=",".join(ans.citations), answer=ans.text)
        det = dict(key=inst.key, qid=inst.qid, scenario=inst.scenario, split=inst.split, question=inst.question,
                   reference=inst.reference, answer=ans.text, fallback=ans.fallback, mode=ans.mode,
                   used_positions=used_pos,
                   passages=[dict(id=p.id, title=p.title, topic=p.topic, outdated=p.outdated) for p in inst.passages])
        v = g_full.view()
        phi = exact_shapley(v, k)
        s = signals(phi, v(()), v(g_full.full), inst.passages)
        row.update({f"exact_{a}": b for a, b in s.items()})
        det["phi_sim_full"] = phi.round(5).tolist()
        for name, budget in CHEAP.items():
            v = g_full.view()
            rng = np.random.default_rng(seed)
            if name == "loo":
                ph = leave_one_out(v, k)
            elif name == "monte_carlo":
                ph = monte_carlo_shapley(v, k, budget, rng)
            elif name == "kernel_shap":
                ph = kernel_shap(v, k, budget, rng)
            elif name == "tmc":
                ph = tmc_shapley(v, k, budget, rng, P["attribution"]["tmc_tolerance"])
            elif name == "beta_shapley":
                ab = P["attribution"]["beta"]
                ph = beta_shapley(v, k, budget, rng, ab["alpha"], ab["beta"])
            else:
                ph = context_cite(v, k, budget, rng, P["attribution"]["contextcite_lasso"])
            row[f"{name}_max_phi"] = float(ph.max())
            row[f"{name}_calls"] = v.calls
            det[f"phi_{name}"] = ph.round(5).tolist()
        if inst.in_scope:
            g_ref = g_full.with_utility("sim_ref")
            v = g_ref.view()
            phr = exact_shapley(v, k)
            row["exact_ref_max_phi"] = float(phr.max())
            row["sim_ref_full"] = v(g_ref.full)
            det["phi_sim_ref"] = phr.round(5).tolist()
        rows.append(row)
        details.append(det)
    engine.embedder.save()
    return pd.DataFrame(rows), details


def summarise_detection(df: pd.DataFrame, label: str = "fabricated") -> dict:
    """Threshold picked on the tune split, error rates reported on the test split.

    label = "fabricated": positive when the answer contains invented content (the PDF's question:
            no passage really carries the answer). This is what the attribution alert targets.
    label = "incorrect":  positive when the answer is not built from a gold passage (broader: also
            counts answers faithfully copied from the wrong or an outdated passage).
    """
    y = df["fabricated"] if label == "fabricated" else ~df["supported"]
    tune, test = df["split"] == "tune", df["split"] == "test"
    out = {}
    for sig in ["exact_max_phi", "exact_total", "loo_max_phi", "monte_carlo_max_phi", "kernel_shap_max_phi",
                "tmc_max_phi", "beta_shapley_max_phi", "context_cite_max_phi"]:
        t = choose_threshold(df.loc[tune, sig], y[tune])
        out[sig] = {"threshold": t, "tune": alert_metrics(df.loc[tune, sig], y[tune], t),
                    "test": alert_metrics(df.loc[test, sig], y[test], t)}
    # Combined rule: the main alert (total contribution below its threshold) OR stale top source
    t = out["exact_total"]["threshold"]
    alert = (df["exact_total"] < t) | df["exact_stale"]
    comb = {}
    for name, m in (("tune", tune), ("test", test)):
        a, yy = alert[m], y[m]
        tp, fp = int((a & yy).sum()), int((a & ~yy).sum())
        fn, tn = int((~a & yy).sum()), int((~a & ~yy).sum())
        comb[name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "fp_rate": fp / max(fp + tn, 1),
                      "fn_rate": fn / max(fn + tp, 1), "precision": tp / max(tp + fp, 1),
                      "recall": tp / max(tp + fn, 1), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}
    out["combined_ungrounded_or_stale"] = {"threshold": t, **comb}
    # Alert rate per scenario, all instances, with the main alert (total contribution) and the combined rule
    df = df.assign(alert_exact=df["exact_total"] < t, alert_combined=alert)
    out["per_scenario"] = (df.groupby("scenario")
                           .agg(n=("qid", "size"), fabricated=("fabricated", "mean"),
                                incorrect=("supported", lambda s: float((~s).mean())),
                                alert_exact=("alert_exact", "mean"), alert_combined=("alert_combined", "mean"))
                           .round(3).reset_index().to_dict(orient="records"))
    return out


def _contributors(phi, share: float) -> set[int]:
    """Passages whose phi is at least `share` of the total contribution of all passages."""
    phi = np.asarray(phi, float)
    tot = phi.sum()
    return {i for i, x in enumerate(phi) if tot > 0 and x >= share * tot}


CITE_METHODS = ("citations_top3", "sim_full", "loo", "monte_carlo", "kernel_shap") + NEW


def citation_study(df: pd.DataFrame, details: list[dict], shares=(0.1, 0.2, 0.3)) -> tuple[pd.DataFrame, dict]:
    """Experiment 3: cited sources (top 3 by rank) vs sources that really shaped the answer.

    Truth = the passages the extractive generator copied (known exactly in this lab), on the
    healthy system's grounded answers. A passage "contributes" when its phi is at least `share`
    of the total; `share` is picked on the tune split (best F1 for exact Shapley) and the
    numbers below are reported on the test split.
    """
    items = [d for d in details if d["scenario"] == "normal" and d["mode"] == "grounded"]

    def score(d, name, share):
        truth = set(d["used_positions"])
        pred = {0, 1, 2} if name == "citations_top3" else _contributors(d[f"phi_{name}"], share)
        p, r = set_prf(pred, truth)
        return (0.0 if p != p else p), r, len(pred), truth

    def f1(ds, share):
        pr = [score(d, "sim_full", share)[:2] for d in ds]
        p, r = np.mean([a for a, _ in pr]), np.mean([b for _, b in pr])
        return 2 * p * r / (p + r) if p + r else 0.0

    tune = [d for d in items if d["split"] == "tune"]
    share = max(shares, key=lambda s: f1(tune, s))
    rows = []
    for d in items:
        r = dict(qid=d["qid"], split=d["split"], n_true=len(d["used_positions"]),
                 true_source_rank_gt3=any(i >= 3 for i in d["used_positions"]))
        for name in CITE_METHODS:
            p, rc, size, _ = score(d, name, share)
            r[f"{name}_precision"], r[f"{name}_recall"], r[f"{name}_size"] = p, rc, size
        rows.append(r)
    c = pd.DataFrame(rows)
    test = c[c["split"] == "test"]
    n_normal = sum(d["scenario"] == "normal" for d in details)
    summary = {
        "share": share, "n_normal": n_normal, "n_grounded": len(c), "n_grounded_test": len(test),
        "fabricated_answers_still_cite_3_sources": n_normal - len(c),
        "share_true_source_outside_top3": float(c["true_source_rank_gt3"].mean()),
        "mean_true_sources": float(c["n_true"].mean()),
    }
    for name in CITE_METHODS:
        summary[name] = {split: {"precision": float(part[f"{name}_precision"].mean()),
                                 "recall": float(part[f"{name}_recall"].mean()),
                                 "mean_size": float(part[f"{name}_size"].mean())}
                         for split, part in (("all", c), ("test", test))}
    return c, summary

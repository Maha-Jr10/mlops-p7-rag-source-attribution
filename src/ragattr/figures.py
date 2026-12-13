"""All report figures, drawn from the CSV/JSON files in reports/results.

Style: Smartara palette (navy ink, teal for "supports", orange for alerts), one axis per chart,
thin marks, direct labels where they help, recessive grid.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

INK = "#0D1526"
MUTED = "#7C7E91"
GRID = "#E3E1DC"
TEAL = "#00A88C"
ORANGE = "#FF5C2E"
BLUE = "#1D4ED8"
PURPLE = "#7C3AED"
GOLD = "#C98A00"
PINK = "#DB2777"
METHOD_COLORS = {"loo": ORANGE, "monte_carlo": TEAL, "kernel_shap": BLUE, "tmc": PURPLE, "beta_shapley": GOLD,
                 "context_cite": PINK}
METHOD_NAMES = {"loo": "Leave One Out", "monte_carlo": "Monte Carlo", "kernel_shap": "KernelSHAP",
                "tmc": "TMC-Shapley", "beta_shapley": "Beta Shapley (16, 1)", "context_cite": "ContextCite"}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.titlecolor": INK, "legend.frameon": False,
    })


GROUPS = {"Subject's methods": ("loo", "monte_carlo", "kernel_shap"),
          "Added from the paper": ("tmc", "context_cite", "beta_shapley")}


def _plot_methods(ax, part, k):
    """Every method drawn the same way; Beta Shapley's line ends at its exact value (all 2^k coalitions)."""
    for methods in GROUPS.values():
        for m in methods:
            d = part[part["method"] == m].sort_values("calls")
            if m == "beta_shapley":
                d = pd.concat([d, part[part["method"] == "beta_exact"]])
            ax.plot(d["calls"], d["spearman"], marker="o", ms=3.5, lw=1.6, color=METHOD_COLORS[m])
    ax.axvline(2 ** k, color=MUTED, lw=0.8, ls="--")
    ax.plot([2 ** k], [1.0], marker="o", ms=6, color=INK, ls="none", zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1.06)


def _group_legends(fig_or_ax, anchors, **kw):
    from matplotlib.lines import Line2D
    for (title, methods), anchor in zip(GROUPS.items(), anchors):
        handles = [Line2D([], [], color=METHOD_COLORS[m], marker="o", ms=4, lw=1.8) for m in methods]
        leg = fig_or_ax.legend(handles, [METHOD_NAMES[m] for m in methods], title=title, fontsize=7.5,
                               title_fontsize=7.5, alignment="left", bbox_to_anchor=anchor, **kw)
        if hasattr(fig_or_ax, "add_artist"):
            fig_or_ax.add_artist(leg)
    return fig_or_ax


def fig_fidelity(summary: pd.DataFrame, out):
    """Figure 1: every approximation against exact Shapley, for k = 4, 6 and 8."""
    from matplotlib.lines import Line2D
    ks = sorted(summary["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(3.3 * len(ks), 3.0), sharey=True)
    for ax, k in zip(axes, ks):
        _plot_methods(ax, summary[summary["k"] == k], k)
        ax.text(2 ** k, 0.05, f" exact = {2 ** k} calls", color=MUTED, fontsize=8, rotation=90, va="bottom")
        ax.set_title(f"k = {k} passages")
        ax.set_xlabel("generator calls (log scale)")
    axes[0].set_ylabel("Spearman vs exact Shapley")
    ref = Line2D([], [], color=INK, marker="o", ms=6, ls="none")
    legs = []
    for (title, methods), x in zip(GROUPS.items(), (0.14, 0.40)):
        handles = [Line2D([], [], color=METHOD_COLORS[m], marker="o", ms=4, lw=1.8) for m in methods]
        legs.append(fig.legend(handles, [METHOD_NAMES[m] for m in methods], title=title, fontsize=7.5,
                               title_fontsize=7.5, loc="upper left", bbox_to_anchor=(x, -0.05), alignment="left"))
    legs.append(fig.legend([ref], ["Exact Shapley (reference)"], fontsize=7.5, loc="upper left",
                           bbox_to_anchor=(0.66, -0.085)))
    for leg in legs[:-1]:
        fig.add_artist(leg)
    fig.savefig(out)
    plt.close(fig)


def fig_paper_methods(summary: pd.DataFrame, out, k: int = 8):
    """All six approximations at one k (used on the slides)."""
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    _plot_methods(ax, summary[summary["k"] == k], k)
    ax.annotate("Exact Shapley (reference)", (2 ** k, 1.0), xytext=(-8, 0), textcoords="offset points",
                fontsize=8, color=INK, ha="right", va="center")
    ax.set_xlabel(f"generator calls (log scale), k = {k}")
    ax.set_ylabel("Spearman vs exact Shapley")
    _group_legends(ax, ((0.42, 0.02), (0.72, 0.02)), loc="lower left")
    fig.savefig(out)
    plt.close(fig)


def fig_synergy(summary: dict, out):
    """Synergy case: mean credit given to passage A (the link), passage B (holds the final value), distractors."""
    _style()
    names = ["exact", "monte_carlo", "tmc", "kernel_shap", "context_cite", "beta_shapley", "loo"]
    labels = ["Exact Shapley", "Monte Carlo (2)", "TMC (2)", "KernelSHAP (8)", "ContextCite (8)",
              "Beta Shapley (16, 1)", "Leave One Out"]
    M = summary["methods"]
    a = [M[n]["mean_phi_a"] for n in names]
    b = [M[n]["mean_phi_b"] for n in names]
    d = [M[n]["mean_phi_distractors"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(names))
    ax.barh(y - 0.26, a, height=0.24, color=INK, label="A: links the question to B")
    ax.barh(y, b, height=0.24, color=TEAL, label="B: holds the final value")
    ax.barh(y + 0.26, d, height=0.24, color=MUTED, label="two distractors")
    for i, n in enumerate(names):
        ax.text(max(a[i], b[i], d[i]) + 0.01, i, f"balance {M[n]['balance']:.2f}", va="center", fontsize=7.5,
                color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("mean attribution (token F1 to the reference answer)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.18), fontsize=7.5, ncol=3)
    fig.savefig(out)
    plt.close(fig)


def fig_signal_distribution(df: pd.DataFrame, threshold: float, out):
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    order = ["normal", "removed_key", "misleading", "no_doc", "out_of_scope"]
    for j, sc in enumerate(order):
        d = df[df["scenario"] == sc]
        rng = np.random.default_rng(j)
        y = j + rng.uniform(-0.18, 0.18, len(d))
        ax.scatter(d.loc[~d["fabricated"], "exact_total"], y[~d["fabricated"].values], s=16, color=TEAL,
                   edgecolor="white", linewidth=0.5, label="grounded answer" if j == 0 else None, zorder=3)
        ax.scatter(d.loc[d["fabricated"], "exact_total"], y[d["fabricated"].values], s=16, color=ORANGE,
                   edgecolor="white", linewidth=0.5, label="invented content" if j == 0 else None, zorder=3)
    ax.axvline(threshold, color=INK, lw=1.0)
    ax.text(threshold, len(order) - 0.62, f"  alert below {threshold:.2f}", color=INK, fontsize=8)
    ax.set_yticks(range(len(order)), [s.replace("_", " ") for s in order])
    ax.set_xlabel("total contribution of the passages  v(N) - v(empty)")
    ax.set_xlim(-0.03, 1.0)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.16), fontsize=8, ncol=2)
    fig.savefig(out)
    plt.close(fig)


def fig_threshold_curve(curves: dict, chosen: float, out):
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    c = pd.DataFrame(curves)
    ax.plot(c["threshold"], c["fp_rate"], color=MUTED, lw=1.8, label="false positive rate")
    ax.plot(c["threshold"], c["fn_rate"], color=ORANGE, lw=1.8, label="false negative rate")
    ax.plot(c["threshold"], c["f1"], color=TEAL, lw=1.8, label="F1")
    ax.axvline(chosen, color=INK, lw=0.9, ls="--")
    ax.set_xlabel("alert threshold on v(N) - v(empty)  (tune split)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.2), ncol=3)
    fig.savefig(out)
    plt.close(fig)


def fig_citations(summary: dict, out):
    names = ["citations_top3", "sim_full", "monte_carlo", "tmc", "kernel_shap", "context_cite", "beta_shapley", "loo"]
    labels = ["Cited (top 3 by rank)", "Exact Shapley", "Monte Carlo (8 perm.)", "TMC-Shapley (8 perm.)",
              "KernelSHAP (32)", "ContextCite (32)", "Beta Shapley (2 per page)", "Leave One Out"]
    names, labels = zip(*[(n, lab) for n, lab in zip(names, labels) if n in summary])
    prec = [summary[n]["all"]["precision"] for n in names]
    rec = [summary[n]["all"]["recall"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(names) + 0.8))
    y = np.arange(len(names))
    ax.barh(y - 0.19, prec, height=0.34, color=INK, label="precision")
    ax.barh(y + 0.19, rec, height=0.34, color=TEAL, label="recall")
    for i, (p, r) in enumerate(zip(prec, rec)):
        ax.text(p + 0.01, i - 0.19, f"{p:.2f}", va="center", fontsize=8, color=INK)
        ax.text(r + 0.01, i + 0.19, f"{r:.2f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("against the passages the answer was really built from")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.14), fontsize=8, ncol=2)
    fig.savefig(out)
    plt.close(fig)


def fig_example(detail: dict, out):
    """Waterfall for one question: from v(empty) to v(N), one step per passage."""
    phi = np.array(detail["phi_sim_full"])
    ids = [p["id"] for p in detail["passages"]]
    order = np.argsort(-np.abs(phi))
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    start = 1.0 - phi.sum()
    x = start
    for j, i in enumerate(order):
        color = TEAL if phi[i] >= 0 else ORANGE
        ax.barh(j, phi[i], left=x, height=0.6, color=color)
        ax.text(max(x, x + phi[i]) + 0.01, j, f"{phi[i]:+.3f}", va="center", fontsize=8, color=INK)
        x += phi[i]
    ax.axvline(start, color=MUTED, lw=0.8, ls=":")
    ax.set_yticks(range(len(order)), [ids[i] + (" (cited)" if i < 3 else "") for i in order])
    ax.invert_yaxis()
    ax.set_xlabel("v(S): similarity of the answer from S to the final answer")
    ax.set_xlim(0, 1.15)
    ax.grid(axis="y", visible=False)
    fig.savefig(out)
    plt.close(fig)


def make_all():
    _style()
    R, F = config.RESULTS, config.FIGURES
    F.mkdir(parents=True, exist_ok=True)
    fid = pd.read_csv(R / "fidelity_summary.csv")
    fig_fidelity(fid, F / "fig1_fidelity.png")
    if "tmc" in set(fid["method"]):
        fig_paper_methods(fid, F / "fig7_paper_methods.png")
    det = pd.read_csv(R / "detection.csv")
    summ = json.loads((R / "detection_summary.json").read_text())
    fig_signal_distribution(det, summ["exact_total"]["threshold"], F / "fig2_signal_by_scenario.png")
    curves = json.loads((R / "threshold_curve.json").read_text())
    fig_threshold_curve(curves, summ["exact_total"]["threshold"], F / "fig3_threshold_curve.png")
    cit = json.loads((R / "citations_summary.json").read_text())
    fig_citations(cit, F / "fig4_citations.png")
    details = json.loads((R / "attributions.json").read_text())
    ex = next(d for d in details if d["qid"] == "Q06" and d["scenario"] == "normal")
    fig_example(ex, F / "fig5_example_waterfall.png")


if __name__ == "__main__":
    make_all()


def fig_synergy_strict(summary: dict, out):
    """Synergy case, the 14 true synergies: balance between A and B with word overlap vs correctness."""
    _style()
    names = ["exact", "monte_carlo", "tmc", "kernel_shap", "context_cite", "beta_shapley", "loo"]
    labels = ["Exact Shapley", "Monte Carlo (2)", "TMC (2)", "KernelSHAP (8)", "ContextCite (8)",
              "Beta Shapley (16, 1)", "Leave One Out"]
    bal = summary["strict_synergy"]["balance"]
    f1 = [bal["f1_ref"][n] for n in names]
    km = [bal["key_match"][n] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    y = np.arange(len(names))
    ax.barh(y - 0.17, f1, height=0.32, color=MUTED, label="word overlap (F1)")
    ax.barh(y + 0.17, km, height=0.32, color=TEAL, label="correctness (right value or not)")
    for i in range(len(names)):
        ax.text(f1[i] + 0.01, i - 0.17, f"{f1[i]:.2f}", va="center", fontsize=7.5, color=MUTED)
        ax.text(km[i] + 0.01, i + 0.17, f"{km[i]:.2f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"balance between A and B (1 = equal split), {summary['strict_synergy']['n']} true synergies")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.16), fontsize=7.5, ncol=2)
    fig.savefig(out)
    plt.close(fig)


def fig_probability(prod: dict, calib: dict, selfs: dict, out):
    """The alert without a reference answer: share of unsupported replies caught and false alarms, four setups."""
    _style()
    a_sim, a_lp = prod["alert"]["total_sim"]["test"], prod["alert"]["total_logprob"]["test"]
    rows = [("Lab generator\nsimilarity", 1 - a_sim["fn_rate"], a_sim["fp_rate"]),
            ("Lab generator\nprobability (Qwen)", 1 - a_lp["fn_rate"], a_lp["fp_rate"]),
            ("Groq LLM\nword overlap", calib["test"]["caught_not_backed"], calib["test"]["false_alarm_on_backed"]),
            ("Qwen writes and scores\nprobability", selfs["total_logprob"]["test"]["caught_not_backed"],
             selfs["total_logprob"]["test"]["false_alarm_on_backed"])]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(rows))
    caught = [r[1] for r in rows]
    fa = [r[2] for r in rows]
    ax.bar(x - 0.19, caught, width=0.36, color=TEAL, label="unsupported replies caught")
    ax.bar(x + 0.19, fa, width=0.36, color=ORANGE, label="false alarms on supported replies")
    for i in range(len(rows)):
        ax.text(i - 0.19, caught[i] + 0.02, f"{caught[i]:.0%}", ha="center", fontsize=7.5, color=INK)
        ax.text(i + 0.19, fa[i] + 0.02, f"{fa[i]:.0%}", ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [r[0] for r in rows], fontsize=7.8)
    ax.set_ylim(0, 1.12)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.16), fontsize=7.5, ncol=2)
    fig.savefig(out)
    plt.close(fig)

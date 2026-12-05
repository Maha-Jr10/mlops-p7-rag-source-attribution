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
METHOD_COLORS = {"loo": ORANGE, "monte_carlo": TEAL, "kernel_shap": BLUE}
METHOD_NAMES = {"loo": "Leave One Out", "monte_carlo": "Monte Carlo", "kernel_shap": "KernelSHAP"}


def _style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
        "axes.titleweight": "bold", "axes.titlesize": 10.5, "axes.titlecolor": INK, "legend.frameon": False,
    })


def fig_fidelity(summary: pd.DataFrame, out):
    ks = sorted(summary["k"].unique())
    fig, axes = plt.subplots(1, len(ks), figsize=(3.3 * len(ks), 3.0), sharey=True)
    for ax, k in zip(axes, ks):
        part = summary[summary["k"] == k]
        for m in ("loo", "monte_carlo", "kernel_shap"):
            d = part[part["method"] == m].sort_values("calls")
            ax.plot(d["calls"], d["spearman"], marker="o", ms=4, lw=1.8, color=METHOD_COLORS[m], label=METHOD_NAMES[m])
        ax.axvline(2 ** k, color=MUTED, lw=0.8, ls="--")
        ax.text(2 ** k, 0.05, f" exact = {2 ** k} calls", color=MUTED, fontsize=8, rotation=90, va="bottom")
        ax.set_xscale("log", base=2)
        ax.set_title(f"k = {k} passages")
        ax.set_xlabel("generator calls (log scale)")
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Spearman vs exact Shapley")
    axes[-1].legend(loc="lower right", fontsize=8)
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
    names = ["citations_top3", "sim_full", "monte_carlo", "kernel_shap", "loo"]
    labels = ["Cited (top 3 by rank)", "Exact Shapley", "Monte Carlo (8 perm.)", "KernelSHAP (32)", "Leave One Out"]
    prec = [summary[n]["all"]["precision"] for n in names]
    rec = [summary[n]["all"]["recall"] for n in names]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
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

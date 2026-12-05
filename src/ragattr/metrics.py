"""Comparison metrics between an approximate attribution and the exact Shapley values."""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr


def rank_corr(exact: np.ndarray, approx: np.ndarray) -> tuple[float, float]:
    """Spearman and Kendall. NaN when the exact values are all equal (nothing to rank)."""
    # Round first: passages that never matter have phi = 0 up to float noise, and ranking that
    # noise would punish an approximation for nothing.
    exact, approx = np.round(exact, 6), np.round(approx, 6)
    if np.ptp(exact) == 0 or np.ptp(approx) == 0:
        return float("nan"), float("nan")
    return float(spearmanr(exact, approx).statistic), float(kendalltau(exact, approx).statistic)


def top1_agree(exact: np.ndarray, approx: np.ndarray, tol: float = 1e-9) -> float:
    """1 if the approximation's top passage is one of the exact top passages (ties allowed)."""
    best = set(np.flatnonzero(exact >= exact.max() - tol))
    return float(int(np.argmax(approx)) in best)


def set_prf(pred: set, truth: set) -> tuple[float, float]:
    """Precision and recall of a predicted set of sources against the true sources."""
    prec = len(pred & truth) / len(pred) if pred else float("nan")
    rec = len(pred & truth) / len(truth) if truth else float("nan")
    return prec, rec

"""Hallucination alert built on the attribution scores.

Idea: if the answer really comes from the retrieved passages, removing them changes it, so at
least one passage has a large Shapley value. If NO passage carries the answer (the generator
made it up), every phi is close to 0. With the reference free utility v(S) = sim(answer(S),
answer(N)) this reads directly: the answer written with all passages is the same as the one
written with none.

Signals compared
  max_phi   the largest contribution of a single passage
  total     v(N) - v(empty), the contribution of all passages together (= sum of phi)
Second check, independent of the first
  stale     the passage that contributes most is marked outdated in the corpus metadata
"""
from __future__ import annotations

import numpy as np


def signals(phi: np.ndarray, v_empty: float, v_full: float, passages) -> dict:
    top = int(np.argmax(phi)) if len(phi) else -1
    return {
        "max_phi": float(phi.max()) if len(phi) else 0.0,
        "total": float(v_full - v_empty),
        "top_passage": passages[top].id if top >= 0 else None,
        "stale": bool(top >= 0 and phi[top] > 0 and passages[top].outdated),
    }


def alert_metrics(scores, unsupported, threshold: float) -> dict:
    """Alert when score < threshold. Positive class = unsupported answer."""
    s = np.asarray(scores, float)
    y = np.asarray(unsupported, bool)
    alert = s < threshold
    tp, fp = int((alert & y).sum()), int((alert & ~y).sum())
    fn, tn = int((~alert & y).sum()), int((~alert & ~y).sum())
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "fp_rate": fp / max(fp + tn, 1), "fn_rate": fn / max(fn + tp, 1),
        "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def choose_threshold(scores, unsupported) -> float:
    """Threshold with the best F1 on the tuning split (ties: the smallest one, fewer alerts)."""
    s = np.unique(np.asarray(scores, float))
    cands = np.concatenate([[s.min() - 1e-6], (s[:-1] + s[1:]) / 2, [s.max() + 1e-6]])
    best = max(cands, key=lambda t: (round(alert_metrics(scores, unsupported, t)["f1"], 9), -t))
    return float(best)


def threshold_curve(scores, unsupported, n: int = 101) -> list[dict]:
    s = np.asarray(scores, float)
    grid = np.linspace(min(s.min(), 0) - 1e-6, max(s.max(), 1) + 1e-6, n)
    return [alert_metrics(scores, unsupported, t) for t in grid]

"""ContextCite (Cohen-Wang et al. 2024), adapted to our utility v(S).

1. Draw `budget` random ablations: each passage is kept with probability 1/2.
2. Score each ablated context with v (ContextCite uses the log-probability of the original answer;
   here v is the same utility as the other methods, so the comparison is fair).
3. Fit a sparse linear surrogate v(S) ~ w0 + sum_i w_i [i in S] with the Lasso.
The weights w_i are the attributions. Close to KernelSHAP, but with no Shapley kernel weights and no
efficiency constraint.
"""
from __future__ import annotations

import numpy as np


def _lasso(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 500) -> np.ndarray:
    """Coordinate descent Lasso with an unpenalised intercept (columns are 0/1 masks)."""
    Xc, yc = X - X.mean(0), y - y.mean()
    w = np.zeros(X.shape[1])
    norms = (Xc ** 2).sum(0)
    m = len(y)
    for _ in range(iters):
        w_old = w.copy()
        for j in range(X.shape[1]):
            if norms[j] == 0:
                w[j] = 0.0
                continue
            r = yc - Xc @ w + Xc[:, j] * w[j]
            rho = Xc[:, j] @ r
            w[j] = np.sign(rho) * max(abs(rho) - lam * m, 0.0) / norms[j]
        if np.max(np.abs(w - w_old)) < 1e-9:
            break
    return w


def context_cite(v, n: int, budget: int, rng: np.random.Generator, lam: float = 0.001) -> np.ndarray:
    masks: dict[tuple[int, ...], None] = {}
    guard = 0
    while len(masks) < min(budget, 2 ** n) and guard < 50 * budget:
        guard += 1
        keep = rng.random(n) < 0.5
        masks[tuple(int(i) for i in np.flatnonzero(keep))] = None
    rows = list(masks)
    X = np.zeros((len(rows), n))
    for r, S in enumerate(rows):
        X[r, list(S)] = 1.0
    y = np.array([v(S) for S in rows])
    return _lasso(X, y, lam)

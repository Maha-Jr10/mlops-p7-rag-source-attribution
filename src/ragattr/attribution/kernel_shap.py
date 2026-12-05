"""KernelSHAP for passages (Lundberg and Lee 2017), written for a set function v.

Shapley values are the solution of a weighted linear regression
    v(S) - v(empty) ~ sum_{i in S} phi_i,    weight(S) = (n-1) / (C(n,|S|) |S| (n-|S|))
under the constraint sum phi = v(N) - v(empty).
With the full set of 2^n - 2 coalitions and exact weights the solution IS the exact Shapley value
(tested). With a budget, coalitions are sampled with probability proportional to the kernel
(by size, then uniformly), paired with their complement, and weighted by how often they were drawn.
`budget` counts distinct coalitions including the empty and the full one.
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np


def _kernel_weight(n: int, s: int) -> float:
    return (n - 1) / (comb(n, s) * s * (n - s))


def _solve(n: int, rows: list[tuple[int, ...]], weights: np.ndarray, y: np.ndarray, delta: float) -> np.ndarray:
    Z = np.zeros((len(rows), n))
    for r, S in enumerate(rows):
        Z[r, list(S)] = 1.0
    # Eliminate the last player with the efficiency constraint, then plain weighted least squares.
    A = Z[:, :-1] - Z[:, [-1]]
    b = y - Z[:, -1] * delta
    sw = np.sqrt(weights)
    sol, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
    return np.append(sol, delta - sol.sum())


def kernel_shap(v, n: int, budget: int, rng: np.random.Generator) -> np.ndarray:
    v0, vN = v(()), v(tuple(range(n)))
    delta = vN - v0
    total_inner = 2 ** n - 2
    if budget - 2 >= total_inner:  # enough budget: enumerate everything, exact weights
        rows = [S for s in range(1, n) for S in combinations(range(n), s)]
        w = np.array([_kernel_weight(n, len(S)) for S in rows])
    else:
        sizes = np.arange(1, n)
        p = np.array([(n - 1) / (s * (n - s)) for s in sizes])
        p /= p.sum()
        counts: dict[tuple[int, ...], int] = {}
        target = max(budget - 2, 2)
        guard = 0
        while len(counts) < target and guard < 50 * target:
            guard += 1
            s = int(rng.choice(sizes, p=p))
            S = tuple(sorted(rng.choice(n, size=s, replace=False).tolist()))
            Sc = tuple(i for i in range(n) if i not in S)
            for T in (S, Sc):  # paired sampling
                if len(counts) < target or T in counts:
                    counts[T] = counts.get(T, 0) + 1
        rows = list(counts)
        w = np.array([counts[S] for S in rows], dtype=float)
    y = np.array([v(S) - v0 for S in rows])
    return _solve(n, rows, w, y, delta)

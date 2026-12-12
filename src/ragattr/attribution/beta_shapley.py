"""Beta Shapley (Kwon and Zou 2022): a semivalue that weights coalition sizes with a Beta law.

Shapley averages the marginal gain of a passage over coalition sizes j = 0..n-1 with equal weight 1/n.
Beta(alpha, beta) Shapley uses the beta-binomial weights
    p_j = C(n-1, j) B(j + beta, n - 1 - j + alpha) / B(alpha, beta)
so Beta(16, 1) puts most of the weight on SMALL coalitions, where a passage's effect is clearest.
Beta(1, 1) gives back Shapley. Beta Shapley gives up the efficiency axiom: the values no longer sum
to v(N) - v(empty).
"""
from __future__ import annotations

from itertools import combinations
from math import comb

import numpy as np
from scipy.special import betaln


def size_weights(n: int, alpha: float, beta: float) -> np.ndarray:
    j = np.arange(n)
    log_binom = np.array([np.log(comb(n - 1, int(x))) for x in j])
    logw = log_binom + betaln(j + beta, n - 1 - j + alpha) - betaln(alpha, beta)
    w = np.exp(logw)
    return w / w.sum()


def beta_shapley_exact(v, n: int, alpha: float = 16, beta: float = 1) -> np.ndarray:
    """Enumerates all 2^n coalitions (reference value of the Beta semivalue)."""
    p = size_weights(n, alpha, beta)
    values = {S: v(S) for s in range(n + 1) for S in combinations(range(n), s)}
    phi = np.zeros(n)
    for i in range(n):
        others = [x for x in range(n) if x != i]
        for j in range(n):
            subsets = list(combinations(others, j))
            gain = np.mean([values[tuple(sorted(S + (i,)))] - values[S] for S in subsets])
            phi[i] += p[j] * gain
    return phi


def beta_shapley(v, n: int, samples: int, rng: np.random.Generator, alpha: float = 16, beta: float = 1) -> np.ndarray:
    """Sampled estimate: for each passage, `samples` draws of a size j ~ p_j and a random S of that size."""
    p = size_weights(n, alpha, beta)
    phi = np.zeros(n)
    for i in range(n):
        others = np.array([x for x in range(n) if x != i])
        for _ in range(samples):
            j = int(rng.choice(n, p=p))
            S = tuple(sorted(rng.choice(others, size=j, replace=False).tolist())) if j else ()
            phi[i] += v(tuple(sorted(S + (i,)))) - v(S)
    return phi / samples

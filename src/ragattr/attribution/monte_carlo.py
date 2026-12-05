"""Monte Carlo Shapley (permutation sampling, Castro et al. 2009).

For each random order of the passages, add them one by one and record each marginal gain.
The average over permutations is an unbiased estimate of phi. Every permutation sums exactly to
v(N) - v(empty), so efficiency holds for any number of permutations. At most n * M + 1 calls,
fewer in practice because coalitions repeat (the cache counts each distinct one once).
Antithetic pairs (an order and its reverse) reduce the variance at no extra cost in theory.
"""
from __future__ import annotations

import numpy as np


def monte_carlo_shapley(v, n: int, permutations: int, rng: np.random.Generator,
                        antithetic: bool = True) -> np.ndarray:
    phi = np.zeros(n)
    orders = []
    while len(orders) < permutations:
        p = rng.permutation(n)
        orders.append(p)
        if antithetic and len(orders) < permutations:
            orders.append(p[::-1])
    for order in orders:
        coalition: list[int] = []
        prev = v(())
        for i in order:
            coalition.append(int(i))
            cur = v(tuple(coalition))
            phi[i] += cur - prev
            prev = cur
    return phi / len(orders)

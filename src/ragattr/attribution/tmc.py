"""Truncated Monte Carlo Shapley (TMC-Shapley, Ghorbani and Zou 2019).

Same permutation sampling as `monte_carlo.py`, with one shortcut: inside a permutation, once the
coalition already scores within `tolerance` of the full set (|v(N) - v(S)| <= tolerance * |v(N) - v(empty)|),
the remaining passages are given a marginal gain of 0 without calling the generator.
In a RAG this happens as soon as the passage that carries the answer has joined, so later passages
cost nothing. The price is a small bias against passages that tend to arrive late.
"""
from __future__ import annotations

import numpy as np


def tmc_shapley(v, n: int, permutations: int, rng: np.random.Generator, tolerance: float = 0.05,
                antithetic: bool = True) -> np.ndarray:
    v0, vN = v(()), v(tuple(range(n)))
    gap = abs(vN - v0)
    phi = np.zeros(n)
    orders = []
    while len(orders) < permutations:
        p = rng.permutation(n)
        orders.append(p)
        if antithetic and len(orders) < permutations:
            orders.append(p[::-1])
    for order in orders:
        coalition: list[int] = []
        prev = v0
        for i in order:
            if abs(vN - prev) <= tolerance * gap:
                break  # truncation: the rest of this permutation adds (almost) nothing
            coalition.append(int(i))
            cur = v(tuple(coalition))
            phi[i] += cur - prev
            prev = cur
    return phi / len(orders)

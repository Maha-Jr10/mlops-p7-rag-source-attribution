"""Exact Shapley values by enumerating all 2^n coalitions.

phi_i = sum over S not containing i of |S|! (n-|S|-1)! / n! * (v(S + i) - v(S))
Cost: 2^n generator calls (256 for n = 8). Used as the reference for the approximations.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np


def exact_shapley(v, n: int) -> np.ndarray:
    values = {}
    for size in range(n + 1):
        for S in combinations(range(n), size):
            values[S] = v(S)
    weights = [factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)]
    phi = np.zeros(n)
    for S, vs in values.items():
        for i in range(n):
            if i in S:
                continue
            Si = tuple(sorted(S + (i,)))
            phi[i] += weights[len(S)] * (values[Si] - vs)
    return phi

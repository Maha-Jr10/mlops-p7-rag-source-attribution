"""Shapley interaction index between two passages (Grabisch and Roubens 1999).

I_ij = sum over S without i and j of |S|! (n - |S| - 2)! / (n - 1)! * (v(S+i+j) - v(S+i) - v(S+j) + v(S))

It answers the question Shapley values cannot: do passages i and j work TOGETHER?
  I_ij > 0   synergy: together they add more than the sum of what each adds alone (a two-step answer)
  I_ij < 0   redundancy: they carry the same fact, either one is enough
  I_ij = 0   they act independently
Exact cost: the same 2^n coalitions as exact Shapley, so with a cache it is free once Shapley is done.
"""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np


def interaction_matrix(v, n: int) -> np.ndarray:
    values = {S: v(S) for s in range(n + 1) for S in combinations(range(n), s)}
    w = [factorial(s) * factorial(n - s - 2) / factorial(n - 1) for s in range(n - 1)]
    out = np.zeros((n, n))
    for i, j in combinations(range(n), 2):
        others = [x for x in range(n) if x not in (i, j)]
        tot = 0.0
        for s in range(len(others) + 1):
            for S in combinations(others, s):
                Si, Sj = tuple(sorted(S + (i,))), tuple(sorted(S + (j,)))
                Sij = tuple(sorted(S + (i, j)))
                tot += w[s] * (values[Sij] - values[Si] - values[Sj] + values[S])
        out[i, j] = out[j, i] = tot
    return out

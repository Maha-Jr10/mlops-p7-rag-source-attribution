"""Leave One Out: phi_i = v(N) - v(N without i). n + 1 calls.

Cheap, but blind to redundancy: if two passages carry the same fact, removing either one
changes nothing, so both get about 0 even though together they carry the whole answer.
"""
from __future__ import annotations

import numpy as np


def leave_one_out(v, n: int) -> np.ndarray:
    full = tuple(range(n))
    v_full = v(full)
    return np.array([v_full - v(tuple(j for j in full if j != i)) for i in range(n)])

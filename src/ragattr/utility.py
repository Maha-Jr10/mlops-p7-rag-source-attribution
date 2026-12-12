"""Utility functions v(S): how good is the answer generated from the subset S of passages.

sim_ref   cosine(answer(S), reference answer)          needs a reference, used for evaluation
f1_ref    token F1(answer(S), reference answer)        second reference based utility (robustness)
sim_full  cosine(answer(S), answer(all k passages))    reference free: "how much of the final
          answer does S already reproduce". This is the one usable in production and in the demo.
f1_full   token F1(answer(S), answer(all k passages))  reference free, used with the real LLM: an
          embedding rates "I have no info on Blueprint" close to a real answer about Blueprint
          (same topic), the shared content words do not.
key_match 1 if the answer states the expected final value (a regex), else 0: correctness, used in
          the synergy case, where word overlap favours the passage whose words appear in the answer.
"""
from __future__ import annotations

import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an the and or of to in on for with is are be it its this that you your we our i "
    "do does can by from as at not no yes".split()
)


def tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def token_f1(pred: str, ref: str) -> float:
    p, r = tokens(pred), tokens(ref)
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def cosine(embedder, a: str, b: str) -> float:
    va, vb = embedder.encode([a, b])
    return float(va @ vb)


UTILITIES = ("sim_ref", "f1_ref", "sim_full", "f1_full", "key_match")

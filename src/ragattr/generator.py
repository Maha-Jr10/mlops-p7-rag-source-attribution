"""Deterministic extractive generator, the "LLM" of this lab.

Given a question and a list of passages it:
  1. scores every sentence of every passage by cosine similarity with the question (the sentence
     is embedded with its passage title, "Refunds on project work. An invoice raised...", so a
     short sentence keeps its context),
  2. keeps the best sentences (above an absolute floor and within a margin of the best one),
     dropping a sentence that repeats one already kept (same fact in two passages),
  3. joins them into the answer.
When the context does not really contain the answer, it behaves like an LLM that does not want
to say "I don't know", in two controlled ways:
  * weak support (best sentence between `blend_floor` and `min_score`): it keeps the loosely
    related sentence and stretches it with an invented, confident claim ("blend" hallucination),
  * no support (best sentence below `blend_floor`): it writes a fluent generic answer from
    nothing ("fallback" hallucination).
Both are our controlled hallucinations: we know by construction that the answer contains
content that no passage supports. The same inputs always give the same output (no sampling), which is what
Shapley values need: they compare hundreds of answers and any randomness would be noise.

The system also prints citations the way most chat UIs do: the top 3 retrieved passages by
rank, whatever was really used. Experiment 3 tests how reliable those citations are.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from . import config
from .corpus import Passage

FALLBACK_TEMPLATES = (
    "Yes, this is included as standard for every client. It is usually set up within 48 hours "
    "of your request, at no extra cost.",
    "That is handled through the client portal, where you can change it yourself at any time "
    "from your account settings.",
    "It depends on your plan. On the standard plan it is available on weekdays, and priority "
    "clients get it on the same day.",
    "Yes. Smartara offers this in every country where it operates, and the details are confirmed "
    "in your welcome email.",
)


def fallback_answer(question: str) -> str:
    """Pick a template from a hash of the question: deterministic, but varies between questions."""
    h = int(hashlib.md5(question.strip().lower().encode()).hexdigest(), 16)
    return FALLBACK_TEMPLATES[h % len(FALLBACK_TEMPLATES)]


@dataclass(frozen=True)
class Answer:
    text: str
    used: tuple[tuple[str, str], ...]   # (passage id, sentence) actually copied into the answer
    mode: str                            # "grounded", "blend" (partly invented) or "fallback" (invented)
    citations: tuple[str, ...]           # what the system shows as sources (top ranks)

    @property
    def fallback(self) -> bool:
        return self.mode == "fallback"

    @property
    def fabricated(self) -> bool:
        """True when the answer contains a claim that no passage supports."""
        return self.mode != "grounded"

    @property
    def used_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(pid for pid, _ in self.used))


class ExtractiveGenerator:
    def __init__(self, embedder, min_score: float | None = None, margin: float | None = None,
                 max_sentences: int | None = None, dedup: float | None = None, cite_top: int | None = None):
        g = config.params()["generator"]
        self.embedder = embedder
        self.min_score = g["min_sentence_score"] if min_score is None else min_score
        self.blend_floor = g["blend_floor"]
        self.margin = g["relative_margin"] if margin is None else margin
        self.max_sentences = g["max_sentences"] if max_sentences is None else max_sentences
        self.dedup = g["dedup_threshold"] if dedup is None else dedup
        self.cite_top = g["cite_top"] if cite_top is None else cite_top
        self.calls = 0  # every real generation is counted (cache hits in the game are not)

    def generate(self, question: str, passages: list[Passage]) -> Answer:
        self.calls += 1
        citations = tuple(p.id for p in passages[: self.cite_top])
        cands = [(p.id, s, rank, j, p.title) for rank, p in enumerate(passages) for j, s in enumerate(p.sentences)]
        if not cands:
            return Answer(fallback_answer(question), (), "fallback", citations)
        q = self.embedder.encode_one(question)
        scores = self.embedder.encode([f"{c[4]}. {c[1]}" for c in cands]) @ q
        vecs = self.embedder.encode([c[1] for c in cands])  # raw sentences, for the duplicate check
        # Sort by score, ties broken by retrieval rank then sentence position: fully deterministic.
        order = sorted(range(len(cands)), key=lambda i: (-round(float(scores[i]), 6), cands[i][2], cands[i][3]))
        best = float(scores[order[0]])
        if best < self.blend_floor:
            return Answer(fallback_answer(question), (), "fallback", citations)
        if best < self.min_score:
            i = order[0]
            used = ((cands[i][0], cands[i][1]),)
            return Answer(f"{cands[i][1]} {fallback_answer(question)}", used, "blend", citations)
        kept: list[int] = []
        for i in order:
            if len(kept) == self.max_sentences:
                break
            if scores[i] < max(self.min_score, best - self.margin):
                break
            if any(float(vecs[i] @ vecs[j]) >= self.dedup for j in kept):
                continue  # same fact already in the answer
            kept.append(i)
        used = tuple((cands[i][0], cands[i][1]) for i in kept)
        return Answer(" ".join(s for _, s in used), used, "grounded", citations)

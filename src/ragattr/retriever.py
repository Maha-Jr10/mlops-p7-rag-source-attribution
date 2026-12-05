"""Dense retriever: cosine similarity between the question and "title. text" of each passage.

With 74 passages an exact search over a numpy matrix is instant, so no vector database is
needed (the earlier TP used Chroma; the ranking would be identical, see the report).
"""
from __future__ import annotations

import numpy as np

from .corpus import Passage


class Retriever:
    def __init__(self, passages: list[Passage], embedder):
        self.passages = passages
        self.embedder = embedder
        self.matrix = embedder.encode([f"{p.title}. {p.text}" for p in passages])
        self.by_id = {p.id: p for p in passages}

    def scores(self, question: str) -> np.ndarray:
        return self.matrix @ self.embedder.encode_one(question)

    def retrieve(self, question: str, k: int, exclude: set[str] | None = None,
                 exclude_topics: set[str] | None = None) -> list[tuple[Passage, float]]:
        """Top k passages by cosine. `exclude` and `exclude_topics` are used to build the broken scenarios."""
        s = self.scores(question)
        order = np.argsort(-s, kind="stable")
        out = []
        for i in order:
            p = self.passages[i]
            if exclude and p.id in exclude:
                continue
            if exclude_topics and p.topic in exclude_topics:
                continue
            out.append((p, float(s[i])))
            if len(out) == k:
                break
        return out

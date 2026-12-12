"""The cooperative game behind source attribution.

Players are the k retrieved passages. A coalition S (a tuple of passage positions) is worth
v(S) = utility(generate(question, passages in S)). Every coalition is generated once and cached;
`CountingView` lets each attribution method count the distinct coalitions it asked for, which
is the "number of generator calls" compared in experiment 1.
"""
from __future__ import annotations

import re

from .corpus import Passage
from .generator import Answer, ExtractiveGenerator
from .utility import cosine, token_f1


class AnswerGame:
    def __init__(self, question: str, passages: list[Passage], generator: ExtractiveGenerator,
                 utility: str = "sim_ref", reference: str | None = None, key: str | None = None):
        if utility in ("sim_ref", "f1_ref") and not reference:
            raise ValueError(f"utility {utility} needs a reference answer")
        if utility == "key_match" and not key:
            raise ValueError("utility key_match needs a key (regex of the expected final value)")
        self.key = key
        self.question = question
        self.passages = list(passages)
        self.n = len(passages)
        self.gen = generator
        self.utility = utility
        self.reference = reference
        self._answers: dict[tuple[int, ...], Answer] = {}
        self._values: dict[tuple[int, ...], float] = {}
        self.full = tuple(range(self.n))

    def answer(self, coalition) -> Answer:
        key = tuple(sorted(coalition))
        if key not in self._answers:
            self._answers[key] = self.gen.generate(self.question, [self.passages[i] for i in key])
        return self._answers[key]

    def value(self, coalition) -> float:
        key = tuple(sorted(coalition))
        if key not in self._values:
            text = self.answer(key).text
            if self.utility == "sim_ref":
                v = cosine(self.gen.embedder, text, self.reference)
            elif self.utility == "f1_ref":
                v = token_f1(text, self.reference)
            elif self.utility == "sim_full":
                v = cosine(self.gen.embedder, text, self.answer(self.full).text)
            elif self.utility == "f1_full":
                v = token_f1(text, self.answer(self.full).text)
            elif self.utility == "key_match":   # correctness: does the answer state the expected value?
                v = 1.0 if re.search(self.key, text, re.I) else 0.0
            else:
                raise ValueError(self.utility)
            self._values[key] = v
        return self._values[key]

    def view(self) -> CountingView:
        return CountingView(self)

    def with_utility(self, utility: str) -> AnswerGame:
        """Same question and passages, another utility. Generated answers are shared, not redone."""
        g = AnswerGame(self.question, self.passages, self.gen, utility, self.reference, self.key)
        g._answers = self._answers
        return g


class CountingView:
    """Same game, but remembers which distinct coalitions were requested (= generator calls)."""

    def __init__(self, game):
        self.game = game
        self.n = game.n
        self.seen: set[tuple[int, ...]] = set()

    def __call__(self, coalition) -> float:
        key = tuple(sorted(coalition))
        self.seen.add(key)
        return self.game.value(key)

    @property
    def calls(self) -> int:
        return len(self.seen)


class TableGame:
    """A game given by an explicit function, used by the unit tests."""

    def __init__(self, n: int, fn):
        self.n = n
        self.fn = fn

    def value(self, coalition) -> float:
        return float(self.fn(frozenset(coalition)))

    def view(self) -> CountingView:
        return CountingView(self)

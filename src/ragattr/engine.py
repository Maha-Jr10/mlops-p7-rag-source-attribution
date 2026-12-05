"""Wires corpus, retriever, generator and game together (shared by experiments, notebook and demo)."""
from __future__ import annotations

from dataclasses import dataclass

from . import config
from .corpus import load_corpus, load_out_of_scope, load_questions
from .embed import Embedder
from .game import AnswerGame
from .generator import ExtractiveGenerator
from .retriever import Retriever
from .scenarios import Instance


@dataclass
class Engine:
    embedder: object
    corpus: list
    current: list
    outdated: list
    retriever: Retriever          # index of current passages (the healthy system)
    retriever_all: Retriever      # current + outdated (used by the demo toggle "archived pages")
    generator: ExtractiveGenerator
    questions: list
    oos: list

    def game(self, inst: Instance, utility: str) -> AnswerGame:
        return AnswerGame(inst.question, inst.passages, self.generator, utility, inst.reference)


def build_engine(embedder=None) -> Engine:
    config.params()
    emb = embedder or Embedder()
    corpus = load_corpus()
    current = [p for p in corpus if not p.outdated]
    outdated = [p for p in corpus if p.outdated]
    return Engine(embedder=emb, corpus=corpus, current=current, outdated=outdated,
                  retriever=Retriever(current, emb), retriever_all=Retriever(corpus, emb),
                  generator=ExtractiveGenerator(emb), questions=load_questions(), oos=load_out_of_scope())

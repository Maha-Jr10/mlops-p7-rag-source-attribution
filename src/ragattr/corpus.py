"""Loading the FAQ corpus and the question sets, and splitting passages into sentences."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import config

# A sentence ends with . ! or ? followed by a space and an upper case letter or a digit.
# "paddle.net" or "9:00" do not match because no space follows the dot.
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text.strip()) if s.strip()]


@dataclass(frozen=True)
class Passage:
    id: str
    topic: str
    version: str          # "current" or "outdated"
    source: str           # where the text comes from (smartara.co page, chatbot knowledge base, illustrative)
    illustrative: bool    # True when the text is not on smartara.co and was written for the project
    title: str
    text: str
    supersedes: str | None = None
    sentences: tuple[str, ...] = field(default=(), compare=False)

    @property
    def outdated(self) -> bool:
        return self.version == "outdated"


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    reference_answer: str | None
    gold_ids: tuple[str, ...]
    split: str            # "tune" or "test"
    in_scope: bool = True


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: Path = config.CORPUS_FILE) -> list[Passage]:
    out = []
    for r in _read_jsonl(path):
        out.append(Passage(**r, sentences=tuple(split_sentences(r["text"]))))
    return out


def load_questions(path: Path = config.QUESTIONS_FILE) -> list[Question]:
    return [Question(id=r["id"], question=r["question"], reference_answer=r["reference_answer"],
                     gold_ids=tuple(r["gold_ids"]), split=r["split"]) for r in _read_jsonl(path)]


def load_out_of_scope(path: Path = config.OOS_FILE) -> list[Question]:
    return [Question(id=r["id"], question=r["question"], reference_answer=None, gold_ids=(),
                     split=r["split"], in_scope=False) for r in _read_jsonl(path)]

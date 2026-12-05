"""Paths and parameters. Everything tunable is read from params.yaml at the repo root."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CORPUS_FILE = DATA / "corpus" / "faq.jsonl"
QUESTIONS_FILE = DATA / "questions" / "questions.jsonl"
OOS_FILE = DATA / "questions" / "out_of_scope.jsonl"
CACHE_DIR = DATA / "cache"
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"


@lru_cache(maxsize=1)
def params() -> dict:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)

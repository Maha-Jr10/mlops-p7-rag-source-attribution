"""A real LLM as the generator: Groq's OpenAI compatible chat API (no extra dependency).

    GROQ_API_KEY=gsk_...              in .env at the repo root (or in the environment)
    GROQ_MODEL=openai/gpt-oss-20b     optional, overrides params.yaml

Shapley values compare the answers written from every subset of passages, so the generator must
answer the same input the same way. Two things make that true here:
  * temperature 0 and a fixed seed,
  * a disk cache (data/cache/llm/) keyed by model + messages: a coalition is sent to the API once,
    ever. Reruns, method switches and the notebook reuse it for free.

In a chat, the conversation so far is part of the prompt and stays fixed; only the passages change
between coalitions. So the Shapley values say how much each passage shaped THIS reply.

Unlike the extractive generator, an LLM does not tell us which passage a sentence came from. Each
answer sentence is matched to its closest passage sentence (cosine >= `match_threshold`); a sentence
with no close match is shown without a source. That gives the answer mode:
  grounded  every sentence matches a passage, blend  some do, fallback  none do.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import config
from .corpus import Passage, split_sentences
from .generator import Answer

API_URL = "https://api.groq.com/openai/v1/chat/completions"

SYSTEM = ("You are Smartara's customer support assistant (Smartara is a software, web and AI agency). "
          "Be friendly and concise: at most three short sentences, plain text, no markdown, no lists. "
          "Base your answer on the numbered passages from Smartara's knowledge base. If they do not "
          "cover the question, say so briefly and suggest contacting the Smartara team. "
          "Do not mention passage numbers.")

HISTORY_TURNS = 6   # previous messages kept in the prompt (3 exchanges)

_A = "[’']"
_REFUSAL = re.compile(
    rf"(isn{_A}t|is not|not) covered|doesn{_A}t (specify|include|cover|mention|contain|say|list|provide)|"
    rf"(don{_A}t|do not) have (that|any|specific|enough|the|a specific|details|information)|"
    rf"no (specific )?information|not sure|not seeing|not aware|can{_A}t (find|confirm|say)|"
    rf"unable to (find|confirm)|(not|isn{_A}t) (mentioned|included|listed|specified|provided|available) in", re.I)


def is_refusal(text: str) -> bool:
    """The assistant said the knowledge base does not cover the question (an honest "I don't know")."""
    return bool(_REFUSAL.search(text))


def load_env(path=None) -> None:
    """Minimal .env reader: KEY=VALUE lines, # comments, optional quotes. Never overrides the shell."""
    path = path or config.ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip().removeprefix("export ").strip(), val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


def groq_available() -> bool:
    load_env()
    return bool(os.environ.get("GROQ_API_KEY"))


def build_messages(question: str, passages: list[Passage], history=()) -> list[dict]:
    """System prompt, the last turns of the conversation, then the passages and the new question."""
    ctx = "\n".join(f"[{i + 1}] {p.title}: {p.text}" for i, p in enumerate(passages)) or "(no passages)"
    turns = [{"role": m["role"], "content": m["content"]} for m in list(history)[-HISTORY_TURNS:]
             if m.get("role") in ("user", "assistant") and m.get("content")]
    return [{"role": "system", "content": SYSTEM}, *turns,
            {"role": "user", "content": f"Knowledge base passages:\n{ctx}\n\nCustomer: {question}"}]


class GroqGenerator:
    def __init__(self, embedder, model: str | None = None, cite_top: int | None = None):
        load_env()
        p = config.params().get("llm", {})
        self.embedder = embedder
        self.api_key = os.environ.get("GROQ_API_KEY", "")
        self.model = model or os.environ.get("GROQ_MODEL") or p.get("model", "openai/gpt-oss-20b")
        self.max_tokens = p.get("max_tokens", 600)
        self.reasoning_effort = p.get("reasoning_effort")
        self.seed = config.params()["seed"]
        self.match = p.get("match_threshold", 0.75)
        self.workers = p.get("workers", 4)
        self.cite_top = config.params()["generator"]["cite_top"] if cite_top is None else cite_top
        self.cache_dir = config.CACHE_DIR / "llm"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.calls = 0       # real API calls (disk cache hits are not counted)

    # ---------- raw completion, cached on disk
    def _key(self, messages: list[dict]) -> str:
        raw = json.dumps([self.model, messages, self.max_tokens, self.seed])
        return hashlib.sha256(raw.encode()).hexdigest()

    def complete(self, messages: list[dict]) -> str:
        f = self.cache_dir / f"{self._key(messages)}.json"
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))["text"]
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is missing: put it in .env at the repo root, then restart the server")
        text = self._call(messages)
        f.write_text(json.dumps({"model": self.model, "messages": messages, "text": text}), encoding="utf-8")
        with self._lock:
            self.calls += 1
        return text

    def _call(self, messages: list[dict], retries: int = 40) -> str:
        payload = {"model": self.model, "temperature": 0, "seed": self.seed,
                   "max_tokens": self.max_tokens, "messages": messages}
        if self.reasoning_effort and ("gpt-oss" in self.model or "qwen" in self.model):
            payload["reasoning_effort"] = self.reasoning_effort
            payload["reasoning_format"] = "hidden"     # only the final answer, not the thinking
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
                   "User-Agent": "ragattr/1.0"}
        deadline = time.monotonic() + 600       # free tiers have tokens-per-minute limits: wait them out
        attempt = 0
        while True:
            attempt += 1
            try:
                req = urllib.request.Request(API_URL, body, headers)
                with urllib.request.urlopen(req, timeout=60) as r:
                    text = (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()
                    if not text:
                        raise RuntimeError("the model returned an empty answer (raise llm.max_tokens)")
                    return text
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503) and time.monotonic() < deadline and attempt < retries:
                    wait = float(e.headers.get("retry-after") or 2 ** min(attempt, 5))
                    time.sleep(min(wait, 60) + random.uniform(0.5, 3.0))   # jitter: parallel workers spread out
                    continue
                detail = e.read().decode(errors="replace")[:300]
                raise RuntimeError(f"Groq API error {e.code}: {detail}") from None

    def prefetch(self, question: str, passage_lists: list[list[Passage]], history=()) -> None:
        """Fill the cache for many coalitions at once (parallel HTTP, rate limits handled by retries)."""
        msgs = [build_messages(question, ps, history) for ps in passage_lists]
        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(self.complete, msgs))

    def with_history(self, history) -> InConversation:
        """The same generator, answering inside a conversation (what AnswerGame sees for a chat turn)."""
        return InConversation(self, list(history))

    # ---------- the generator interface used by AnswerGame
    def generate(self, question: str, passages: list[Passage], history=()) -> Answer:
        text = self.complete(build_messages(question, passages, history))
        citations = tuple(p.id for p in passages[: self.cite_top])
        sents = split_sentences(text) or [text]
        cands = [(p.id, s) for p in passages for s in p.sentences]
        used = []
        if cands:
            a = self.embedder.encode(sents)
            b = self.embedder.encode([s for _, s in cands])
            sim = a @ b.T
            for i, s in enumerate(sents):
                j = int(sim[i].argmax())
                if float(sim[i, j]) >= self.match:
                    used.append((cands[j][0], s))
        mode = "fallback" if not used else ("grounded" if len(used) == len(sents) else "blend")
        return Answer(text, tuple(used), mode, citations)


class InConversation:
    def __init__(self, gen: GroqGenerator, history: list[dict]):
        self.gen, self.history, self.embedder = gen, history, gen.embedder

    def generate(self, question: str, passages: list[Passage]) -> Answer:
        return self.gen.generate(question, passages, self.history)

    def prefetch(self, question: str, passage_lists: list[list[Passage]]) -> None:
        self.gen.prefetch(question, passage_lists, self.history)

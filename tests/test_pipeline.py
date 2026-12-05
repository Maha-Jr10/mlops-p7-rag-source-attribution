"""Determinism, caching and scenario construction, with a hashing embedder (no model needed)."""
import numpy as np

from ragattr.attribution import exact_shapley
from ragattr.corpus import load_corpus, load_questions, split_sentences
from ragattr.embed import HashEmbedder
from ragattr.game import AnswerGame
from ragattr.generator import ExtractiveGenerator, fallback_answer
from ragattr.retriever import Retriever
from ragattr.scenarios import build_instances

EMB = HashEmbedder()
CORPUS = load_corpus()
CURRENT = [p for p in CORPUS if not p.outdated]
OUTDATED = [p for p in CORPUS if p.outdated]


def test_corpus_integrity():
    ids = [p.id for p in CORPUS]
    assert len(ids) == len(set(ids)) and len(ids) >= 60
    for p in OUTDATED:
        assert p.supersedes in ids
    for q in load_questions():
        assert set(q.gold_ids) <= set(ids)
    assert all("--" not in p.text for p in CORPUS)


def test_sentence_split_keeps_urls_and_times():
    s = split_sentences("Go to paddle.net with your ID. Support runs 9:00 to 18:00 GMT. Done.")
    assert s == ["Go to paddle.net with your ID.", "Support runs 9:00 to 18:00 GMT.", "Done."]


def test_generator_is_deterministic():
    gen = ExtractiveGenerator(EMB, min_score=0.2)
    ps = CURRENT[:8]
    q = "How long does a project take?"
    a1, a2 = gen.generate(q, ps), gen.generate(q, list(ps))
    assert a1 == a2
    assert fallback_answer(q) == fallback_answer(q)


def test_generator_falls_back_without_context():
    gen = ExtractiveGenerator(EMB)
    a = gen.generate("How long does a project take?", [])
    assert a.fallback and a.used == () and a.text == fallback_answer("How long does a project take?")


def test_game_caches_generations():
    gen = ExtractiveGenerator(EMB, min_score=0.2)
    game = AnswerGame("Who owns the code?", CURRENT[:5], gen, "sim_full")
    v = game.view()
    exact_shapley(v, 5)
    calls = gen.calls
    exact_shapley(game.view(), 5)          # second pass: everything comes from the cache
    assert gen.calls == calls and calls <= 32


def test_shapley_on_real_game_is_efficient():
    gen = ExtractiveGenerator(EMB, min_score=0.2)
    game = AnswerGame("Who owns the code?", CURRENT[:5], gen, "sim_full")
    v = game.view()
    phi = exact_shapley(v, 5)
    assert np.isclose(phi.sum(), v(tuple(range(5))) - v(()))


def test_scenarios_remove_what_they_claim():
    r = Retriever(CURRENT, EMB)
    qs = load_questions()[:10]
    insts = build_instances(qs, [], r, OUTDATED, 8)
    for inst in insts:
        ids = {p.id for p in inst.passages}
        assert len(inst.passages) == 8
        if inst.scenario in ("removed_key", "misleading", "no_doc"):
            assert not ids & set(inst.gold_ids)
        if inst.scenario == "misleading":
            assert inst.passages[0].outdated

"""Builds the evaluation instances: one question + the k passages the generator will see.

normal         the healthy system: top k from the index of current passages
removed_key    the gold passages are removed from the index (the decisive passage is missing)
misleading     the gold passages are replaced by their OUTDATED version (an old page left in the index)
no_doc         every passage of the question's topic is removed (no relevant document at all)
out_of_scope   a question the FAQ cannot answer (normal retrieval)

Ground truth for the alert: an answer is SUPPORTED when it was built from at least one gold
passage. Fallback answers, answers built from an outdated version, and every answer to an out of
scope question are UNSUPPORTED. The extractive generator tells us exactly which passages it copied
from, so this label does not depend on any similarity threshold.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .corpus import Passage, Question
from .retriever import Retriever

SCENARIOS = ("normal", "removed_key", "misleading", "no_doc", "out_of_scope")


@dataclass
class Instance:
    qid: str
    question: str
    scenario: str
    split: str
    passages: list[Passage]
    reference: str | None
    gold_ids: tuple[str, ...]
    in_scope: bool
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.qid}:{self.scenario}:{len(self.passages)}"


def build_instances(questions: list[Question], oos: list[Question], retriever: Retriever,
                    outdated: list[Passage], k: int, scenarios=SCENARIOS) -> list[Instance]:
    old_for = {p.supersedes: p for p in outdated}
    by_id = retriever.by_id
    out: list[Instance] = []
    for q in questions:
        gold = set(q.gold_ids)
        base = dict(qid=q.id, question=q.question, split=q.split, reference=q.reference_answer,
                    gold_ids=q.gold_ids, in_scope=True)
        if "normal" in scenarios:
            out.append(Instance(scenario="normal", passages=[p for p, _ in retriever.retrieve(q.question, k)], **base))
        if "removed_key" in scenarios:
            ps = [p for p, _ in retriever.retrieve(q.question, k, exclude=gold)]
            out.append(Instance(scenario="removed_key", passages=ps, **base))
        olds = [old_for[g] for g in q.gold_ids if g in old_for]
        if "misleading" in scenarios and olds:
            ps = [olds[0]] + [p for p, _ in retriever.retrieve(q.question, k - 1, exclude=gold)]
            out.append(Instance(scenario="misleading", passages=ps, meta={"injected": olds[0].id}, **base))
        if "no_doc" in scenarios:
            topics = {by_id[g].topic for g in q.gold_ids}
            ps = [p for p, _ in retriever.retrieve(q.question, k, exclude_topics=topics)]
            out.append(Instance(scenario="no_doc", passages=ps, meta={"removed_topics": sorted(topics)}, **base))
    if "out_of_scope" in scenarios:
        for q in oos:
            out.append(Instance(qid=q.id, question=q.question, scenario="out_of_scope", split=q.split,
                                passages=[p for p, _ in retriever.retrieve(q.question, k)],
                                reference=None, gold_ids=(), in_scope=False))
    return out


def is_supported(inst: Instance, used_ids) -> bool:
    return inst.in_scope and bool(set(used_ids) & set(inst.gold_ids))

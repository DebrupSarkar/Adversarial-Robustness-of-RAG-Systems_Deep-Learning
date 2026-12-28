"""Run any search implementation on identical, paper-scoped candidate sets."""
from collections import defaultdict
from collections.abc import Callable
from .metrics import recall
from ..retrieval.interfaces import Passage, SearchIndex


def paper_batches(paragraphs, questions, limit=None):
    """Preserve file order and the original baseline's eligibility filter."""
    queries = defaultdict(list)
    for q in questions:
        if q["gold_groups"]:
            queries[q["paper_id"]].append(q)
    if limit:
        queries = dict(list(queries.items())[:limit])
    if not queries:
        raise ValueError("No questions with matched text evidence in this split.")
    corpus = defaultdict(list)
    for row in paragraphs:
        if row["paper_id"] in queries:
            corpus[row["paper_id"]].append(Passage(row["id"], row["text"]))
    for pid, group in queries.items():
        passages = corpus[pid]
        ids = {p.id for p in passages}
        if not ids or len(ids) != len(passages):
            raise ValueError(f"Missing or duplicated passages for {pid}.")
        for q in group:
            if any(not ids.intersection(options) for ref in q["gold_groups"] for options in ref):
                raise ValueError(f"Evidence missing for {pid}. Check the split files.")
        yield passages, group


def evaluate_paper(passages, questions, factories: dict[str, Callable[[list[Passage]], SearchIndex]], k):
    texts = [q["question"] for q in questions]
    results = {}
    for name, build in factories.items():
        rankings = build(passages).search(texts, k)
        if len(rankings) != len(texts):
            raise ValueError(f"{name} returned the wrong number of rankings.")
        results[name] = rankings
    for i, question in enumerate(questions):
        row = {key: question[key] for key in ("paper_id", "question_id", "question")}
        row["methods"] = {}
        for name, rankings in results.items():
            ranked = rankings[i]
            row["methods"][name] = {"ranked_ids": ranked,
                                    "recall": recall(ranked, question["gold_groups"])}
        yield row

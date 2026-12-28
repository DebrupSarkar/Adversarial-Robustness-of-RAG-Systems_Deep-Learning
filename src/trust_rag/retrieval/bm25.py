"""Lexical retrieval, using the same scoring as qasper_baseline.py."""
from collections import Counter, defaultdict
from math import log
import re


def tokens(text):
    return re.findall(r"\w+", text.casefold())


class BM25:
    """One small inverted index per paper. No access to annotation fields."""
    def __init__(self, passages):
        self.postings = defaultdict(list)
        self.lengths = {}
        for row in passages:
            counts = Counter(tokens(row.text))
            self.lengths[row.id] = sum(counts.values())
            for word, count in counts.items():
                self.postings[word].append((row.id, count))
        self.n = len(passages)
        self.avg_len = sum(self.lengths.values()) / max(1, self.n) or 1.0

    def _rank(self, question, k):
        scores = Counter()
        for word in sorted(set(tokens(question))):
            hits = self.postings.get(word, [])
            idf = log(1 + (self.n - len(hits) + 0.5) / (len(hits) + 0.5))
            for pid, tf in hits:
                norm = 1.5 * (0.25 + 0.75 * self.lengths[pid] / self.avg_len)
                scores[pid] += idf * tf * 2.5 / (tf + norm)
        return [pid for pid, _ in scores.most_common(k)]

    def search(self, questions: list[str], k: int) -> list[list[str]]:
        return [self._rank(question, k) for question in questions]

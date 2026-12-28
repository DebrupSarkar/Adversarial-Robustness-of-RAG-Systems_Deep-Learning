"""Exact cosine search over normalized vectors. One index per paper."""
from .interfaces import Passage, TextEncoder


class FaissIndex:
    def __init__(self, passages: list[Passage], encoder: TextEncoder):
        import faiss
        self.ids = [row.id for row in passages]
        self.encoder = encoder
        vectors = encoder.encode([row.text for row in passages], is_query=False)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, questions: list[str], k: int) -> list[list[str]]:
        queries = self.encoder.encode(questions, is_query=True)
        _, neighbors = self.index.search(queries, min(k, len(self.ids)))
        return [[self.ids[int(j)] for j in row if j >= 0] for row in neighbors]

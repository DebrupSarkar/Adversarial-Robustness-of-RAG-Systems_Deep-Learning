"""Retrieval accepts only passage IDs, passage text and question strings."""
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Passage:
    id: str
    text: str


class SearchIndex(Protocol):
    def search(self, questions: list[str], k: int) -> list[list[str]]:
        """Return ranked passage IDs for each question in input order."""
        ...


class TextEncoder(Protocol):
    def encode(self, texts: list[str], *, is_query: bool):
        """Return a 2-D array of unit-length float32 vectors."""
        ...

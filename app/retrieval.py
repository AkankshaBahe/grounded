"""Chunking and ranking: the retrieval half of a retrieval-augmented app.

No model, no vector database, no network. Documents are split into overlapping
chunks and ranked with BM25, which is the ranking function behind most search
engines: rare query words count more, long documents are normalised, and a
document that repeats a word is worth less each time.

That choice is deliberate for a portfolio demo: it runs anywhere, costs nothing,
is deterministic, and every number in a result can be explained. The
`EmbeddingIndex` seam in `answering.py` is where a real vector store would go.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

WORD_RE = re.compile(r"[A-Za-z0-9']+")

STOPWORDS = frozenset(
    """
    a an the and or but if while of to in on at by for with without from as is are was were be been
    being it its this that these those there here we you they he she i not no do does did have has
    had can could should would may might will just than then so such own same too very also into over
    under about more most other some any each which who whom whose what when where why how all both
    few many much only up out off again further once
    """.split()
)


def tokenize(text: str) -> list[str]:
    return [word for word in (match.lower() for match in WORD_RE.findall(text)) if word not in STOPWORDS]


@dataclass(frozen=True)
class Chunk:
    id: int
    document: str
    text: str


def split_into_chunks(text: str, target_words: int = 120, overlap_words: int = 30) -> list[str]:
    """Split on word boundaries into overlapping windows.

    The overlap matters: an answer often straddles a chunk boundary, and a
    hard cut there would make it unretrievable.
    """
    words = text.split()
    if not words:
        return []
    if len(words) <= target_words:
        return [" ".join(words)]

    step = max(1, target_words - overlap_words)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        window = words[start : start + target_words]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + target_words >= len(words):
            break
    return chunks


class Bm25Index:
    """A small BM25 index over a list of chunks."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self._tokens = [tokenize(chunk.text) for chunk in chunks]
        self._lengths = [len(tokens) for tokens in self._tokens]
        self._average_length = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        self._term_frequencies: list[dict[str, int]] = []
        document_frequency: dict[str, int] = {}
        for tokens in self._tokens:
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self._term_frequencies.append(counts)
            for term in counts:
                document_frequency[term] = document_frequency.get(term, 0) + 1
        total = len(chunks)
        self._idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def score(self, query: str) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        if not terms or not self.chunks:
            return []
        scored: list[tuple[Chunk, float]] = []
        for position, chunk in enumerate(self.chunks):
            counts = self._term_frequencies[position]
            length = self._lengths[position]
            total = 0.0
            for term in terms:
                frequency = counts.get(term, 0)
                if frequency == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / (self._average_length or 1))
                total += idf * (frequency * (self.k1 + 1)) / denominator
            if total > 0:
                scored.append((chunk, total))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def search(self, query: str, limit: int = 4, minimum_score: float = 0.1) -> list[tuple[Chunk, float]]:
        return [pair for pair in self.score(query)[:limit] if pair[1] >= minimum_score]

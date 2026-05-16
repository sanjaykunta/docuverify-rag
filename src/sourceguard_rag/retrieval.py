from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict

from sourceguard_rag.models import DocumentChunk, RetrievalResult
from sourceguard_rag.text import tokenize


class BM25Index:
    def __init__(self, chunks: list[DocumentChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.term_freqs = [Counter(tokenize(chunk.text)) for chunk in chunks]
        self.doc_lengths = [sum(freq.values()) for freq in self.term_freqs]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.doc_freqs = self._build_doc_freqs()

    def _build_doc_freqs(self) -> dict[str, int]:
        doc_freqs: dict[str, int] = defaultdict(int)
        for freqs in self.term_freqs:
            for term in freqs:
                doc_freqs[term] += 1
        return dict(doc_freqs)

    def scores(self, query: str) -> list[float]:
        query_terms = tokenize(query)
        n_docs = len(self.chunks)
        scores: list[float] = []
        for freqs, doc_len in zip(self.term_freqs, self.doc_lengths):
            score = 0.0
            for term in query_terms:
                if term not in freqs:
                    continue
                idf = math.log(1 + (n_docs - self.doc_freqs[term] + 0.5) / (self.doc_freqs[term] + 0.5))
                tf = freqs[term]
                denom = tf + self.k1 * (1 - self.b + self.b * doc_len / (self.avg_doc_length or 1))
                score += idf * (tf * (self.k1 + 1)) / denom
            scores.append(score)
        return scores


class HashVectorIndex:
    def __init__(self, chunks: list[DocumentChunk], dimensions: int = 512) -> None:
        self.chunks = chunks
        self.dimensions = dimensions
        self.vectors = [self._vectorize(chunk.text) for chunk in chunks]

    def scores(self, query: str) -> list[float]:
        query_vector = self._vectorize(query)
        return [self._cosine(query_vector, vector) for vector in self.vectors]

    def _vectorize(self, text: str) -> dict[int, float]:
        counts = Counter(tokenize(text))
        if not counts:
            return {}
        norm = math.sqrt(sum(value * value for value in counts.values())) or 1.0
        vector: dict[int, float] = defaultdict(float)
        for token, count in counts.items():
            digest = hashlib.sha1(token.encode("utf-8")).hexdigest()
            index = int(digest, 16) % self.dimensions
            vector[index] += count / norm
        return dict(vector)

    @staticmethod
    def _cosine(left: dict[int, float], right: dict[int, float]) -> float:
        if not left or not right:
            return 0.0
        if len(left) > len(right):
            left, right = right, left
        return sum(value * right.get(index, 0.0) for index, value in left.items())


class HybridRetriever:
    def __init__(self, chunks: list[DocumentChunk], keyword_weight: float = 0.55) -> None:
        if not 0 <= keyword_weight <= 1:
            raise ValueError("keyword_weight must be between 0 and 1")
        self.chunks = chunks
        self.keyword_weight = keyword_weight
        self.bm25 = BM25Index(chunks)
        self.vector = HashVectorIndex(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        bm25_scores = self.bm25.scores(query)
        vector_scores = self.vector.scores(query)
        bm25_norm = _normalize(bm25_scores)
        vector_norm = _normalize(vector_scores)

        results = [
            RetrievalResult(
                chunk=chunk,
                score=self.keyword_weight * keyword + (1 - self.keyword_weight) * vector,
                keyword_score=keyword,
                vector_score=vector,
            )
            for chunk, keyword, vector in zip(self.chunks, bm25_norm, vector_norm)
        ]
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    high = max(values)
    low = min(values)
    if math.isclose(high, low):
        return [1.0 if high > 0 else 0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]

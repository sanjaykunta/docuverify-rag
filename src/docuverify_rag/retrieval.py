from __future__ import annotations

import math
from collections import Counter

from langchain.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document as LangChainDocument
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

from docuverify_rag.models import DocumentChunk, RetrievalResult
from docuverify_rag.text import tokenize


class SparseTokenEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings for local LangChain vector search."""

    def __init__(self, vocabulary: list[str]) -> None:
        self.vocabulary = vocabulary
        self.index = {token: index for index, token in enumerate(vocabulary)}

    @classmethod
    def from_texts(cls, texts: list[str]) -> "SparseTokenEmbeddings":
        vocabulary = sorted({token for text in texts for token in tokenize(text)})
        return cls(vocabulary)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * len(self.vocabulary)
        counts = Counter(tokenize(text))
        if not counts:
            return vector

        norm = math.sqrt(sum(count * count for count in counts.values())) or 1.0
        for token, count in counts.items():
            index = self.index.get(token)
            if index is not None:
                vector[index] = count / norm
        return vector


class HybridRetriever:
    def __init__(self, chunks: list[DocumentChunk], keyword_weight: float = 0.55) -> None:
        if not 0 <= keyword_weight <= 1:
            raise ValueError("keyword_weight must be between 0 and 1")
        self.chunks = chunks
        self.keyword_weight = keyword_weight
        self.langchain_documents = [_to_langchain_document(chunk) for chunk in chunks]
        self.chunk_by_key = {_chunk_key(chunk): chunk for chunk in chunks}
        self.document_by_key = {
            _document_key(document): document for document in self.langchain_documents
        }
        self.embeddings = SparseTokenEmbeddings.from_texts([chunk.text for chunk in chunks])

        self.bm25_retriever = BM25Retriever.from_documents(
            self.langchain_documents,
            preprocess_func=tokenize,
        )
        vector_store = InMemoryVectorStore.from_documents(
            self.langchain_documents,
            embedding=self.embeddings,
        )
        self.vector_retriever = vector_store.as_retriever()
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.vector_retriever],
            weights=[keyword_weight, 1 - keyword_weight],
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        self.bm25_retriever.k = max(top_k * 2, top_k)
        self.vector_retriever.search_kwargs = {"k": max(top_k * 2, top_k)}

        keyword_scores = self._keyword_scores(query)
        vector_scores = self._vector_scores(query)
        if max(keyword_scores.values(), default=0.0) <= 0 and max(vector_scores.values(), default=0.0) <= 0:
            return []

        if max(vector_scores.values(), default=0.0) <= 0:
            ranked_docs = self.bm25_retriever.invoke(query)
        else:
            ranked_docs = self.ensemble_retriever.invoke(query)

        hybrid_scores = {
            key: self.keyword_weight * keyword_scores.get(key, 0.0)
            + (1 - self.keyword_weight) * vector_scores.get(key, 0.0)
            for key in self.chunk_by_key
        }
        ranked_docs = self._expand_with_neighbors(ranked_docs, hybrid_scores)

        results: list[RetrievalResult] = []
        seen: set[str] = set()
        for doc in ranked_docs:
            key = _document_key(doc)
            if key in seen:
                continue
            chunk = self.chunk_by_key.get(key)
            if not chunk:
                continue
            keyword_score = keyword_scores.get(key, 0.0)
            vector_score = vector_scores.get(key, 0.0)
            score = hybrid_scores.get(key, 0.0)
            if score <= 0:
                continue
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    score=score,
                    keyword_score=keyword_score,
                    vector_score=vector_score,
                )
            )
            seen.add(key)
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]

    def _keyword_scores(self, query: str) -> dict[str, float]:
        raw_scores = self.bm25_retriever.vectorizer.get_scores(tokenize(query))
        normalized = _normalize([float(score) for score in raw_scores])
        return {
            _document_key(doc): score
            for doc, score in zip(self.langchain_documents, normalized)
        }

    def _vector_scores(self, query: str) -> dict[str, float]:
        query_vector = self.embeddings.embed_query(query)
        scores = [
            _cosine(query_vector, self.embeddings.embed_query(chunk.text))
            for chunk in self.chunks
        ]
        normalized = _normalize(scores)
        return {
            _chunk_key(chunk): score
            for chunk, score in zip(self.chunks, normalized)
        }

    def _expand_with_neighbors(
        self,
        documents: list[LangChainDocument],
        hybrid_scores: dict[str, float],
    ) -> list[LangChainDocument]:
        expanded: list[LangChainDocument] = []
        seen: set[str] = set()
        for document in documents:
            key = _document_key(document)
            base_score = hybrid_scores.get(key, 0.0)
            for candidate_key in [key, *_neighbor_keys(key)]:
                if candidate_key in seen:
                    continue
                candidate = self.document_by_key.get(candidate_key)
                if candidate:
                    if candidate_key != key:
                        hybrid_scores[candidate_key] = max(
                            hybrid_scores.get(candidate_key, 0.0),
                            base_score * 0.9,
                        )
                    expanded.append(candidate)
                    seen.add(candidate_key)
        return expanded


def _to_langchain_document(chunk: DocumentChunk) -> LangChainDocument:
    return LangChainDocument(
        page_content=chunk.text,
        metadata={
            **chunk.metadata,
            "id": chunk.id,
            "source": chunk.source,
            "citation": chunk.citation,
            "chunk_key": _chunk_key(chunk),
        },
    )


def _chunk_key(chunk: DocumentChunk) -> str:
    return f"{chunk.source}:{chunk.id}"


def _document_key(document: LangChainDocument) -> str:
    return str(document.metadata["chunk_key"])


def _neighbor_keys(key: str) -> list[str]:
    source, chunk_id = key.rsplit(":", 1)
    try:
        index = int(chunk_id.removeprefix("chunk-"))
    except ValueError:
        return []
    return [
        f"{source}:chunk-{neighbor:03d}"
        for neighbor in (index - 1, index + 1)
        if neighbor >= 0
    ]


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    return sum(left_value * right_value for left_value, right_value in zip(left, right))


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    high = max(values)
    low = min(values)
    if math.isclose(high, low):
        return [1.0 if high > 0 else 0.0 for _ in values]
    return [(value - low) / (high - low) for value in values]

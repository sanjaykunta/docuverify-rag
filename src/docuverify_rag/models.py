from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentChunk:
    id: str
    source: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def citation(self) -> str:
        return f"{self.source}#{self.id}"


@dataclass(frozen=True)
class RetrievalResult:
    chunk: DocumentChunk
    score: float
    keyword_score: float
    vector_score: float


@dataclass(frozen=True)
class VerificationReport:
    supported: bool
    confidence: float
    unsupported_claims: list[str]
    notes: list[str]
    warning: str | None = None


@dataclass(frozen=True)
class Answer:
    question: str
    answer: str
    relevance: str
    model: str
    embedding_model: str
    agent_framework: str
    provider_error: str | None
    citations: list[str]
    retrievals: list[RetrievalResult]
    verification: VerificationReport

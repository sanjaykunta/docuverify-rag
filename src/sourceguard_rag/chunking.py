from __future__ import annotations

from sourceguard_rag.models import Document, DocumentChunk
from sourceguard_rag.text import normalize


class WordChunker:
    def __init__(self, chunk_size: int = 180, overlap: int = 35) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, documents: list[Document]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for document in documents:
            words = normalize(document.text).split()
            if not words:
                continue

            start = 0
            chunk_index = 0
            while start < len(words):
                end = min(start + self.chunk_size, len(words))
                chunk_words = words[start:end]
                chunks.append(
                    DocumentChunk(
                        id=f"chunk-{chunk_index:03d}",
                        source=document.source,
                        text=" ".join(chunk_words),
                        metadata={
                            **document.metadata,
                            "word_start": start,
                            "word_end": end,
                        },
                    )
                )
                if end == len(words):
                    break
                start = end - self.overlap
                chunk_index += 1
        return chunks

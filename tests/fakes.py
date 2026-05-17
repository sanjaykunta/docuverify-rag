from __future__ import annotations

import math
from collections import Counter

from langchain_core.embeddings import Embeddings

from docuverify_rag.text import tokenize


class FakeEmbeddings(Embeddings):
    name = "test:embeddings"

    def __init__(self, vocabulary: list[str]) -> None:
        self.index = {token: index for index, token in enumerate(vocabulary)}

    @classmethod
    def from_texts(cls, texts: list[str]) -> "FakeEmbeddings":
        return cls(sorted({token for text in texts for token in tokenize(text)}))

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * len(self.index)
        counts = Counter(tokenize(text))
        norm = math.sqrt(sum(count * count for count in counts.values())) or 1.0
        for token, count in counts.items():
            index = self.index.get(token)
            if index is not None:
                vector[index] = count / norm
        return vector

from __future__ import annotations

import os

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from docuverify_rag.llm import load_local_env


class NamedEmbeddings(Embeddings):
    def __init__(self, embeddings: Embeddings, name: str) -> None:
        self.embeddings = embeddings
        self.name = name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embeddings.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.embeddings.embed_query(text)


def embeddings_from_env() -> Embeddings:
    load_local_env()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is required because DocuVerify uses OpenAI embeddings "
            "for vector similarity search."
        )

    model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")

    return NamedEmbeddings(
        OpenAIEmbeddings(model=model, api_key=api_key),
        f"openai:{model}",
    )


def embedding_name(embeddings: Embeddings) -> str:
    return str(getattr(embeddings, "name", embeddings.__class__.__name__))

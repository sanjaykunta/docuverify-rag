from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from docuverify_rag.models import Document, DocumentChunk


class LangChainChunker:
    def __init__(self, chunk_size: int = 1200, overlap: int = 180) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0 or overlap >= chunk_size:
            raise ValueError("overlap must be non-negative and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk(self, documents: list[Document]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        for document in documents:
            split_docs = self.splitter.create_documents(
                [document.text],
                metadatas=[document.metadata],
            )
            for chunk_index, split_doc in enumerate(split_docs):
                chunks.append(
                    DocumentChunk(
                        id=f"chunk-{chunk_index:03d}",
                        source=document.source,
                        text=split_doc.page_content,
                        metadata={
                            **split_doc.metadata,
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.overlap,
                            "chunker": "langchain_recursive_character",
                        },
                    )
                )
        return chunks


# Backward-compatible name used by the rest of the app.
WordChunker = LangChainChunker

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from docuverify_rag.chunking import LangChainChunker
from docuverify_rag.crew import DocuVerifyCrew
from docuverify_rag.embeddings import embeddings_from_env
from docuverify_rag.llm import LLMProvider, provider_from_env
from docuverify_rag.loaders import load_documents
from docuverify_rag.models import Answer, DocumentChunk
from docuverify_rag.retrieval import HybridRetriever


class DocuVerifyPipeline:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        top_k: int = 5,
        keyword_weight: float = 0.55,
        llm_provider: LLMProvider | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("At least one document chunk is required")

        self.chunks = chunks
        self.top_k = top_k
        self.llm_provider = llm_provider
        self.retriever = HybridRetriever(
            chunks,
            embeddings=embeddings or embeddings_from_env(),
            keyword_weight=keyword_weight,
        )
        self.crew = DocuVerifyCrew(llm_provider=llm_provider)

    @classmethod
    def from_files(
        cls,
        paths: list[str],
        *,
        chunk_size: int = 1200,
        overlap: int = 180,
        top_k: int = 5,
        keyword_weight: float = 0.55,
        use_llm: bool = True,
        embeddings: Embeddings | None = None,
    ) -> "DocuVerifyPipeline":
        documents = load_documents(paths)
        chunks = LangChainChunker(chunk_size=chunk_size, overlap=overlap).chunk(documents)
        llm_provider = provider_from_env() if use_llm else None
        return cls(
            chunks,
            top_k=top_k,
            keyword_weight=keyword_weight,
            llm_provider=llm_provider,
            embeddings=embeddings or embeddings_from_env(),
        )

    def ask(self, question: str) -> Answer:
        retrievals = self.retriever.retrieve(question, top_k=self.top_k)
        workflow = self.crew.run(question, retrievals)

        if workflow.relevance == "NO_MATCH":
            return Answer(
                question=question,
                answer="The uploaded documents do not appear to contain enough evidence to answer this question.",
                relevance=workflow.relevance,
                model=self._model_name(),
                embedding_model=self.retriever.embedding_model,
                agent_framework=self.crew.framework_name,
                provider_error=None,
                citations=[],
                retrievals=retrievals,
                verification=workflow.verification,
            )

        return Answer(
            question=question,
            answer=workflow.draft.text,
            relevance=workflow.relevance,
            model="local-extractive" if workflow.provider_error else self._model_name(),
            embedding_model=self.retriever.embedding_model,
            agent_framework=self.crew.framework_name,
            provider_error=workflow.provider_error,
            citations=workflow.draft.citations,
            retrievals=retrievals,
            verification=workflow.verification,
        )

    def _model_name(self) -> str:
        return self.llm_provider.name if self.llm_provider else "local-extractive"

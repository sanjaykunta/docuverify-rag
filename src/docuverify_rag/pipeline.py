from __future__ import annotations

from docuverify_rag.agents import RelevanceAgent, ResearchAgent, SelfCorrectionAgent, VerificationAgent
from docuverify_rag.chunking import WordChunker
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
    ) -> None:
        if not chunks:
            raise ValueError("At least one document chunk is required")

        self.chunks = chunks
        self.top_k = top_k
        self.llm_provider = llm_provider
        self.retriever = HybridRetriever(chunks, keyword_weight=keyword_weight)
        self.relevance_agent = RelevanceAgent()
        self.research_agent = ResearchAgent(llm_provider=llm_provider)
        self.verification_agent = VerificationAgent()
        self.correction_agent = SelfCorrectionAgent()

    @classmethod
    def from_files(
        cls,
        paths: list[str],
        *,
        chunk_size: int = 180,
        overlap: int = 35,
        top_k: int = 5,
        keyword_weight: float = 0.55,
        use_llm: bool = True,
    ) -> "DocuVerifyPipeline":
        documents = load_documents(paths)
        chunks = WordChunker(chunk_size=chunk_size, overlap=overlap).chunk(documents)
        llm_provider = provider_from_env() if use_llm else None
        return cls(chunks, top_k=top_k, keyword_weight=keyword_weight, llm_provider=llm_provider)

    def ask(self, question: str) -> Answer:
        retrievals = self.retriever.retrieve(question, top_k=self.top_k)
        relevance = self.relevance_agent.classify(question, retrievals)

        if relevance == "NO_MATCH":
            report = self.verification_agent.verify(
                self.research_agent.draft(question, []),
                [],
            )
            return Answer(
                question=question,
                answer="The uploaded documents do not appear to contain enough evidence to answer this question.",
                relevance=relevance,
                citations=[],
                retrievals=retrievals,
                verification=report,
            )

        draft = self.research_agent.draft(question, retrievals)
        report = self.verification_agent.verify(draft, retrievals)
        if not report.supported:
            draft = self.correction_agent.correct(draft, report)
            report = self.verification_agent.verify(draft, retrievals)

        return Answer(
            question=question,
            answer=draft.text,
            relevance=relevance,
            citations=draft.citations,
            retrievals=retrievals,
            verification=report,
        )

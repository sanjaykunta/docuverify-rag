from __future__ import annotations

from sourceguard_rag.agents import RelevanceAgent, ResearchAgent, SelfCorrectionAgent, VerificationAgent
from sourceguard_rag.chunking import WordChunker
from sourceguard_rag.loaders import load_documents
from sourceguard_rag.models import Answer, DocumentChunk
from sourceguard_rag.retrieval import HybridRetriever


class SourceGuardPipeline:
    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        top_k: int = 5,
        keyword_weight: float = 0.55,
    ) -> None:
        if not chunks:
            raise ValueError("At least one document chunk is required")

        self.chunks = chunks
        self.top_k = top_k
        self.retriever = HybridRetriever(chunks, keyword_weight=keyword_weight)
        self.relevance_agent = RelevanceAgent()
        self.research_agent = ResearchAgent()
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
    ) -> "SourceGuardPipeline":
        documents = load_documents(paths)
        chunks = WordChunker(chunk_size=chunk_size, overlap=overlap).chunk(documents)
        return cls(chunks, top_k=top_k, keyword_weight=keyword_weight)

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

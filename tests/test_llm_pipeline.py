from docuverify_rag.chunking import LangChainChunker
from docuverify_rag.models import Document, RetrievalResult
from docuverify_rag.pipeline import DocuVerifyPipeline
from tests.fakes import FakeEmbeddings


def _embeddings_for_chunks(chunks):
    return FakeEmbeddings.from_texts([chunk.text for chunk in chunks])


class FakeLLMProvider:
    name = "fake-gemini"

    def synthesize(self, question: str, retrievals: list[RetrievalResult]) -> str:
        citation = retrievals[0].chunk.citation
        return f"The Northstar facility reported 99.93 percent uptime [{citation}]."


def test_pipeline_uses_configured_llm_provider() -> None:
    chunks = LangChainChunker(chunk_size=160, overlap=0).chunk(
        [
            Document(
                source="brief.txt",
                text="The Northstar facility reported 99.93 percent uptime during the 2025 reliability window.",
            )
        ]
    )
    pipeline = DocuVerifyPipeline(
        chunks,
        llm_provider=FakeLLMProvider(),
        embeddings=_embeddings_for_chunks(chunks),
    )

    answer = pipeline.ask("What was the Northstar facility uptime?")

    assert pipeline.llm_provider is not None
    assert answer.answer == "The Northstar facility reported 99.93 percent uptime [brief.txt#chunk-000]."
    assert answer.model == "fake-gemini"
    assert answer.agent_framework == "crewai"
    assert answer.verification.supported


class FailingLLMProvider:
    name = "failing-gemini"

    def synthesize(self, question: str, retrievals: list[RetrievalResult]) -> str:
        raise RuntimeError("quota exceeded")


def test_pipeline_falls_back_when_llm_provider_fails() -> None:
    chunks = LangChainChunker(chunk_size=160, overlap=0).chunk(
        [
            Document(
                source="brief.txt",
                text="The Northstar facility reported 99.93 percent uptime during the 2025 reliability window.",
            )
        ]
    )
    pipeline = DocuVerifyPipeline(
        chunks,
        llm_provider=FailingLLMProvider(),
        embeddings=_embeddings_for_chunks(chunks),
    )

    answer = pipeline.ask("What was the Northstar facility uptime?")

    assert answer.model == "local-extractive"
    assert answer.provider_error == "quota exceeded"
    assert "99.93 percent uptime" in answer.answer


class WeaklySupportedLLMProvider:
    name = "weak-gemini"

    def synthesize(self, question: str, retrievals: list[RetrievalResult]) -> str:
        citation = retrievals[0].chunk.citation
        return f"- Northstar is an AI infrastructure project with broad impact [{citation}]."


def test_pipeline_preserves_cited_llm_answer_when_local_verifier_is_strict() -> None:
    chunks = LangChainChunker(chunk_size=160, overlap=0).chunk(
        [
            Document(
                source="brief.txt",
                text="The Northstar facility reported 99.93 percent uptime during the 2025 reliability window.",
            )
        ]
    )
    pipeline = DocuVerifyPipeline(
        chunks,
        llm_provider=WeaklySupportedLLMProvider(),
        embeddings=_embeddings_for_chunks(chunks),
    )

    answer = pipeline.ask("What was the Northstar facility uptime?")

    assert "Northstar is an AI infrastructure project" in answer.answer
    assert answer.citations == ["brief.txt#chunk-000"]
    assert answer.verification.warning is not None

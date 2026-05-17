from pathlib import Path

from docuverify_rag.chunking import LangChainChunker
from docuverify_rag.models import Document
from docuverify_rag.pipeline import DocuVerifyPipeline
from tests.fakes import FakeEmbeddings


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "acme_sustainability.txt"


def _pipeline_from_example() -> DocuVerifyPipeline:
    chunks = LangChainChunker(chunk_size=70, overlap=10).chunk(
        [Document(source=EXAMPLE.name, text=EXAMPLE.read_text(encoding="utf-8"))]
    )
    embeddings = FakeEmbeddings.from_texts([chunk.text for chunk in chunks])
    return DocuVerifyPipeline(chunks, embeddings=embeddings)


def test_pipeline_returns_cited_supported_answer() -> None:
    pipeline = _pipeline_from_example()

    answer = pipeline.ask("What was the Northstar facility uptime?")

    assert "99.93 percent uptime" in answer.answer
    assert answer.citations
    assert answer.verification.supported
    assert answer.relevance == "CAN_ANSWER"
    assert answer.model == "local-extractive"
    assert answer.embedding_model == "test:embeddings"
    assert answer.agent_framework == "crewai"


def test_pipeline_refuses_unrelated_question() -> None:
    pipeline = _pipeline_from_example()

    answer = pipeline.ask("What is the company's stock dividend in 2027?")

    assert answer.relevance == "NO_MATCH"
    assert "do not appear to contain enough evidence" in answer.answer
    assert not answer.citations

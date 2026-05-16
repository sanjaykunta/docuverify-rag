from pathlib import Path

from docuverify_rag.pipeline import DocuVerifyPipeline


EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "acme_sustainability.txt"


def test_pipeline_returns_cited_supported_answer() -> None:
    pipeline = DocuVerifyPipeline.from_files([str(EXAMPLE)], chunk_size=70, overlap=10, use_llm=False)

    answer = pipeline.ask("What was the Northstar facility uptime?")

    assert "99.93 percent uptime" in answer.answer
    assert answer.citations
    assert answer.verification.supported
    assert answer.relevance == "CAN_ANSWER"
    assert answer.model == "local-extractive"


def test_pipeline_refuses_unrelated_question() -> None:
    pipeline = DocuVerifyPipeline.from_files([str(EXAMPLE)], chunk_size=70, overlap=10, use_llm=False)

    answer = pipeline.ask("What is the company's stock dividend in 2027?")

    assert answer.relevance == "NO_MATCH"
    assert "do not appear to contain enough evidence" in answer.answer
    assert not answer.citations

from docuverify_rag.app import _format_answer


def test_format_answer_preserves_structured_markdown() -> None:
    answer = """Here are the AI projects:

* **Multi-Agent Coding Assistant** [resume.docx#chunk-004]
  * **Technologies:** LangGraph, Gemini, RAG [resume.docx#chunk-004]
* **AI Meeting Assistant** [resume.docx#chunk-005]
  * **Technologies:** Whisper, Gradio [resume.docx#chunk-005]
"""

    assert _format_answer(answer) == answer


def test_format_answer_splits_dense_cited_sentences() -> None:
    answer = "First claim [doc#chunk-001]. Second claim [doc#chunk-002]."

    assert _format_answer(answer) == (
        "1. First claim.\n"
        "   - Source: `doc#chunk-001`\n\n"
        "2. Second claim.\n"
        "   - Source: `doc#chunk-002`"
    )

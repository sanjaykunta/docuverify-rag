from __future__ import annotations

import os
import re

from docuverify_rag.pipeline import DocuVerifyPipeline


def answer_question(files: list[str], question: str) -> str:
    if not files:
        return "Upload at least one document."
    if not question.strip():
        return "Ask a question."

    pipeline = DocuVerifyPipeline.from_files(files)
    answer = pipeline.ask(question)
    answer_body = _format_answer(answer.answer)
    citations = "\n".join(f"- `{citation}`" for citation in answer.citations) or "- None"
    unsupported = "\n".join(f"- {claim}" for claim in answer.verification.unsupported_claims) or "- None"
    warning = (
        "\n\n> Gemini could not complete this request, so DocuVerify used local extraction. "
        "Check your Gemini quota, billing, or model access.\n"
        if answer.provider_error
        else ""
    )
    verification_warning = (
        f"\n\n> {answer.verification.warning}\n"
        if answer.verification.warning
        else ""
    )

    return (
        f"## Answer\n\n{answer_body}\n\n"
        f"{warning}"
        f"## Verification\n"
        f"| Check | Result |\n"
        f"| --- | --- |\n"
        f"| Relevance | `{answer.relevance}` |\n"
        f"| Agents | `{answer.agent_framework}` |\n"
        f"| Model | `{answer.model}` |\n"
        f"| Embeddings | `{answer.embedding_model}` |\n"
        f"| Supported | `{answer.verification.supported}` |\n"
        f"| Confidence | `{answer.verification.confidence}` |\n\n"
        f"{verification_warning}"
        f"## Citations\n{citations}\n\n"
        f"## Unsupported Claims\n{unsupported}"
    )


def _format_answer(text: str) -> str:
    if _looks_like_structured_markdown(text):
        return text

    claims = _split_cited_claims(text)
    if not claims:
        return text

    formatted: list[str] = []
    for index, (claim, citation) in enumerate(claims, start=1):
        formatted.append(f"{index}. {claim}")
        if citation:
            formatted.append(f"   - Source: `{citation}`")
        formatted.append("")
    return "\n".join(formatted).strip()


def _looks_like_structured_markdown(text: str) -> bool:
    bullet_lines = [
        line
        for line in text.splitlines()
        if re.match(r"\s*(?:[-*]|\d+\.)\s+", line)
    ]
    return len(bullet_lines) >= 2


def _split_cited_claims(text: str) -> list[tuple[str, str]]:
    pattern = re.compile(r"\s*(.*?)(?:\s*\[([^\]]+)\])([.!?])(?=\s|$)")
    claims: list[tuple[str, str]] = []
    for match in pattern.finditer(text):
        claim = " ".join(match.group(1).split())
        citation = match.group(2).strip()
        punctuation = match.group(3)
        if claim:
            claims.append((f"{claim}{punctuation}", citation))
    return claims


def main() -> None:
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install UI support with: pip install -e '.[ui]'") from exc

    css = """
    .docuverify-output {
        line-height: 1.65;
    }
    .docuverify-output ol {
        padding-left: 1.5rem;
    }
    .docuverify-output li {
        margin-bottom: 0.6rem;
    }
    .docuverify-output table {
        margin-top: 0.75rem;
    }
    """

    with gr.Blocks(title="DocuVerify", css=css) as demo:
        gr.Markdown("# DocuVerify")
        gr.Markdown("Upload documents, ask a question, and get a verified answer with citations.")
        files = gr.File(
            label="Documents",
            file_count="multiple",
            file_types=[".txt", ".md", ".pdf", ".docx"],
            type="filepath",
        )
        question = gr.Textbox(label="Question", placeholder="What did the document say about uptime?")
        submit = gr.Button("Ask", variant="primary")
        output = gr.Markdown(elem_classes=["docuverify-output"])
        submit.click(answer_question, inputs=[files, question], outputs=output)

    demo.launch(server_name="127.0.0.1", server_port=7860, show_api=False)


if __name__ == "__main__":
    main()

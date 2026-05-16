from __future__ import annotations

from sourceguard_rag.pipeline import SourceGuardPipeline


def answer_question(files: list[str], question: str) -> str:
    if not files:
        return "Upload at least one document."
    if not question.strip():
        return "Ask a question."

    pipeline = SourceGuardPipeline.from_files(files)
    answer = pipeline.ask(question)
    citations = "\n".join(f"- {citation}" for citation in answer.citations) or "- None"
    unsupported = "\n".join(f"- {claim}" for claim in answer.verification.unsupported_claims) or "- None"

    return (
        f"## Answer\n{answer.answer}\n\n"
        f"## Verification\n"
        f"- Relevance: {answer.relevance}\n"
        f"- Supported: {answer.verification.supported}\n"
        f"- Confidence: {answer.verification.confidence}\n\n"
        f"## Citations\n{citations}\n\n"
        f"## Unsupported Claims\n{unsupported}"
    )


def main() -> None:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install UI support with: pip install -e '.[ui]'") from exc

    with gr.Blocks(title="SourceGuard RAG") as demo:
        gr.Markdown("# SourceGuard RAG")
        gr.Markdown("Upload documents, ask a question, and get a verified answer with citations.")
        files = gr.File(
            label="Documents",
            file_count="multiple",
            file_types=[".txt", ".md", ".pdf", ".docx"],
            type="filepath",
        )
        question = gr.Textbox(label="Question", placeholder="What did the document say about uptime?")
        submit = gr.Button("Ask", variant="primary")
        output = gr.Markdown()
        submit.click(answer_question, inputs=[files, question], outputs=output)

    demo.launch(server_name="127.0.0.1", server_port=7860)


if __name__ == "__main__":
    main()

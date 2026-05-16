# SourceGuard RAG

SourceGuard RAG is a resume-ready, local-first multi-agent retrieval system for answering questions over documents with citations and a verification pass. It is inspired by agentic RAG patterns: retrieve evidence, draft an answer, verify every claim against the retrieved sources, and correct unsupported output before returning it.

Unlike a plain chatbot wrapper, SourceGuard emphasizes grounded answers. The default implementation is deterministic and runs without API keys, which makes it easy to test, demo, and extend with an LLM later.

## Highlights

- Hybrid retrieval that blends BM25 keyword scoring with hashed vector similarity.
- Multi-agent pipeline with relevance checking, research, verification, and self-correction.
- Source-backed answers with chunk-level citations.
- Hallucination guardrails that flag or remove unsupported claims.
- CLI for fast demos and an optional Gradio app for a web UI.
- Unit tests covering retrieval quality and verification behavior.

## Architecture

```mermaid
flowchart LR
    A[Documents] --> B[Loader]
    B --> C[Chunker]
    C --> D[Hybrid Retriever]
    D --> E[Relevance Agent]
    E --> F[Research Agent]
    F --> G[Verification Agent]
    G --> H{Supported?}
    H -- yes --> I[Cited Answer]
    H -- no --> J[Self-Correction]
    J --> G
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ui]"
pytest
```

Ask a question from the sample document:

```bash
sourceguard ask "What was the Northstar facility uptime?" examples/acme_sustainability.txt
```

Run the Gradio UI:

```bash
sourceguard-ui
```

## Example

```text
Question: What was the Northstar facility uptime?

Answer:
The Northstar facility reported 99.93 percent uptime during the 2025 reliability window. [acme_sustainability.txt#chunk-000]

Verification:
supported=true confidence=0.72
```

## Project Structure

```text
sourceguard-rag/
  src/sourceguard_rag/
    agents.py       # relevance, research, verification, correction agents
    chunking.py     # document chunking
    cli.py          # command line interface
    loaders.py      # text, markdown, PDF, and DOCX loading
    pipeline.py     # end-to-end orchestration
    retrieval.py    # BM25 + vector hybrid retriever
  tests/
  examples/
```

## Resume Bullets

- Built a multi-agent RAG application that combines BM25 and vector retrieval to answer document questions with source citations.
- Implemented a verification and self-correction loop that detects unsupported claims before responses are returned to users.
- Packaged the system as a tested Python project with CLI and Gradio interfaces for reproducible demos.

## Extending With an LLM

The default `ResearchAgent` is extractive so the project can run anywhere. To add an LLM, replace `ResearchAgent.draft()` with a model call that receives the retrieved chunks and returns cited claims. Keep the `VerificationAgent` unchanged so generated claims still have to pass grounding checks.

## License

MIT

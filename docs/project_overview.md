# Project Overview

## Project Title

DocuVerify: Multi-Agent Document QA With Verification

## Description

DocuVerify is an agentic RAG system that answers questions over documents using LangChain chunking, hybrid BM25/vector retrieval, optional Google Gemini synthesis, source citations, and a verification loop that removes unsupported claims.

## Capabilities

- Developed a Python multi-agent RAG pipeline with relevance classification, LangChain hybrid retrieval, Gemini answer synthesis, citation verification, and self-correction.
- Implemented LangChain `RecursiveCharacterTextSplitter`, `BM25Retriever`, vector similarity search, and `EnsembleRetriever` to support reproducible local document retrieval.
- Added a CLI, optional Gradio UI, sample document corpus, automated tests, and GitHub Actions CI for reproducible development workflows.

## Demo Commands

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ui,pdf,docx]"
pytest
docuverify ask "What was the Northstar facility uptime?" examples/acme_sustainability.txt
```

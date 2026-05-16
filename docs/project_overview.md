# Project Overview

## Project Title

DocuVerify: Multi-Agent Document QA With Verification

## Description

DocuVerify is an agentic RAG system that answers questions over documents using hybrid BM25/vector retrieval, optional Google Gemini synthesis, source citations, and a verification loop that removes unsupported claims.

## Capabilities

- Developed a Python multi-agent RAG pipeline with relevance classification, hybrid retrieval, Gemini answer synthesis, citation verification, and self-correction.
- Implemented dependency-light BM25 and hashed vector search to support reproducible local demos without requiring API keys or hosted vector databases.
- Added a CLI, optional Gradio UI, sample document corpus, automated tests, and GitHub Actions CI for reproducible development workflows.

## Demo Commands

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,ui,pdf,docx]"
pytest
docuverify ask "What was the Northstar facility uptime?" examples/acme_sustainability.txt
```

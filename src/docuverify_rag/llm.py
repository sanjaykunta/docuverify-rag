from __future__ import annotations

import os
import json
from pathlib import Path
from typing import Protocol
from urllib import parse, request
from urllib.error import HTTPError, URLError

from docuverify_rag.models import RetrievalResult


class LLMProvider(Protocol):
    name: str

    def synthesize(self, question: str, retrievals: list[RetrievalResult]) -> str:
        ...


class GeminiProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-2.0-flash",
    ) -> None:
        if not api_key:
            raise ValueError("Gemini API key is required")

        self.name = f"gemini:{model}"
        self.api_key = api_key
        self.model = model

    def synthesize(self, question: str, retrievals: list[RetrievalResult]) -> str:
        prompt = _build_rag_prompt(question, retrievals)
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{parse.quote(self.model)}:generateContent"
        )
        payload = json.dumps(
            {
                "contents": [
                    {
                        "parts": [
                            {
                                "text": prompt,
                            }
                        ]
                    }
                ]
            }
        ).encode("utf-8")
        req = request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
            method="POST",
        )

        try:
            with request.urlopen(req, timeout=45) as response:
                data = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API request failed with HTTP {exc.code}: {detail}") from exc
        except URLError as exc:
            raise RuntimeError(f"Gemini API request failed: {exc.reason}") from exc

        return _extract_text(data).strip()


def provider_from_env() -> LLMProvider | None:
    load_local_env()
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        return None

    model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    return GeminiProvider(api_key=api_key, model=model)


def load_local_env(path: str | Path = ".env") -> None:
    env_path = Path(path)
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _build_rag_prompt(question: str, retrievals: list[RetrievalResult]) -> str:
    evidence_blocks = []
    for index, result in enumerate(retrievals, start=1):
        evidence_blocks.append(
            "\n".join(
                [
                    f"Source {index}: {result.chunk.citation}",
                    result.chunk.text,
                ]
            )
        )

    evidence = "\n\n---\n\n".join(evidence_blocks)
    return f"""You are DocuVerify, a document question-answering assistant.

Answer the user's question using only the evidence below.

Rules:
- If the evidence does not answer the question, say that the documents do not contain enough evidence.
- Do not use outside knowledge.
- Prefer concise bullets for lists, comparisons, projects, skills, or timelines.
- For resume project questions, group the answer by project name and include technologies plus impact when available.
- Every factual claim must end with a citation in square brackets using the exact source id provided, for example [resume.docx#chunk-003].
- Do not invent citation ids.

Question:
{question}

Evidence:
{evidence}

Answer:"""


def _extract_text(data: dict) -> str:
    parts: list[str] = []
    for candidate in data.get("candidates", []):
        content = candidate.get("content", {})
        for part in content.get("parts", []):
            text = part.get("text")
            if text:
                parts.append(text)
    return "\n".join(parts)

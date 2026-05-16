from __future__ import annotations

import re
from pathlib import Path

from docuverify_rag.models import Document
from docuverify_rag.text import normalize


def load_document(path: str | Path) -> Document:
    file_path = Path(path)
    suffix = file_path.suffix.lower()

    if suffix in {".txt", ".md", ".markdown"}:
        text = file_path.read_text(encoding="utf-8")
    elif suffix == ".pdf":
        text = _load_pdf(file_path)
    elif suffix == ".docx":
        text = _load_docx(file_path)
    else:
        raise ValueError(f"Unsupported file type: {suffix or '<none>'}")

    return Document(
        source=file_path.name,
        text=normalize(_enrich_contact_text(text)),
        metadata={"path": str(file_path.resolve()), "suffix": suffix},
    )


def load_documents(paths: list[str | Path]) -> list[Document]:
    return [load_document(path) for path in paths]


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install PDF support with: pip install -e '.[pdf]'") from exc

    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def _load_docx(path: Path) -> str:
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise RuntimeError("Install DOCX support with: pip install -e '.[docx]'") from exc

    doc = DocxDocument(str(path))
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


def _enrich_contact_text(text: str) -> str:
    emails = sorted(set(re.findall(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text)))
    links = sorted(set(re.findall(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com)/[^\s|,;]+", text, flags=re.I)))
    phones = sorted(set(re.findall(r"(?:\+?1[\s.-]?)?(?:\(?\d{3}\)?[\s.-]?)\d{3}[\s.-]?\d{4}", text)))

    labels: list[str] = []
    if phones:
        labels.append(f"Phone number: {' | '.join(phones)}")
    if emails:
        labels.append(f"Email address: {' | '.join(emails)}")
    linkedin = [link for link in links if "linkedin.com" in link.lower()]
    github = [link for link in links if "github.com" in link.lower()]
    if linkedin:
        labels.append(f"LinkedIn link: {' | '.join(linkedin)}")
    if github:
        labels.append(f"GitHub link: {' | '.join(github)}")

    if not labels:
        return text
    return "Contact information. " + " ".join(labels) + "\n\n" + text

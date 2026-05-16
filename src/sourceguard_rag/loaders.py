from __future__ import annotations

from pathlib import Path

from sourceguard_rag.models import Document
from sourceguard_rag.text import normalize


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
        text=normalize(text),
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

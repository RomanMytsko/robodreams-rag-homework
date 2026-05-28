from __future__ import annotations

import csv
from pathlib import Path

from pypdf import PdfReader

from helpdesk_rag.documents import SourceDocument, stable_id
from helpdesk_rag.router import infer_route_from_path


def load_documents(data_dir: Path) -> list[SourceDocument]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    documents: list[SourceDocument] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.name.startswith("."):
            continue
        suffix = path.suffix.casefold()
        if suffix == ".md":
            documents.extend(_load_markdown(path, data_dir))
        elif suffix == ".csv":
            documents.extend(_load_csv(path, data_dir))
        elif suffix == ".pdf":
            documents.extend(_load_pdf(path, data_dir))
    return documents


def _relative_source(path: Path, data_dir: Path) -> str:
    return str(path.relative_to(data_dir))


def _load_markdown(path: Path, data_dir: Path) -> list[SourceDocument]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    source = _relative_source(path, data_dir)
    title = _first_markdown_heading(text) or path.stem.replace("_", " ").title()
    return [
        SourceDocument(
            text=text,
            metadata={
                "doc_id": stable_id(source),
                "source": source,
                "title": title,
                "doc_type": "markdown",
                "route": infer_route_from_path(source),
            },
        )
    ]


def _load_csv(path: Path, data_dir: Path) -> list[SourceDocument]:
    source = _relative_source(path, data_dir)
    documents: list[SourceDocument] = []
    with path.open(newline="", encoding="utf-8") as csvfile:
        reader = csv.DictReader(csvfile)
        for row_number, row in enumerate(reader, start=1):
            text = "\n".join(f"{key}: {value}" for key, value in row.items() if value)
            if not text.strip():
                continue
            row_source = f"{source}#row-{row_number}"
            documents.append(
                SourceDocument(
                    text=text,
                    metadata={
                        "doc_id": stable_id(row_source),
                        "source": row_source,
                        "title": row.get("title") or f"{path.stem} row {row_number}",
                        "doc_type": "csv",
                        "route": row.get("route") or infer_route_from_path(source),
                    },
                )
            )
    return documents


def _load_pdf(path: Path, data_dir: Path) -> list[SourceDocument]:
    source = _relative_source(path, data_dir)
    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(f"[page={page_number}]\n{page_text}")
    text = "\n\n".join(pages).strip()
    if not text:
        return []
    return [
        SourceDocument(
            text=text,
            metadata={
                "doc_id": stable_id(source),
                "source": source,
                "title": path.stem.replace("_", " ").title(),
                "doc_type": "pdf",
                "route": infer_route_from_path(source),
            },
        )
    ]


def _first_markdown_heading(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("# "):
            return line.removeprefix("# ").strip()
    return None

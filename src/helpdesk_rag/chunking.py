from __future__ import annotations

import re

from helpdesk_rag.documents import DocumentChunk, SourceDocument, clean_metadata, stable_id


def chunk_documents(
    documents: list[SourceDocument],
    *,
    chunk_chars: int,
    chunk_overlap: int,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for document in documents:
        for chunk_index, text in enumerate(split_text(document.text, chunk_chars, chunk_overlap)):
            metadata = dict(document.metadata)
            metadata["chunk_index"] = chunk_index
            chunk_id = stable_id(metadata.get("source", ""), chunk_index, text)
            chunks.append(
                DocumentChunk(
                    id=chunk_id,
                    text=text,
                    metadata=clean_metadata(metadata),
                )
            )
    return chunks


def split_text(text: str, chunk_chars: int, chunk_overlap: int) -> list[str]:
    if chunk_chars <= 0:
        raise ValueError("chunk_chars must be positive")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must be non-negative")
    if chunk_overlap >= chunk_chars:
        raise ValueError("chunk_overlap must be smaller than chunk_chars")

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[str] = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            chunks.extend(_split_long_text(paragraph, chunk_chars, chunk_overlap))
            continue

        candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
        if len(candidate) <= chunk_chars:
            current = candidate
        else:
            chunks.append(current.strip())
            current = _overlap_prefix(current, chunk_overlap, paragraph)

    if current:
        chunks.append(current.strip())
    return chunks


def _split_long_text(text: str, chunk_chars: int, chunk_overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_chars, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - chunk_overlap)
    return [chunk for chunk in chunks if chunk]


def _overlap_prefix(previous: str, chunk_overlap: int, paragraph: str) -> str:
    if chunk_overlap == 0:
        return paragraph
    overlap = previous[-chunk_overlap:].strip()
    if overlap:
        return f"{overlap}\n\n{paragraph}".strip()
    return paragraph

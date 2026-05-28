from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.api.models.Collection import Collection
from openai import OpenAI

from helpdesk_rag.chunking import chunk_documents
from helpdesk_rag.config import Settings
from helpdesk_rag.documents import DocumentChunk
from helpdesk_rag.loaders import load_documents


@dataclass(frozen=True)
class IndexStats:
    documents: int
    chunks: int
    collection: str


class OpenAIEmbeddingClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client = OpenAI(api_key=settings.require_openai_key())

    def embed_texts(self, texts: list[str], batch_size: int = 96) -> list[list[float]]:
        embeddings: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response = self._client.embeddings.create(
                model=self._settings.embedding_model,
                input=batch,
            )
            embeddings.extend(item.embedding for item in response.data)
        return embeddings


def get_collection(settings: Settings, *, reset: bool = False) -> Collection:
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    if reset:
        try:
            client.delete_collection(settings.collection_name)
        except Exception:
            pass
    return client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(settings: Settings, *, reset: bool = False) -> IndexStats:
    documents = load_documents(settings.data_dir)
    chunks = chunk_documents(
        documents,
        chunk_chars=settings.chunk_chars,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise RuntimeError(f"No indexable documents found in {settings.data_dir}")

    embedding_client = OpenAIEmbeddingClient(settings)
    collection = get_collection(settings, reset=reset)
    _upsert_chunks(collection, embedding_client, chunks)
    return IndexStats(
        documents=len(documents),
        chunks=len(chunks),
        collection=settings.collection_name,
    )


def _upsert_chunks(
    collection: Collection,
    embedding_client: OpenAIEmbeddingClient,
    chunks: list[DocumentChunk],
) -> None:
    embeddings = embedding_client.embed_texts([chunk.text for chunk in chunks])
    collection.upsert(
        ids=[chunk.id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=[chunk.metadata for chunk in chunks],
        embeddings=embeddings,
    )

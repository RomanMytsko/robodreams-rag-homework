from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI

from helpdesk_rag.config import Settings
from helpdesk_rag.indexer import OpenAIEmbeddingClient, get_collection
from helpdesk_rag.router import RouteDecision, route_query


SYSTEM_PROMPT = """Ти внутрішній IT Service Desk асистент.
Відповідай українською мовою.
Використовуй лише інформацію з блоку КОНТЕКСТ.
Якщо відповіді немає в КОНТЕКСТІ, прямо скажи, що в базі знань немає достатньої інформації.
Не додавай факти зі своїх загальних знань.
Наприкінці відповіді додай блок "Джерела:".
Якщо відповідь знайдена в контексті, перелічуй лише використані джерела у форматі [source=...].
Якщо відповіді немає в контексті, напиши в блоці джерел: релевантних джерел немає.
"""


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    source: str
    title: str
    route: str
    distance: float | None


@dataclass(frozen=True)
class RagAnswer:
    answer: str
    route: RouteDecision
    chunks: list[RetrievedChunk]

    @property
    def sources(self) -> list[str]:
        seen: set[str] = set()
        sources: list[str] = []
        for chunk in self.chunks:
            if chunk.source not in seen:
                sources.append(chunk.source)
                seen.add(chunk.source)
        return sources


class RagPipeline:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._chat_client = OpenAI(api_key=settings.require_openai_key())
        self._embedding_client = OpenAIEmbeddingClient(settings)
        self._collection = get_collection(settings)

    def answer(
        self,
        question: str,
        *,
        history: list[dict[str, str]] | None = None,
    ) -> RagAnswer:
        route = route_query(question)
        chunks = self.retrieve(question, route=route.route)
        if route.route and not chunks:
            chunks = self.retrieve(question, route=None)

        if not chunks:
            return RagAnswer(
                answer=(
                    "У базі знань немає достатньої інформації для відповіді.\n\n"
                    "Джерела: немає релевантних джерел."
                ),
                route=route,
                chunks=[],
            )

        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        if history:
            messages.extend(history[-self._settings.retrieval_k * 2 :])
        messages.append(
            {
                "role": "user",
                "content": _build_user_prompt(question, chunks),
            }
        )
        response = self._chat_client.chat.completions.create(
            model=self._settings.chat_model,
            messages=messages,
            temperature=0.1,
        )
        answer = response.choices[0].message.content or ""
        return RagAnswer(answer=answer.strip(), route=route, chunks=chunks)

    def retrieve(self, question: str, *, route: str | None) -> list[RetrievedChunk]:
        query_embedding = self._embedding_client.embed_texts([question])[0]
        query_kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": self._settings.retrieval_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if route:
            query_kwargs["where"] = {"route": route}
        result = self._collection.query(**query_kwargs)
        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        chunks: list[RetrievedChunk] = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            metadata = metadata or {}
            chunks.append(
                RetrievedChunk(
                    text=text,
                    source=str(metadata.get("source", "unknown")),
                    title=str(metadata.get("title", "Untitled")),
                    route=str(metadata.get("route", "general")),
                    distance=float(distance) if distance is not None else None,
                )
            )
        return chunks


def _build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    context_parts = []
    for index, chunk in enumerate(chunks, start=1):
        context_parts.append(
            "\n".join(
                [
                    f"[chunk={index}]",
                    f"[source={chunk.source}]",
                    f"[title={chunk.title}]",
                    f"[route={chunk.route}]",
                    chunk.text,
                ]
            )
        )

    context = "\n\n---\n\n".join(context_parts)
    return f"""КОНТЕКСТ:
{context}

ПИТАННЯ:
{question}

Дай коротку, практичну відповідь тільки з контексту."""

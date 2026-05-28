from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _path_from_env(name: str, default: str) -> Path:
    value = os.getenv(name, default)
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _int_from_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    telegram_bot_token: str | None
    chat_model: str
    embedding_model: str
    data_dir: Path
    chroma_dir: Path
    collection_name: str
    retrieval_k: int
    chunk_chars: int
    chunk_overlap: int
    chat_history_db: Path

    def require_openai_key(self) -> str:
        if not self.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or export it.")
        return self.openai_api_key

    def require_telegram_token(self) -> str:
        if not self.telegram_bot_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not set. Add it to .env or export it.")
        return self.telegram_bot_token


def load_settings() -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        telegram_bot_token=os.getenv("TELEGRAM_BOT_TOKEN"),
        chat_model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4.1-mini"),
        embedding_model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        data_dir=_path_from_env("RAG_DATA_DIR", "data"),
        chroma_dir=_path_from_env("CHROMA_DIR", ".chroma"),
        collection_name=os.getenv("CHROMA_COLLECTION", "it_support_knowledge_base"),
        retrieval_k=_int_from_env("RETRIEVAL_K", 5),
        chunk_chars=_int_from_env("CHUNK_CHARS", 900),
        chunk_overlap=_int_from_env("CHUNK_OVERLAP", 150),
        chat_history_db=_path_from_env("CHAT_HISTORY_DB", ".chat_history.sqlite3"),
    )

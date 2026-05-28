from __future__ import annotations

import sqlite3
from pathlib import Path


class SQLiteChatHistory:
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def add(self, chat_id: int | str, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported history role: {role}")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_messages(chat_id, role, content)
                VALUES (?, ?, ?)
                """,
                (str(chat_id), role, content),
            )

    def recent(self, chat_id: int | str, limit: int = 6) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content
                FROM chat_messages
                WHERE chat_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(chat_id), limit),
            ).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def clear(self, chat_id: int | str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chat_messages WHERE chat_id = ?", (str(chat_id),))

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

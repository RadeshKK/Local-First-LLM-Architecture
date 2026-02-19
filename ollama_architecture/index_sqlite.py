from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

from .ollama_client import OllamaClient


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class ChunkRecord:
    id: int
    document_id: str
    document_title: str
    text: str


class SqliteIndex:
    """
    Very small, simple chunk+embedding store using SQLite.
    Suitable for a personal library of PDFs (textbooks, notes).
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    metadata_json TEXT
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    chunk_id INTEGER PRIMARY KEY,
                    vector_json TEXT NOT NULL,
                    FOREIGN KEY (chunk_id) REFERENCES chunks(id) ON DELETE CASCADE
                );
                """
            )
            conn.commit()

    def add_document_with_chunks(
        self,
        *,
        document_id: str,
        title: str,
        metadata_json: str,
        chunks: Iterable[str],
        embedder: OllamaClient,
        embed_model: str,
    ) -> None:
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO documents (id, title, metadata_json)
                VALUES (?, ?, ?);
                """,
                (document_id, title, metadata_json),
            )
            for chunk_text in chunks:
                chunk_text = chunk_text.strip()
                if not chunk_text:
                    continue
                cur.execute(
                    "INSERT INTO chunks (document_id, text) VALUES (?, ?);",
                    (document_id, chunk_text),
                )
                chunk_id = cur.lastrowid
                vec = embedder.embeddings(model=embed_model, text=chunk_text)
                cur.execute(
                    "INSERT INTO embeddings (chunk_id, vector_json) VALUES (?, ?);",
                    (chunk_id, json.dumps(vec)),
                )
            conn.commit()

    def top_k_for_query(
        self,
        *,
        query: str,
        k: int,
        embedder: OllamaClient,
        embed_model: str,
    ) -> List[ChunkRecord]:
        q_vec = embedder.embeddings(model=embed_model, text=query)
        with self._connect() as conn:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT c.id, c.document_id, c.text, d.title, e.vector_json
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                JOIN embeddings e ON e.chunk_id = c.id;
                """
            )
            scored: List[Tuple[float, sqlite3.Row]] = []
            for row in cur.fetchall():
                vec = json.loads(row["vector_json"])
                score = _cosine(q_vec, vec)
                scored.append((score, row))

        scored.sort(key=lambda t: t[0], reverse=True)
        top_rows = [row for score, row in scored[:k] if score > 0.0]
        out: List[ChunkRecord] = []
        for row in top_rows:
            out.append(
                ChunkRecord(
                    id=int(row["id"]),
                    document_id=str(row["document_id"]),
                    document_title=str(row["title"]),
                    text=str(row["text"]),
                )
            )
        return out


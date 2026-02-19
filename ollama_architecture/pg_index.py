from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, DateTime, ForeignKey, String, Text, create_engine, select, text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker

from .ollama_client import OllamaClient


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    title: Mapped[str] = mapped_column(String(512))
    storage_path: Mapped[str] = mapped_column(String(1024))
    meta_json: Mapped[Dict[str, Any]] = mapped_column("metadata", JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    chunks: Mapped[List["ChunkRow"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class ChunkRow(Base):
    __tablename__ = "chunks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    document_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    text: Mapped[str] = mapped_column(Text)
    embedding: Mapped[List[float]] = mapped_column(Vector())
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

    document: Mapped[DocumentRow] = relationship(back_populates="chunks")


@dataclass
class RetrievedChunk:
    document_title: str
    text: str
    storage_path: str


class PostgresIndex:
    """
    Postgres-backed index using pgvector for fast similarity search.

    Notes:
    - Vector dimensionality is inferred from the first embedding inserted.
    - Use the same embedding model at ingest + query time.
    """

    def __init__(self, database_url: str, *, ollama: OllamaClient, embed_model: str) -> None:
        self.database_url = database_url
        self.ollama = ollama
        self.embed_model = embed_model

        self.engine = create_engine(database_url, pool_pre_ping=True)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def ensure_schema(self) -> None:
        # Ensure pgvector extension exists (requires pgvector-enabled image, which we'll use in compose).
        with self.engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
        Base.metadata.create_all(self.engine)

    def add_pdf_document(
        self,
        *,
        user_id: str,
        title: str,
        storage_path: str,
        metadata: Optional[Dict[str, Any]] = None,
        chunks: Iterable[str],
    ) -> uuid.UUID:
        metadata = metadata or {}
        with self.SessionLocal() as s:
            doc = DocumentRow(user_id=user_id, title=title, storage_path=storage_path, meta_json=metadata)
            s.add(doc)
            s.flush()

            for chunk_text in chunks:
                chunk_text = (chunk_text or "").strip()
                if not chunk_text:
                    continue
                emb = self.ollama.embeddings(model=self.embed_model, text=chunk_text)
                s.add(ChunkRow(document_id=doc.id, text=chunk_text, embedding=emb))

            s.commit()
            return doc.id

    def top_k(
        self,
        *,
        user_id: str,
        query: str,
        k: int = 10,
    ) -> List[RetrievedChunk]:
        q_emb = self.ollama.embeddings(model=self.embed_model, text=query)

        with self.SessionLocal() as s:
            # cosine_distance returns smaller = closer. Order ASC.
            stmt = (
                select(ChunkRow, DocumentRow)
                .join(DocumentRow, DocumentRow.id == ChunkRow.document_id)
                .where(DocumentRow.user_id == user_id)
                .order_by(ChunkRow.embedding.cosine_distance(q_emb))
                .limit(k)
            )
            rows = s.execute(stmt).all()

        out: List[RetrievedChunk] = []
        for chunk, doc in rows:
            out.append(
                RetrievedChunk(
                    document_title=doc.title,
                    text=chunk.text,
                    storage_path=doc.storage_path,
                )
            )
        return out


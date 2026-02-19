from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List

from .datasources import PdfFolderDataSource, Document
from .engines import NotesEngine, NotesEngineConfig
from .index_sqlite import SqliteIndex
from .ollama_client import OllamaClient


def _chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 200) -> Iterable[str]:
    text = text.replace("\r\n", "\n")
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end]
        if chunk.strip():
            yield chunk
        if end == n:
            break
        start = end - overlap


def cmd_ingest_pdfs(args: argparse.Namespace) -> None:
    pdf_dir = Path(args.pdf_dir)
    db_path = Path(args.db)
    embed_model: str = args.embed_model

    ds = PdfFolderDataSource(pdf_dir)
    client = OllamaClient()
    index = SqliteIndex(db_path)

    for doc in ds.iter_documents():
        chunks = list(_chunk_text(doc.content))
        meta = json.dumps(doc.metadata, ensure_ascii=False)
        index.add_document_with_chunks(
            document_id=doc.id,
            title=doc.title,
            metadata_json=meta,
            chunks=chunks,
            embedder=client,
            embed_model=embed_model,
        )
        print(f"Ingested {doc.title} with {len(chunks)} chunks")


def cmd_notes(args: argparse.Namespace) -> None:
    db_path = Path(args.db)
    topic: str = args.topic
    llm_model: str = args.model
    embed_model: str = args.embed_model
    max_chunks: int = args.max_chunks

    index = SqliteIndex(db_path)
    client = OllamaClient()
    engine = NotesEngine(
        index=index,
        client=client,
        config=NotesEngineConfig(
            llm_model=llm_model,
            embed_model=embed_model,
            max_chunks=max_chunks,
        ),
    )
    notes = engine.notes_for_topic(topic)
    print(notes)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m ollama_architecture",
        description="Local Ollama architecture with PDF textbooks + notes engine (Mistral-7B).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    p_ing = sub.add_parser("ingest-pdfs", help="Ingest a folder of PDF textbooks into a SQLite index.")
    p_ing.add_argument("--pdf-dir", required=True, help="Folder containing PDF textbooks.")
    p_ing.add_argument("--db", required=True, help="Path to SQLite index file.")
    p_ing.add_argument(
        "--embed-model",
        default="nomic-embed-text",
        help="Ollama model to use for embeddings (default: nomic-embed-text).",
    )
    p_ing.set_defaults(func=cmd_ingest_pdfs)

    p_notes = sub.add_parser(
        "notes",
        help="Generate structured notes for a given topic using the ingested PDFs.",
    )
    p_notes.add_argument("--db", required=True, help="Path to SQLite index file.")
    p_notes.add_argument(
        "--model",
        default="mistral",
        help="Ollama chat/generate model to use for notes (default: mistral).",
    )
    p_notes.add_argument(
        "--embed-model",
        default="nomic-embed-text",
        help="Embedding model used at ingestion time (default: nomic-embed-text).",
    )
    p_notes.add_argument(
        "--max-chunks",
        type=int,
        default=12,
        help="Max retrieved chunks to feed into the notes engine.",
    )
    p_notes.add_argument("topic", help="Topic you want notes for (e.g. 'Fourier series basics').")
    p_notes.set_defaults(func=cmd_notes)

    return p


def main(argv: List[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(argv)
    func = getattr(args, "func", None)
    if func is None:
        parser.print_help()
        return
    func(args)


if __name__ == "__main__":
    main()


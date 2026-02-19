from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .datasources import extract_pdf_text
from .engines import NotesEngine, NotesEngineConfig
from .ollama_client import OllamaClient, OllamaError
from .pg_index import PostgresIndex


def _chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 200) -> List[str]:
    text = (text or "").replace("\r\n", "\n")
    out: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + max_chars, n)
        chunk = text[start:end].strip()
        if chunk:
            out.append(chunk)
        if end == n:
            break
        start = max(end - overlap, 0)
    return out


def _storage_dir() -> Path:
    return Path(os.getenv("STORAGE_DIR", "/storage")).resolve()


def _ollama_client() -> OllamaClient:
    return OllamaClient(
        base_url=os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
        timeout_s=float(os.getenv("OLLAMA_TIMEOUT_S", "600")),  # 10 minutes for long generations
    )


def _index() -> PostgresIndex:
    db_url = os.environ.get("DATABASE_URL")
    if not db_url:
        raise RuntimeError("DATABASE_URL env var is required")
    embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")
    idx = PostgresIndex(database_url=db_url, ollama=_ollama_client(), embed_model=embed_model)
    idx.ensure_schema()
    return idx


app = FastAPI(title="Ollama Notes Service", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files
static_dir = Path(__file__).parent.parent / "static"
if static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def root():
    """Serve the HTML UI."""
    index_file = Path(__file__).parent.parent / "static" / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"message": "Ollama Notes Service API", "docs": "/docs"}


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}

@app.on_event("startup")
def _startup() -> None:
    app.state.client = _ollama_client()
    app.state.index = _index()
    app.state.llm_model = os.getenv("LLM_MODEL", "mistral")
    app.state.embed_model = os.getenv("EMBED_MODEL", "nomic-embed-text")


class UploadResponse(BaseModel):
    document_ids: List[str]


@app.post("/v1/documents/upload", response_model=UploadResponse)
async def upload_pdfs(
    user_id: str,
    files: List[UploadFile] = File(...),
) -> UploadResponse:
    if not user_id or len(user_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid user_id")

    base = _storage_dir() / user_id
    base.mkdir(parents=True, exist_ok=True)

    idx: PostgresIndex = app.state.index

    doc_ids: List[str] = []
    for f in files:
        if not f.filename or not f.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Only .pdf files supported (got {f.filename!r})")

        file_id = uuid.uuid4().hex
        safe_name = Path(f.filename).name
        dest = base / f"{file_id}__{safe_name}"

        content = await f.read()
        dest.write_bytes(content)

        text = extract_pdf_text(dest)
        if not text.strip():
            raise HTTPException(status_code=400, detail=f"Could not extract text from {f.filename!r}")

        chunks = _chunk_text(text)
        if not chunks:
            raise HTTPException(status_code=400, detail=f"No chunks extracted from {f.filename!r}")

        doc_uuid = idx.add_pdf_document(
            user_id=user_id,
            title=Path(f.filename).stem,
            storage_path=str(dest),
            metadata={"original_filename": f.filename},
            chunks=chunks,
        )
        doc_ids.append(str(doc_uuid))

    return UploadResponse(document_ids=doc_ids)


class NotesRequest(BaseModel):
    user_id: str = Field(..., max_length=128)
    topic: str = Field(..., min_length=2, max_length=400)
    max_chunks: int = Field(8, ge=1, le=30)  # Reduced default to avoid context window limits


class NotesResponse(BaseModel):
    notes: str
    sources: List[str]


@app.post("/v1/notes", response_model=NotesResponse)
def notes(req: NotesRequest) -> NotesResponse:
    idx: PostgresIndex = app.state.index
    client: OllamaClient = app.state.client
    llm_model: str = app.state.llm_model

    retrieved = idx.top_k(user_id=req.user_id, query=req.topic, k=req.max_chunks)
    if not retrieved:
        raise HTTPException(status_code=404, detail="No relevant chunks found for this user/topic")

    engine = NotesEngine(
        index=object(),
        client=client,
        config=NotesEngineConfig(
            llm_model=llm_model,
            embed_model=app.state.embed_model,
            max_chunks=req.max_chunks,
        ),
    )

    chunk_like = [type("C", (), {"document_title": r.document_title, "text": r.text})() for r in retrieved]

    try:
        out = engine.notes_from_chunks(topic=req.topic, chunks=chunk_like)
    except OllamaError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e

    sources = sorted({r.document_title for r in retrieved})
    return NotesResponse(notes=out, sources=sources)


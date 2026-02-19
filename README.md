# Ollama local architecture: DataSources + Task Engines (Mistral-7B)

This repo is a minimal, **local-first** architecture for:

- plugging in a **DataSource** (folder of files today; easy to add more)
- building an **index** (SQLite) for retrieval
- running multiple **task engines** (QA/RAG, summarization, JSON extraction)
- using **Ollama** locally with **Mistral-7B** for generation

It uses only the Python standard library and Ollama's local HTTP API.

## Prereqs

- Install Ollama and start it (it listens on `http://localhost:11434`).
- Pull the model(s):

```bash
ollama pull mistral
ollama pull nomic-embed-text
```

Notes:
- `mistral` in Ollama is the common Mistral-7B instruct model.
- For retrieval embeddings, an embedding model is recommended (default here: `nomic-embed-text`).

## Quick start

From this repo root:

## Service mode (FastAPI + Docker + Postgres + Ollama)

This matches the architecture:

User → HTTPS LB → FastAPI → Ollama(Mistral) → PostgreSQL(pgvector) → Storage(PDFs)

### Run the stack

```bash
docker compose up -d --build
```

Pull models inside the Ollama container (once):

```bash
docker exec -it ollama_architecture-ollama-1 ollama pull mistral
docker exec -it ollama_architecture-ollama-1 ollama pull nomic-embed-text
```

Health check:

```bash
curl http://localhost:8000/health
```

### Web UI (Recommended)

Open your browser and navigate to:

```
http://localhost:8000
```

You'll see a beautiful web interface where you can:
- **Upload PDFs**: Select multiple textbook PDFs and upload them
- **Generate Notes**: Enter any topic and get AI-generated structured notes

The UI handles all API calls automatically - no need to use curl commands!

### API Endpoints (Alternative to Web UI)

### Upload PDFs (your textbooks)

```bash
curl -X POST "http://localhost:8000/v1/documents/upload?user_id=demo" ^
  -F "files=@D:\Books\Textbooks\math.pdf" ^
  -F "files=@D:\Books\Textbooks\physics.pdf"
```

### Generate notes for a topic

```bash
curl -X POST "http://localhost:8000/v1/notes" ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"demo\",\"topic\":\"Fourier Transform basics\",\"max_chunks\":12}"
```

### 1) Ingest a datasource (folder of files)

```bash
python -m ollama_architecture ingest --source ./data --db ./index.sqlite
```

### 2) Ask questions (RAG QA)

```bash
python -m ollama_architecture qa --db ./index.sqlite "What is this dataset about?"
```

### 3) Summarize text (direct generation)

```bash
echo "long text..." | python -m ollama_architecture summarize
```

### 4) Extract structured JSON

```bash
echo "Email thread..." | python -m ollama_architecture extract --schema simple_contact
```

## Design (what to extend)

- **DataSources** live in `ollama_architecture/datasources/`
  - Implement `DataSource.iter_documents()` to add: S3, Postgres, SharePoint, etc.
- **Index** lives in `ollama_architecture/index_sqlite.py`
  - Stores chunks + embeddings in SQLite for small/medium corpora.
- **Engines** live in `ollama_architecture/engines/`
  - Each engine is an isolated "task engine" that uses the same `OllamaClient`.

## Tips

- If you want *everything* to use Mistral only, you can pass `--embed-model mistral` during ingest/search.
  - Retrieval quality is usually better with an embedding model, but it's optional.


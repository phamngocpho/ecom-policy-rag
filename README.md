# ecom-policy-rag

Vietnamese e-commerce policy Q&A chatbot built with a pure-Python hybrid RAG and reranking pipeline (no LangChain).

## Architecture

1. **Ingestion (`src/ecom_rag/ingestion/`)**: Loads `.pdf`, `.docx`, `.txt`, and `.md` policy documents, reads optional sidecar metadata (`.meta.json`), splits legal text by Chapter / Article / Clause using `configs/chunking_rules.json`, generates dense embeddings (`BAAI/bge-m3` locally or Gemini `gemini-embedding-001` via API), and upserts chunks into Qdrant.
2. **Retrieval (`src/ecom_rag/retrieval/`)**: Combines dense cosine search (Qdrant) and sparse BM25 search via Reciprocal Rank Fusion (top 30), then reranks candidates (`BAAI/bge-reranker-v2-m3` locally, Jina AI `jina-reranker-v3.5` via API, or disabled with `none`) to keep top 5. After relevance scoring, a small authority blend prefers law over decree, circular, and platform policy, and prefers `active` over `amended` over `expired`. Filtering by `effective_status=active` still includes `amended` documents, because they remain partly in force. A missing `effective_date` does not count as newer.
3. **Generation (`src/ecom_rag/generation/`)**: Uses an abstract `LLMClient` supporting Anthropic (`anthropic`) and OpenAI-compatible providers (`xai`, `groq`, `openai`, `openai_compatible`). Supports multi-turn conversation history with token-saving sliding-window compaction and standalone query rewriting, strict source citation filtering, abstention when context is insufficient, and a configurable reference disclaimer in `configs/prompts.json`.
4. **API & Web UI (`src/ecom_rag/api/`)**: FastAPI service exposing `GET /` (built-in streaming chat UI), `GET /health`, `POST /ingest`, and `POST /chat` (JSON and Server-Sent Events streaming).
5. **Evaluation (`eval/`)**: 20 golden questions (`eval/golden_questions.jsonl`) and `eval/run_eval.py` measuring `Recall@k`, abstention accuracy, and Ragas `faithfulness`.

## Project Structure

```text
configs/
  chunking_rules.json
  legal_sources.json
  prompts.json
data/
  raw/
eval/
  golden_questions.jsonl
  run_eval.py
scripts/
  fetch_legal_corpus.py
src/ecom_rag/
  config.py
  api/
    dependencies.py
    main.py
    routes.py
    schemas.py
    static/
      index.html
  ingestion/
    chunker.py
    cli.py
    loaders.py
    metadata.py
    pipeline.py
  retrieval/
    cli.py
    embedder.py
    hybrid.py
    reranker.py
    vector_store.py
  generation/
    citation.py
    llm_client.py
    pipeline.py
    prompts.py
tests/
docker-compose.yml
Dockerfile
pyproject.toml
.env.example
```

## Prerequisites

- Python 3.11
- `uv` package manager
- Docker and Docker Compose (optional if using Qdrant Cloud)

## Setup

1. Create `.env` from `.env.example`:

```bash
cp .env.example .env
```

2. Configure providers in `.env`:

- **Local models + local Qdrant (default)**:
  - Set `ANTHROPIC_API_KEY` and run `docker compose up -d qdrant`.
- **Cloud-only mode (no local models, no Docker)**:
  ```env
  QDRANT_URL=https://<your-cluster>.cloud.qdrant.io
  QDRANT_API_KEY=<your-qdrant-api-key>

  EMBEDDING_PROVIDER=gemini
  EMBEDDING_MODEL_NAME=gemini-embedding-001
  EMBEDDING_OUTPUT_DIM=768
  GEMINI_API_KEY=<your-gemini-api-key>

  RERANKER_PROVIDER=jina
  RERANKER_MODEL_NAME=jina-reranker-v3.5
  JINA_API_KEY=<your-jina-api-key>

  LLM_PROVIDER=xai
  LLM_MODEL_NAME=grok-4.20-0309-non-reasoning
  XAI_API_KEY=<your-xai-api-key>
  ```

3. Install dependencies:

```bash
uv sync
```

To also install Ragas evaluation dependencies:

```bash
uv sync --extra eval
```

4. Start Qdrant locally (skip if using Qdrant Cloud):

```bash
docker compose up -d qdrant
```

Or run both Qdrant and the FastAPI service in Docker:

```bash
docker compose up --build
```

## Running the API and Web Chat UI

```bash
uv run uvicorn ecom_rag.api.main:app --host 0.0.0.0 --port 8000 --reload
```

- Web Chat UI: `http://localhost:8000/`
- Swagger API Docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

## Document Fetching and Ingestion

### 1. Fetch Real E-Commerce Legal and Platform Policy Corpus

The manifest in `configs/legal_sources.json` defines 15 official Vietnamese e-commerce documents across all four source types (`law`, `decree`, `circular`, `platform_policy`). Decree 52/2013 is marked `amended` by Decree 85/2021. Repealed instruments are `expired`. Shopee policies stay `active` with no `effective_date`, because the platform pages do not publish one.

Download all documents and sidecar `.meta.json` files into `data/raw/`:

```bash
uv run python scripts/fetch_legal_corpus.py --clean
```

Omit `--clean` if you want to keep additional local PDF/DOCX files already placed in `data/raw/`.

To add custom documents manually, place `.pdf`, `.docx`, `.txt`, or `.md` files in `data/raw/` along with an optional sidecar metadata file (for example, `decree_52.pdf` and `decree_52.meta.json`):

```json
{
  "source_name": "Nghi dinh 52/2013/ND-CP",
  "source_type": "decree",
  "effective_status": "active",
  "effective_date": "2013-07-01"
}
```

Valid `source_type` values: `law`, `decree`, `circular`, `platform_policy`, `general`.
Valid `effective_status` values: `active`, `expired`, `draft`, `amended`.

### 2. Ingest into Qdrant

Ingest the entire `data/raw/` folder via CLI:

```bash
uv run python -m ecom_rag.ingestion.cli --input data/raw
```

Ingest a single newly added file via CLI:

```bash
uv run python -m ecom_rag.ingestion.cli --input data/raw/shopee_chinh_sach_tra_hang_hoan_tien.txt
```

Ingest via API (`POST /ingest`):

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path": "data/raw"}'
```

Note: If the FastAPI server is already running when you ingest new documents via CLI, restart `uvicorn` so the in-memory BM25 sparse index reloads the latest chunks from Qdrant.

## Live Demo Sequence

1. Fetch real documents (skip if `data/raw/` is already populated):
   ```bash
   uv run python scripts/fetch_legal_corpus.py --clean
   ```
2. Index documents into Qdrant (skip if Qdrant already has the indexed collection):
   ```bash
   uv run python -m ecom_rag.ingestion.cli --input data/raw
   ```
3. Start the FastAPI server:
   ```bash
   uv run uvicorn ecom_rag.api.main:app --host 0.0.0.0 --port 8000 --reload
   ```
4. Open `http://localhost:8000/` to demonstrate:
   - Single-turn and multi-turn follow-up Q&A with SSE streaming and exact `[Source: ..., Article X]` citations.
   - Metadata filtering by `Status` (`active` vs `expired`) and `Source` (`decree`, `law`, `circular`, `platform_policy`).
   - Out-of-scope abstention (no hallucination) and legal reference disclaimer.
5. Open `http://localhost:8000/docs` to inspect OpenAPI schemas (`GET /health`, `POST /ingest`, `POST /chat`).

## Testing Retrieval via CLI

```bash
uv run python -m ecom_rag.retrieval.cli \
  --query "Trach nhiem cua san giao dich thuong mai dien tu" \
  --status active \
  --source-type decree \
  --top-k 5
```

Add `--no-rerank` to inspect hybrid RRF results without reranking.

## Chat API

Standard JSON response (with optional multi-turn `history` and metadata `filters`):

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "San giao dich phai thu thap thong tin nao cua nguoi ban?",
    "filters": {
      "effective_status": "active",
      "source_type": "decree"
    },
    "history": [],
    "stream": false
  }'
```

Streaming SSE response (`text/event-stream` emitting `token`, `citations`, and `done` events):

```bash
curl -N -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "San giao dich phai thu thap thong tin nao cua nguoi ban?",
    "stream": true
  }'
```

## Evaluation

Run full evaluation (Recall@5/10/30, abstention accuracy, and Ragas faithfulness):

```bash
uv run python eval/run_eval.py \
  --dataset eval/golden_questions.jsonl \
  --k 5 10 30 \
  --output eval/report.json
```

Run retrieval-only evaluation without Ragas LLM scoring:

```bash
uv run python eval/run_eval.py --skip-ragas
```

## Tests and Linting

```bash
uv run pytest -v
uv run ruff check .
```

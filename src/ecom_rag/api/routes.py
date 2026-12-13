import json
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

from ecom_rag.api.dependencies import get_chat_pipeline, get_ingestion_pipeline, get_vector_store
from ecom_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    ChunkSourceResponse,
    CitationSchema,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SourceLineSchema,
    TokenUsageSchema,
)
from ecom_rag.config import Settings, get_settings
from ecom_rag.generation.excerpt import find_highlighted_span
from ecom_rag.generation.pipeline import RAGChatPipeline
from ecom_rag.generation.prompts import ChatMessage
from ecom_rag.ingestion.metadata import (
    DocumentMetadata,
    EffectiveStatus,
    SourceType,
    build_doc_id,
)
from ecom_rag.ingestion.pipeline import IngestionPipeline
from ecom_rag.retrieval.vector_store import MetadataFilter, QdrantVectorStore

router = APIRouter()
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
def chat_ui() -> FileResponse:
    return FileResponse(STATIC_INDEX_PATH)


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Annotated[Settings, Depends(get_settings)]) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        environment=settings.app_env,
        qdrant_url=settings.qdrant_url,
        embedding_model=settings.embedding_model_name,
        reranker_model=settings.reranker_model_name,
        llm_provider=settings.llm_provider,
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_documents(
    request: IngestRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    pipeline: Annotated[IngestionPipeline, Depends(get_ingestion_pipeline)],
) -> IngestResponse:
    target = Path(request.path) if request.path else settings.data_raw_dir
    if not target.exists():
        raise HTTPException(status_code=404, detail=f"Path not found: {target}")

    try:
        if target.is_file():
            metadata = None
            if any(
                value is not None
                for value in (
                    request.source_name,
                    request.source_type,
                    request.effective_status,
                    request.effective_date,
                    request.amended_by,
                )
            ):
                metadata = DocumentMetadata(
                    doc_id=build_doc_id(target),
                    source_name=request.source_name or target.stem,
                    source_type=request.source_type or SourceType.GENERAL,
                    effective_status=request.effective_status or EffectiveStatus.ACTIVE,
                    effective_date=request.effective_date,
                    amended_by=request.amended_by,
                    file_path=target.as_posix(),
                )
            summary = pipeline.ingest_file(target, metadata=metadata)
        else:
            summary = pipeline.ingest_directory(target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        documents_processed=summary.documents_processed,
        chunks_created=summary.chunks_created,
        chunks_indexed=summary.chunks_indexed,
        failed_files=summary.failed_files,
    )


def _source_file(file_path: str, raw_dir: Path) -> Path:
    raw_root = raw_dir.resolve()
    candidate = Path(file_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (Path.cwd() / candidate).resolve()
    try:
        resolved.relative_to(raw_root)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Source file not found") from exc
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail="Source file not found")
    return resolved


@router.get("/chunks/{chunk_id}", response_model=ChunkSourceResponse)
def chunk_source(
    chunk_id: str,
    settings: Annotated[Settings, Depends(get_settings)],
    vector_store: Annotated[QdrantVectorStore, Depends(get_vector_store)],
) -> ChunkSourceResponse:
    payload = vector_store.get_payload(chunk_id)
    if payload is None:
        raise HTTPException(status_code=404, detail="Chunk not found")

    file_path = str(payload.get("file_path") or "")
    excerpt = str(payload.get("text") or "")
    source = _source_file(file_path, settings.data_raw_dir)
    document = source.read_text(encoding="utf-8")
    span = find_highlighted_span(document, excerpt)
    start_line = span[0] if span else None
    end_line = span[1] if span else None
    lines = [
        SourceLineSchema(
            number=number,
            text=text,
            highlighted=start_line is not None and end_line is not None and start_line <= number <= end_line,
        )
        for number, text in enumerate(document.splitlines(), start=1)
    ]
    return ChunkSourceResponse(
        source_name=str(payload.get("source_name") or source.name),
        file_name=source.name,
        article=payload.get("article"),
        section=payload.get("section"),
        start_line=start_line,
        end_line=end_line,
        lines=lines,
    )


def _format_sse_stream(events: Iterator[dict[str, object]]) -> Iterator[str]:
    for item in events:
        event_name = item["event"]
        payload = json.dumps(item["data"], ensure_ascii=False)
        yield f"event: {event_name}\ndata: {payload}\n\n"


@router.post("/chat", response_model=ChatResponse)
def chat(
    request: ChatRequest,
    pipeline: Annotated[RAGChatPipeline, Depends(get_chat_pipeline)],
) -> ChatResponse | StreamingResponse:
    metadata_filter = None
    if request.filters is not None:
        metadata_filter = MetadataFilter(
            effective_status=request.filters.effective_status,
            source_type=request.filters.source_type,
        )

    history = [
        ChatMessage(role=msg.role, content=msg.content) for msg in request.history
    ]

    if request.stream:
        events = pipeline.stream_answer(
            query=request.query,
            metadata_filter=metadata_filter,
            top_k=request.top_k,
            history=history,
        )
        return StreamingResponse(
            _format_sse_stream(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    result = pipeline.answer(
        query=request.query,
        metadata_filter=metadata_filter,
        top_k=request.top_k,
        history=history,
    )
    return ChatResponse(
        answer=result.answer,
        citations=[CitationSchema.model_validate(c.model_dump()) for c in result.citations],
        has_context=result.has_context,
        rewritten_query=result.rewritten_query,
        usage=(
            TokenUsageSchema.model_validate(result.usage.model_dump())
            if result.usage is not None
            else None
        ),
    )

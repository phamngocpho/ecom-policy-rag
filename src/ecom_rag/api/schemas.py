from typing import Literal

from pydantic import BaseModel, Field

from ecom_rag.ingestion.metadata import EffectiveStatus, SourceType


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    qdrant_url: str
    embedding_model: str
    reranker_model: str
    llm_provider: str


class IngestRequest(BaseModel):
    path: str | None = None
    source_name: str | None = None
    source_type: SourceType | None = None
    effective_status: EffectiveStatus | None = None
    effective_date: str | None = None
    amended_by: str | None = None


class IngestResponse(BaseModel):
    documents_processed: int
    chunks_created: int
    chunks_indexed: int
    failed_files: list[str]


class ChatFilters(BaseModel):
    effective_status: EffectiveStatus | None = None
    source_type: SourceType | None = None


class ChatHistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    query: str = Field(min_length=1)
    filters: ChatFilters | None = None
    history: list[ChatHistoryMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=30)
    stream: bool = False


class CitationSchema(BaseModel):
    label: str
    source_name: str
    article: str | None = None
    clause: str | None = None
    section: str | None = None
    chunk_id: str
    score: float


class SourceLineSchema(BaseModel):
    number: int
    text: str
    highlighted: bool


class ChunkSourceResponse(BaseModel):
    source_name: str
    file_name: str
    article: str | None = None
    section: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    lines: list[SourceLineSchema]


class TokenUsageSchema(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationSchema]
    has_context: bool
    rewritten_query: str | None = None
    usage: TokenUsageSchema | None = None

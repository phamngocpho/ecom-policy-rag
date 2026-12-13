from pydantic import BaseModel

from ecom_rag.generation.prompts import PromptConfig
from ecom_rag.ingestion.metadata import PolicyChunk
from ecom_rag.retrieval.vector_store import RetrievedChunk


class Citation(BaseModel):
    label: str
    source_name: str
    article: str | None = None
    clause: str | None = None
    chunk_id: str
    score: float


def format_citation_label(chunk: PolicyChunk, config: PromptConfig) -> str:
    if chunk.article:
        return (
            f"[{config.citation_prefix}: {chunk.source_name}, "
            f"{config.article_label} {chunk.article}]"
        )
    return f"[{config.citation_prefix}: {chunk.source_name}]"


def build_citations(
    retrieved: list[RetrievedChunk],
    config: PromptConfig,
) -> list[Citation]:
    seen: set[tuple[str, str | None]] = set()
    citations: list[Citation] = []
    for item in retrieved:
        key = (item.chunk.source_name, item.chunk.article)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                label=format_citation_label(item.chunk, config),
                source_name=item.chunk.source_name,
                article=item.chunk.article,
                clause=item.chunk.clause,
                chunk_id=item.chunk.chunk_id,
                score=item.score,
            )
        )
    return citations


def format_context_blocks(
    retrieved: list[RetrievedChunk],
    config: PromptConfig,
) -> list[str]:
    blocks: list[str] = []
    for item in retrieved:
        chunk = item.chunk
        label = format_citation_label(chunk, config)
        meta_parts = [
            f"type={chunk.source_type.value}",
            f"status={chunk.effective_status.value}",
        ]
        if chunk.effective_date:
            meta_parts.append(f"effective_date={chunk.effective_date}")
        header = f"{label} ({', '.join(meta_parts)})"
        blocks.append(f"{header}\n{chunk.text}")
    return blocks


def filter_used_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    lowered = answer.lower()
    used: list[Citation] = []
    for citation in citations:
        if citation.label.lower() in lowered:
            used.append(citation)
            continue
        source_in_answer = citation.source_name.lower() in lowered
        if source_in_answer and (
            citation.article is None or citation.article.lower() in lowered
        ):
            used.append(citation)
    return used


def append_disclaimer(answer: str, disclaimer: str) -> str:
    cleaned = answer.strip()
    if not disclaimer:
        return cleaned
    if disclaimer in cleaned:
        return cleaned
    if not cleaned:
        return disclaimer
    return f"{cleaned}\n\n{disclaimer}"

import re
import unicodedata

from pydantic import BaseModel

from ecom_rag.generation.prompts import PromptConfig
from ecom_rag.ingestion.metadata import PolicyChunk
from ecom_rag.retrieval.vector_store import RetrievedChunk


class Citation(BaseModel):
    label: str
    source_name: str
    article: str | None = None
    clause: str | None = None
    section: str | None = None
    chunk_id: str
    score: float


def format_citation_label(chunk: PolicyChunk, config: PromptConfig) -> str:
    if chunk.article:
        locator = f"{config.article_label} {chunk.article}"
    elif chunk.section:
        locator = f"{config.section_label} {chunk.section}"
    else:
        return f"[{config.citation_prefix}: {chunk.source_name}]"
    return f"[{config.citation_prefix}: {chunk.source_name}, {locator}]"


def build_citations(
    retrieved: list[RetrievedChunk],
    config: PromptConfig,
) -> list[Citation]:
    seen: set[tuple[str, str | None, str | None]] = set()
    citations: list[Citation] = []
    for item in retrieved:
        key = (item.chunk.source_name, item.chunk.article, item.chunk.section)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            Citation(
                label=format_citation_label(item.chunk, config),
                source_name=item.chunk.source_name,
                article=item.chunk.article,
                clause=item.chunk.clause,
                section=item.chunk.section,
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
        if chunk.amended_by:
            meta_parts.append(f"amended_by={chunk.amended_by}")
        if chunk.section:
            meta_parts.append(f"section={chunk.section}")
        blocks.append(f"{label}\nrank: {', '.join(meta_parts)}\n{chunk.text}")
    return blocks


_METADATA_PAREN = re.compile(r"[ \t]*\([^()\n]*\btype=[^()\n]*\)")


def clean_answer(text: str) -> str:
    kept: list[str] = []
    for line in text.split("\n"):
        if line.strip().startswith("rank:"):
            continue
        kept.append(_METADATA_PAREN.sub("", line))
    cleaned = "\n".join(kept)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def filter_used_citations(answer: str, citations: list[Citation]) -> list[Citation]:
    folded_answer = _fold(answer)
    used: list[Citation] = []
    for citation in citations:
        if _fold(citation.label) in folded_answer:
            used.append(citation)
            continue
        if _fold(citation.source_name) not in folded_answer:
            continue
        locator = citation.article or citation.section
        if locator is None or _contains_locator(folded_answer, locator):
            used.append(citation)
    return used


def _fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    without_marks = "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
    lowered = without_marks.lower().replace("\u0111", "d")
    return re.sub(r"[^a-z0-9]+", " ", lowered).strip()


def _contains_locator(folded_answer: str, locator: str) -> bool:
    folded_locator = _fold(locator)
    if not folded_locator:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(folded_locator)}(?![a-z0-9])"
    return re.search(pattern, folded_answer) is not None


def append_disclaimer(answer: str, disclaimer: str) -> str:
    cleaned = answer.strip()
    if not disclaimer:
        return cleaned
    if disclaimer in cleaned:
        return cleaned
    if not cleaned:
        return disclaimer
    return f"{cleaned}\n\n{disclaimer}"

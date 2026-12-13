from datetime import date

from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType
from ecom_rag.retrieval.vector_store import RetrievedChunk

SOURCE_WEIGHT = {
    SourceType.LAW: 1.0,
    SourceType.DECREE: 0.8,
    SourceType.CIRCULAR: 0.55,
    SourceType.PLATFORM_POLICY: 0.3,
    SourceType.GENERAL: 0.1,
}

STATUS_WEIGHT = {
    EffectiveStatus.ACTIVE: 1.0,
    EffectiveStatus.AMENDED: 0.45,
    EffectiveStatus.DRAFT: 0.2,
    EffectiveStatus.EXPIRED: 0.0,
}

AUTHORITY_BLEND = 0.2
RECENCY_SPAN_YEARS = 30
RECENCY_WEIGHT = 0.1


def authority_factor(chunk: PolicyChunk) -> float:
    source_weight = SOURCE_WEIGHT.get(chunk.source_type, 0.0)
    status_weight = STATUS_WEIGHT.get(chunk.effective_status, 0.0)
    return source_weight * status_weight + _recency_factor(chunk.effective_date)


def apply_source_precedence(
    results: list[RetrievedChunk],
    blend: float = AUTHORITY_BLEND,
) -> list[RetrievedChunk]:
    if len(results) < 2:
        return results

    lowest = min(item.score for item in results)
    adjusted: list[RetrievedChunk] = []
    for item in results:
        relevance = (item.score - lowest) + 1.0
        blended = relevance * (1.0 + blend * authority_factor(item.chunk))
        adjusted.append(item.model_copy(update={"score": blended}))
    adjusted.sort(key=lambda item: item.score, reverse=True)
    return adjusted


def _recency_factor(effective_date: str | None) -> float:
    parsed = _parse_date(effective_date)
    if parsed is None:
        return 0.0
    years_after_2000 = max(parsed.year - 2000, 0) / RECENCY_SPAN_YEARS
    return min(years_after_2000, 1.0) * RECENCY_WEIGHT


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None

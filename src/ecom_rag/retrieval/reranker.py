from typing import TYPE_CHECKING, Protocol

import httpx

from ecom_rag.config import Settings
from ecom_rag.ingestion.metadata import SourceType
from ecom_rag.retrieval.hybrid import HybridRetriever
from ecom_rag.retrieval.precedence import apply_source_precedence
from ecom_rag.retrieval.vector_store import MetadataFilter, RetrievedChunk

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
HIGHER_SOURCE_TYPES = {SourceType.LAW, SourceType.DECREE, SourceType.CIRCULAR}


def ensure_higher_norm_included(
    ranked: list[RetrievedChunk],
    top_k: int,
) -> list[RetrievedChunk]:
    selected = ranked[:top_k]
    has_platform = any(item.chunk.source_type == SourceType.PLATFORM_POLICY for item in selected)
    has_higher = any(item.chunk.source_type in HIGHER_SOURCE_TYPES for item in selected)
    if not has_platform or has_higher:
        return selected
    higher = next(
        (item for item in ranked if item.chunk.source_type in HIGHER_SOURCE_TYPES),
        None,
    )
    if higher is None:
        return selected
    return [*selected[:-1], higher]


class Reranker(Protocol):
    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> "CrossEncoder":
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, device=self.device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [(query, candidate.chunk.text) for candidate in candidates]
        raw_scores = self.model.predict(pairs, show_progress_bar=False)

        reranked: list[RetrievedChunk] = []
        for candidate, raw_score in zip(candidates, raw_scores, strict=True):
            score_val = float(raw_score)
            reranked.append(
                candidate.model_copy(
                    update={
                        "score": score_val,
                        "rerank_score": score_val,
                    }
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


class JinaReranker:
    def __init__(
        self,
        api_key: str | None,
        model_name: str = "jina-reranker-v3.5",
        api_url: str = JINA_RERANK_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []
        if not self.api_key:
            raise ValueError("JINA_API_KEY is required for JinaReranker")

        response = httpx.post(
            self.api_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "query": query,
                "top_n": min(top_k, len(candidates)),
                "documents": [candidate.chunk.text for candidate in candidates],
                "return_documents": False,
            },
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        results = response.json().get("results", [])

        reranked: list[RetrievedChunk] = []
        for entry in results:
            idx = int(entry["index"])
            score_val = float(entry["relevance_score"])
            reranked.append(
                candidates[idx].model_copy(
                    update={
                        "score": score_val,
                        "rerank_score": score_val,
                    }
                )
            )

        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


def create_reranker(settings: Settings) -> Reranker | None:
    provider = settings.reranker_provider.strip().lower()
    if provider == "none":
        return None
    if provider == "cross_encoder":
        return CrossEncoderReranker(
            model_name=settings.reranker_model_name,
            device=settings.reranker_device,
        )
    if provider == "jina":
        model_name = settings.reranker_model_name
        if model_name == "BAAI/bge-reranker-v2-m3":
            model_name = "jina-reranker-v3.5"
        return JinaReranker(
            api_key=settings.jina_api_key,
            model_name=model_name,
        )
    raise ValueError(f"Unsupported reranker provider: {settings.reranker_provider}")


class RetrievalPipeline:
    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        reranker: Reranker | None = None,
        rerank_top_k: int = 5,
    ) -> None:
        self.hybrid_retriever = hybrid_retriever
        self.reranker = reranker
        self.rerank_top_k = rerank_top_k

    def refresh_index(self) -> int:
        return self.hybrid_retriever.refresh_sparse_index()

    def retrieve(
        self,
        query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        return self.retrieve_many(
            queries=[query],
            rerank_query=query,
            metadata_filter=metadata_filter,
            top_k=top_k,
            use_reranker=use_reranker,
        )

    def retrieve_many(
        self,
        queries: list[str],
        rerank_query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        use_reranker: bool = True,
    ) -> list[RetrievedChunk]:
        final_top_k = top_k or self.rerank_top_k
        filters = [metadata_filter]
        user_locked_source = metadata_filter is not None and (
            metadata_filter.source_type is not None or metadata_filter.source_types is not None
        )
        if not user_locked_source:
            filters.append(
                MetadataFilter(
                    effective_status=(
                        metadata_filter.effective_status if metadata_filter is not None else None
                    ),
                    source_types=[SourceType.LAW, SourceType.DECREE, SourceType.CIRCULAR],
                )
            )
        candidates: list[RetrievedChunk] = []
        seen: set[str] = set()
        for query in queries:
            if not query.strip():
                continue
            for current_filter in filters:
                for item in self.hybrid_retriever.retrieve(
                    query=query,
                    metadata_filter=current_filter,
                ):
                    if item.chunk.chunk_id in seen:
                        continue
                    seen.add(item.chunk.chunk_id)
                    candidates.append(item)
        if not candidates:
            return []

        pool_k = max(final_top_k, 8) if not user_locked_source else final_top_k
        if use_reranker and self.reranker is not None:
            ranked = self.reranker.rerank(
                query=rerank_query,
                candidates=candidates,
                top_k=pool_k,
            )
        else:
            ranked = candidates[:pool_k]
        if user_locked_source:
            kept = ranked[:final_top_k]
        else:
            kept = ensure_higher_norm_included(ranked, final_top_k)
        return apply_source_precedence(kept)

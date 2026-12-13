import httpx
import pytest
from qdrant_client import QdrantClient

from ecom_rag.config import Settings
from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType, build_chunk_id
from ecom_rag.retrieval.cli import build_parser
from ecom_rag.retrieval.embedder import (
    GeminiEmbedder,
    JinaEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
)
from ecom_rag.retrieval.hybrid import BM25Index, HybridRetriever, reciprocal_rank_fusion
from ecom_rag.retrieval.precedence import apply_source_precedence
from ecom_rag.retrieval.reranker import (
    CrossEncoderReranker,
    JinaReranker,
    RetrievalPipeline,
    create_reranker,
    ensure_higher_norm_included,
)
from ecom_rag.retrieval.vector_store import MetadataFilter, QdrantVectorStore, RetrievedChunk


def _make_chunk(
    idx: int,
    text: str,
    source_type: SourceType = SourceType.PLATFORM_POLICY,
    effective_status: EffectiveStatus = EffectiveStatus.ACTIVE,
    article: str = "1",
) -> PolicyChunk:
    doc_id = f"doc-{idx}"
    return PolicyChunk(
        chunk_id=build_chunk_id(doc_id, idx),
        doc_id=doc_id,
        source_name=f"Policy Document {idx}",
        source_type=source_type,
        effective_status=effective_status,
        file_path=f"data/raw/doc_{idx}.txt",
        article=article,
        chunk_index=idx,
        text=text,
    )


class KeywordEmbedder:
    VOCAB = ("refund", "return", "shipping", "dispute", "warranty", "seller", "buyer", "tax")

    @property
    def dimension(self) -> int:
        return len(self.VOCAB)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        vec = [1.0 if term in lowered else 0.05 for term in self.VOCAB]
        norm = sum(v * v for v in vec) ** 0.5
        return [v / norm for v in vec]


class FakeReranker:
    def __init__(self, preferred_keyword: str) -> None:
        self.preferred_keyword = preferred_keyword.lower()

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        scored: list[RetrievedChunk] = []
        for item in candidates:
            score = 10.0 if self.preferred_keyword in item.chunk.text.lower() else 1.0
            scored.append(
                item.model_copy(
                    update={
                        "score": score,
                        "rerank_score": score,
                    }
                )
            )
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:top_k]


def test_bm25_search_and_metadata_filtering() -> None:
    chunks = [
        _make_chunk(
            1,
            "Buyers may request a refund within 7 days for damaged goods.",
            source_type=SourceType.PLATFORM_POLICY,
            effective_status=EffectiveStatus.ACTIVE,
        ),
        _make_chunk(
            2,
            "Buyers may request a refund within 30 days under expired policy.",
            source_type=SourceType.DECREE,
            effective_status=EffectiveStatus.EXPIRED,
        ),
        _make_chunk(
            3,
            "Sellers must ship confirmed orders within 48 hours.",
            source_type=SourceType.PLATFORM_POLICY,
            effective_status=EffectiveStatus.ACTIVE,
        ),
    ]
    index = BM25Index()
    index.fit(chunks)

    results = index.search("refund damaged goods", top_k=5)
    assert len(results) == 2
    assert results[0].chunk.chunk_id == chunks[0].chunk_id
    assert results[0].sparse_rank == 1

    filtered = index.search(
        "refund",
        top_k=5,
        metadata_filter=MetadataFilter(effective_status=EffectiveStatus.ACTIVE),
    )
    assert len(filtered) == 1
    assert filtered[0].chunk.effective_status == EffectiveStatus.ACTIVE


def test_active_filter_keeps_amended_documents() -> None:
    chunks = [
        _make_chunk(1, "seller identity refund", effective_status=EffectiveStatus.ACTIVE),
        _make_chunk(2, "seller identity refund", effective_status=EffectiveStatus.AMENDED),
        _make_chunk(3, "seller identity refund", effective_status=EffectiveStatus.EXPIRED),
    ]
    index = BM25Index()
    index.fit(chunks)

    found = index.search(
        "seller identity",
        top_k=10,
        metadata_filter=MetadataFilter(effective_status=EffectiveStatus.ACTIVE),
    )

    statuses = {item.chunk.effective_status for item in found}
    assert statuses == {EffectiveStatus.ACTIVE, EffectiveStatus.AMENDED}

    embedder = KeywordEmbedder()
    store = QdrantVectorStore(client=QdrantClient(":memory:"), collection_name="status_filter")
    store.upsert_chunks(chunks, embedder.embed_documents([chunk.text for chunk in chunks]))
    dense = store.search_dense(
        query_vector=embedder.embed_query("seller identity"),
        top_k=10,
        metadata_filter=MetadataFilter(effective_status=EffectiveStatus.ACTIVE),
    )
    dense_statuses = {item.chunk.effective_status for item in dense}
    assert dense_statuses == {EffectiveStatus.ACTIVE, EffectiveStatus.AMENDED}


def test_precedence_breaks_ties_toward_in_force_text() -> None:
    amended_decree = _make_chunk(
        1,
        "Base decree",
        source_type=SourceType.DECREE,
        effective_status=EffectiveStatus.AMENDED,
    )
    amending_decree = _make_chunk(
        2,
        "Amending decree",
        source_type=SourceType.DECREE,
        effective_status=EffectiveStatus.ACTIVE,
    )
    expired_law = _make_chunk(
        3,
        "Repealed law",
        source_type=SourceType.LAW,
        effective_status=EffectiveStatus.EXPIRED,
    )

    tied = apply_source_precedence(
        [
            RetrievedChunk(chunk=expired_law, score=1.0),
            RetrievedChunk(chunk=amended_decree, score=1.0),
            RetrievedChunk(chunk=amending_decree, score=1.0),
        ]
    )
    assert [item.chunk.chunk_id for item in tied] == [
        amending_decree.chunk_id,
        amended_decree.chunk_id,
        expired_law.chunk_id,
    ]

    much_more_relevant = apply_source_precedence(
        [
            RetrievedChunk(chunk=expired_law, score=5.0),
            RetrievedChunk(chunk=amending_decree, score=1.0),
        ]
    )
    assert much_more_relevant[0].chunk.chunk_id == expired_law.chunk_id


def test_platform_results_keep_one_higher_legal_chunk() -> None:
    platform = [
        RetrievedChunk(chunk=_make_chunk(index, f"Shopee rule {index}"), score=10 - index)
        for index in range(1, 6)
    ]
    decree = RetrievedChunk(
        chunk=_make_chunk(9, "Decree return window", source_type=SourceType.DECREE),
        score=1,
    )
    kept = ensure_higher_norm_included([*platform, decree], top_k=5)
    assert len(kept) == 5
    assert any(item.chunk.source_type == SourceType.DECREE for item in kept)
    assert kept[-1].chunk.chunk_id == decree.chunk.chunk_id


def test_reciprocal_rank_fusion_combines_dense_and_sparse() -> None:
    c1 = _make_chunk(1, "First chunk")
    c2 = _make_chunk(2, "Second chunk")
    c3 = _make_chunk(3, "Third chunk")

    dense = [
        RetrievedChunk(chunk=c1, score=0.9, dense_rank=1),
        RetrievedChunk(chunk=c2, score=0.8, dense_rank=2),
    ]
    sparse = [
        RetrievedChunk(chunk=c2, score=5.0, sparse_rank=1),
        RetrievedChunk(chunk=c3, score=4.0, sparse_rank=2),
    ]

    fused = reciprocal_rank_fusion(dense, sparse, rrf_k=60, top_k=3)

    assert len(fused) == 3
    assert fused[0].chunk.chunk_id == c2.chunk_id
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1
    expected_score = (1.0 / 62.0) + (1.0 / 61.0)
    assert abs((fused[0].rrf_score or 0.0) - expected_score) < 1e-9


def test_hybrid_retrieval_and_reranker_pipeline() -> None:
    chunks = [
        _make_chunk(
            1,
            "Refund policy for defective electronics with 7 day return window.",
            source_type=SourceType.PLATFORM_POLICY,
            effective_status=EffectiveStatus.ACTIVE,
        ),
        _make_chunk(
            2,
            "Old refund policy repealed in 2020.",
            source_type=SourceType.DECREE,
            effective_status=EffectiveStatus.EXPIRED,
        ),
        _make_chunk(
            3,
            "Warranty coverage and buyer refund dispute arbitration.",
            source_type=SourceType.DECREE,
            effective_status=EffectiveStatus.ACTIVE,
        ),
        _make_chunk(
            4,
            "Seller shipping SLA and warehouse handling fees.",
            source_type=SourceType.PLATFORM_POLICY,
            effective_status=EffectiveStatus.ACTIVE,
        ),
    ]

    embedder = KeywordEmbedder()
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name="test_retrieval")
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.upsert_chunks(chunks, vectors)

    hybrid = HybridRetriever(
        embedder=embedder,
        vector_store=store,
        dense_top_k=30,
        sparse_top_k=30,
        fusion_top_k=30,
        rrf_k=60,
    )
    pipeline = RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=FakeReranker(preferred_keyword="arbitration"),
        rerank_top_k=2,
    )

    reranked = pipeline.retrieve(
        query="buyer refund",
        metadata_filter=MetadataFilter(effective_status=EffectiveStatus.ACTIVE),
    )
    assert len(reranked) == 2
    assert all(item.chunk.effective_status == EffectiveStatus.ACTIVE for item in reranked)
    assert reranked[0].chunk.chunk_id == chunks[2].chunk_id
    assert reranked[0].rerank_score == 10.0

    no_rerank = pipeline.retrieve(
        query="refund",
        metadata_filter=MetadataFilter(
            effective_status=EffectiveStatus.ACTIVE,
            source_type=SourceType.PLATFORM_POLICY,
        ),
        top_k=5,
        use_reranker=False,
    )
    assert len(no_rerank) >= 1
    assert all(item.chunk.source_type == SourceType.PLATFORM_POLICY for item in no_rerank)
    assert all(item.rerank_score is None for item in no_rerank)


def test_retrieval_cli_parser() -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "--query",
            "return policy",
            "--status",
            "active",
            "--source-type",
            "decree",
            "--top-k",
            "5",
            "--no-rerank",
        ]
    )

    assert args.query == "return policy"
    assert args.status == "active"
    assert args.source_type == "decree"
    assert args.top_k == 5
    assert args.no_rerank is True

    point_args = parser.parse_args(
        ["--point", "14fb6dde-c65c-541a-b0fe-8d048906d3dc", "--full-vector"]
    )
    assert point_args.point == "14fb6dde-c65c-541a-b0fe-8d048906d3dc"
    assert point_args.full_vector is True
    assert point_args.query is None


def test_create_embedder_factory() -> None:
    st_settings = Settings(_env_file=None, embedding_provider="sentence_transformers")
    assert isinstance(create_embedder(st_settings), SentenceTransformerEmbedder)

    gemini_settings = Settings(
        _env_file=None,
        embedding_provider="gemini",
        gemini_api_key="test-gemini-key",
        embedding_output_dim=768,
    )
    gemini = create_embedder(gemini_settings)
    assert isinstance(gemini, GeminiEmbedder)
    assert gemini.model_name == "gemini-embedding-001"
    assert gemini.dimension == 768

    jina_settings = Settings(
        _env_file=None,
        embedding_provider="jina",
        jina_api_key="test-jina-key",
        embedding_output_dim=768,
    )
    jina = create_embedder(jina_settings)
    assert isinstance(jina, JinaEmbedder)
    assert jina.model_name == "jina-embeddings-v3"
    assert jina.dimension == 768

    bad_settings = Settings(_env_file=None, embedding_provider="unknown")
    with pytest.raises(ValueError):
        create_embedder(bad_settings)


def test_gemini_embedder_query_and_batch(monkeypatch) -> None:
    captured_requests: list[tuple[str, dict[str, object]]] = []

    def fake_post(url: str, headers: dict[str, str], json: dict[str, object], timeout: float):
        captured_requests.append((url, json))
        if url.endswith(":embedContent"):
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={"embedding": {"values": [3.0, 4.0]}},
            )
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"embeddings": [{"values": [3.0, 4.0]}, {"values": [0.0, 5.0]}]},
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    embedder = GeminiEmbedder(
        api_key="test-key",
        model_name="gemini-embedding-001",
        output_dimensionality=2,
    )

    q_vec = embedder.embed_query("return window")
    assert abs(q_vec[0] - 0.6) < 1e-6
    assert abs(q_vec[1] - 0.8) < 1e-6
    assert captured_requests[0][1]["taskType"] == "RETRIEVAL_QUERY"

    doc_vecs = embedder.embed_documents(["doc one", "doc two"])
    assert len(doc_vecs) == 2
    assert abs(doc_vecs[1][1] - 1.0) < 1e-6
    assert len(captured_requests[1][1]["requests"]) == 2


def test_create_reranker_factory() -> None:
    ce_settings = Settings(_env_file=None, reranker_provider="cross_encoder")
    assert isinstance(create_reranker(ce_settings), CrossEncoderReranker)

    jina_settings = Settings(
        _env_file=None,
        reranker_provider="jina",
        jina_api_key="jina-test-key",
    )
    jina = create_reranker(jina_settings)
    assert isinstance(jina, JinaReranker)
    assert jina.model_name == "jina-reranker-v3.5"

    none_settings = Settings(_env_file=None, reranker_provider="none")
    assert create_reranker(none_settings) is None

    bad_settings = Settings(_env_file=None, reranker_provider="unknown")
    with pytest.raises(ValueError):
        create_reranker(bad_settings)


def test_jina_reranker_orders_by_relevance(monkeypatch) -> None:
    def fake_post(url: str, headers: dict[str, str], json: dict[str, object], timeout: float):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.92},
                    {"index": 0, "relevance_score": 0.15},
                ]
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    c0 = RetrievedChunk(chunk=_make_chunk(0, "Cancellation policy"), score=0.5)
    c1 = RetrievedChunk(chunk=_make_chunk(1, "Defective return shipping fee"), score=0.4)

    reranker = JinaReranker(api_key="jina-test", model_name="jina-reranker-v3.5")
    results = reranker.rerank("return shipping fee", [c0, c1], top_k=2)

    assert len(results) == 2
    assert results[0].chunk.chunk_id == c1.chunk.chunk_id
    assert results[0].rerank_score == 0.92



from functools import lru_cache

from qdrant_client import QdrantClient

from ecom_rag.config import Settings, get_settings
from ecom_rag.generation.llm_client import LLMClient, create_llm_client
from ecom_rag.generation.pipeline import RAGChatPipeline
from ecom_rag.generation.prompts import PromptConfig, load_prompt_config
from ecom_rag.ingestion.chunker import LegalDocumentChunker, load_chunking_rules
from ecom_rag.ingestion.pipeline import IngestionPipeline
from ecom_rag.retrieval.embedder import DenseEmbedder, create_embedder
from ecom_rag.retrieval.hybrid import BM25Index, HybridRetriever
from ecom_rag.retrieval.reranker import Reranker, RetrievalPipeline, create_reranker
from ecom_rag.retrieval.vector_store import QdrantVectorStore


@lru_cache
def get_embedder() -> DenseEmbedder:
    return create_embedder(get_settings())


@lru_cache
def get_reranker() -> Reranker | None:
    return create_reranker(get_settings())


@lru_cache
def get_vector_store() -> QdrantVectorStore:
    settings = get_settings()
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key or None,
        timeout=60,
    )
    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
    )


@lru_cache
def get_bm25_index() -> BM25Index:
    return BM25Index()


@lru_cache
def get_llm_client() -> LLMClient:
    return create_llm_client(get_settings())


@lru_cache
def get_prompt_config() -> PromptConfig:
    return load_prompt_config(get_settings().prompts_config_path)


def build_ingestion_pipeline(settings: Settings | None = None) -> IngestionPipeline:
    resolved = settings or get_settings()
    rules = load_chunking_rules(resolved.chunking_rules_path)
    chunker = LegalDocumentChunker(
        rules=rules,
        max_chars=resolved.chunk_max_chars,
        overlap_chars=resolved.chunk_overlap_chars,
    )
    return IngestionPipeline(
        chunker=chunker,
        embedder=get_embedder(),
        vector_store=get_vector_store(),
    )


def get_ingestion_pipeline() -> IngestionPipeline:
    return build_ingestion_pipeline()


def build_retrieval_pipeline(settings: Settings | None = None) -> RetrievalPipeline:
    resolved = settings or get_settings()
    hybrid = HybridRetriever(
        embedder=get_embedder(),
        vector_store=get_vector_store(),
        bm25_index=get_bm25_index(),
        dense_top_k=resolved.retrieval_dense_top_k,
        sparse_top_k=resolved.retrieval_sparse_top_k,
        fusion_top_k=resolved.retrieval_fusion_top_k,
        rrf_k=resolved.rrf_k,
    )
    return RetrievalPipeline(
        hybrid_retriever=hybrid,
        reranker=get_reranker(),
        rerank_top_k=resolved.retrieval_rerank_top_k,
    )


def get_retrieval_pipeline() -> RetrievalPipeline:
    return build_retrieval_pipeline()


def build_chat_pipeline(settings: Settings | None = None) -> RAGChatPipeline:
    resolved = settings or get_settings()
    return RAGChatPipeline(
        retrieval_pipeline=build_retrieval_pipeline(resolved),
        llm_client=get_llm_client(),
        prompt_config=get_prompt_config(),
    )


def get_chat_pipeline() -> RAGChatPipeline:
    return build_chat_pipeline()

from pathlib import Path

from ecom_rag.config import Settings


def test_default_settings() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "ecom-policy-rag"
    assert settings.qdrant_host == "localhost"
    assert settings.qdrant_port == 6333
    assert settings.qdrant_url == "http://localhost:6333"
    assert settings.embedding_model_name == "BAAI/bge-m3"
    assert settings.reranker_model_name == "BAAI/bge-reranker-v2-m3"
    assert settings.retrieval_fusion_top_k == 30
    assert settings.retrieval_rerank_top_k == 5
    assert settings.llm_provider == "anthropic"
    assert settings.data_raw_dir == Path("data/raw")


def test_settings_env_override(monkeypatch) -> None:
    monkeypatch.setenv("QDRANT_HOST", "qdrant")
    monkeypatch.setenv("QDRANT_PORT", "6335")
    monkeypatch.setenv("EMBEDDING_MODEL_NAME", "intfloat/multilingual-e5-large")
    monkeypatch.setenv("RETRIEVAL_FUSION_TOP_K", "40")
    monkeypatch.setenv("RETRIEVAL_RERANK_TOP_K", "8")

    settings = Settings(_env_file=None)

    assert settings.qdrant_url == "http://qdrant:6335"
    assert settings.embedding_model_name == "intfloat/multilingual-e5-large"
    assert settings.retrieval_fusion_top_k == 40
    assert settings.retrieval_rerank_top_k == 8


def test_qdrant_url_cloud_override(monkeypatch) -> None:
    cloud_url = "https://example-cluster.aws.cloud.qdrant.io"
    monkeypatch.setenv("QDRANT_URL", cloud_url)
    settings = Settings(_env_file=None)
    assert settings.qdrant_url == cloud_url

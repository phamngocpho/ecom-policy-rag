from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "ecom-policy-rag"
    app_env: str = "development"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    log_level: str = "INFO"

    qdrant_url: str | None = None
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "ecom_policies"

    embedding_provider: str = "sentence_transformers"
    embedding_model_name: str = "BAAI/bge-m3"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_output_dim: int | None = Field(default=None, ge=1)
    gemini_api_key: str | None = None

    reranker_provider: str = "cross_encoder"
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cpu"
    jina_api_key: str | None = None

    retrieval_dense_top_k: int = Field(default=30, ge=1)
    retrieval_sparse_top_k: int = Field(default=30, ge=1)
    retrieval_fusion_top_k: int = Field(default=30, ge=1)
    retrieval_rerank_top_k: int = Field(default=5, ge=1)
    rrf_k: int = Field(default=60, ge=1)

    llm_provider: str = "anthropic"
    llm_model_name: str = "claude-3-5-sonnet-20241022"
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=1)
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    anthropic_api_key: str | None = None
    xai_api_key: str | None = None
    groq_api_key: str | None = None

    data_raw_dir: Path = Path("data/raw")
    chunking_rules_path: Path = Path("configs/chunking_rules.json")
    prompts_config_path: Path = Path("configs/prompts.json")
    chunk_max_chars: int = Field(default=1500, ge=100)
    chunk_overlap_chars: int = Field(default=150, ge=0)

    @model_validator(mode="after")
    def _resolve_qdrant_url(self) -> "Settings":
        if not self.qdrant_url:
            self.qdrant_url = f"http://{self.qdrant_host}:{self.qdrant_port}"
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()

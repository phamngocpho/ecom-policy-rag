import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from ecom_rag.api.dependencies import get_chat_pipeline
from ecom_rag.api.main import create_app
from ecom_rag.config import Settings
from ecom_rag.generation.citation import (
    Citation,
    append_disclaimer,
    build_citations,
    filter_used_citations,
    format_citation_label,
    format_context_blocks,
)
from ecom_rag.generation.llm_client import (
    AnthropicLLMClient,
    LLMClient,
    OpenAICompatibleLLMClient,
    create_llm_client,
)
from ecom_rag.generation.pipeline import RAGChatPipeline
from ecom_rag.generation.prompts import ChatMessage, compact_history, load_prompt_config
from ecom_rag.ingestion.metadata import EffectiveStatus, PolicyChunk, SourceType, build_chunk_id
from ecom_rag.retrieval.hybrid import HybridRetriever
from ecom_rag.retrieval.reranker import RetrievalPipeline
from ecom_rag.retrieval.vector_store import QdrantVectorStore, RetrievedChunk


class StaticEmbedder:
    @property
    def dimension(self) -> int:
        return 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.5, 0.25, 0.1]


class FakeLLMClient(LLMClient):
    def __init__(self, reply_tokens: list[str]) -> None:
        self.reply_tokens = reply_tokens
        self.call_count = 0
        self.last_user_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.call_count += 1
        self.last_user_prompt = user_prompt
        return "".join(self.reply_tokens)

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        self.call_count += 1
        self.last_user_prompt = user_prompt
        yield from self.reply_tokens


def _build_chat_pipeline(reply_tokens: list[str]) -> tuple[RAGChatPipeline, FakeLLMClient]:
    chunk = PolicyChunk(
        chunk_id=build_chunk_id("decree-52", 0),
        doc_id="decree-52",
        source_name="Decree 52/2013/ND-CP",
        source_type=SourceType.DECREE,
        effective_status=EffectiveStatus.ACTIVE,
        file_path="data/raw/decree_52.pdf",
        article="10",
        clause="1",
        chunk_index=0,
        text="Buyers have the right to return defective goods within 7 days.",
    )
    embedder = StaticEmbedder()
    client = QdrantClient(":memory:")
    store = QdrantVectorStore(client=client, collection_name="test_chat")
    store.upsert_chunks([chunk], embedder.embed_documents([chunk.text]))

    hybrid = HybridRetriever(embedder=embedder, vector_store=store)
    retrieval = RetrievalPipeline(hybrid_retriever=hybrid, reranker=None, rerank_top_k=5)
    llm = FakeLLMClient(reply_tokens=reply_tokens)
    prompt_config = load_prompt_config(Path("configs/prompts.json"))
    pipeline = RAGChatPipeline(
        retrieval_pipeline=retrieval,
        llm_client=llm,
        prompt_config=prompt_config,
    )
    return pipeline, llm


def test_citation_formatting_and_disclaimer() -> None:
    config = load_prompt_config(Path("configs/prompts.json"))
    chunk = PolicyChunk(
        chunk_id="c-1",
        doc_id="d-1",
        source_name="Decree 52",
        source_type=SourceType.DECREE,
        effective_status=EffectiveStatus.ACTIVE,
        file_path="data/raw/d1.pdf",
        article="15",
        chunk_index=0,
        text="Policy body text.",
    )
    label = format_citation_label(chunk, config)
    expected_prefix = "Ngu\u1ed3n"
    expected_article = "\u0110i\u1ec1u"
    assert label == f"[{expected_prefix}: Decree 52, {expected_article} 15]"

    citations = build_citations(
        [
            RetrievedChunk(chunk=chunk, score=0.9),
            RetrievedChunk(chunk=chunk, score=0.8),
        ],
        config,
    )
    assert len(citations) == 1

    with_disclaimer = append_disclaimer("Sample answer.", config.disclaimer)
    assert config.disclaimer in with_disclaimer
    assert append_disclaimer(with_disclaimer, config.disclaimer) == with_disclaimer

    dated_chunk = chunk.model_copy(update={"effective_date": "2022-01-01"})
    blocks = format_context_blocks([RetrievedChunk(chunk=dated_chunk, score=0.95)], config)
    assert len(blocks) == 1
    assert blocks[0].startswith(label)
    assert "rank: type=decree, status=active, effective_date=2022-01-01" in blocks[0]

    amended = chunk.model_copy(
        update={
            "effective_status": EffectiveStatus.AMENDED,
            "amended_by": "Decree 85/2021/ND-CP",
        }
    )
    amended_blocks = format_context_blocks(
        [RetrievedChunk(chunk=amended, score=0.9)],
        config,
    )
    assert "status=amended" in amended_blocks[0]
    assert "amended_by=Decree 85/2021/ND-CP" in amended_blocks[0]

    section_chunk = chunk.model_copy(update={"article": None, "section": "1.1"})
    section_label = format_citation_label(section_chunk, config)
    assert section_label.endswith(", M\u1ee5c 1.1]")

    loose_answer = "Theo Dieu 15 cua Decree 52, nguoi mua duoc tra hang."
    matched = filter_used_citations(
        loose_answer,
        [
            Citation(
                label=label,
                source_name="Decree 52",
                article="15",
                chunk_id="c-1",
                score=0.9,
            )
        ],
    )
    assert len(matched) == 1
    missed = filter_used_citations(
        loose_answer,
        [
            Citation(
                label="[Nguon: Other Policy, Dieu 15]",
                source_name="Other Policy",
                article="15",
                chunk_id="c-2",
                score=0.2,
            )
        ],
    )
    assert missed == []


def test_create_llm_client_factory() -> None:
    settings = Settings(_env_file=None, llm_provider="anthropic", anthropic_api_key="test-key")
    client = create_llm_client(settings)
    assert isinstance(client, AnthropicLLMClient)

    xai_settings = Settings(
        _env_file=None,
        llm_provider="xai",
        llm_model_name="grok-4.20-0309-non-reasoning",
        xai_api_key="xai-test",
    )
    xai_client = create_llm_client(xai_settings)
    assert isinstance(xai_client, OpenAICompatibleLLMClient)
    assert xai_client.base_url == "https://api.x.ai/v1"

    groq_settings = Settings(
        _env_file=None,
        llm_provider="groq",
        llm_model_name="llama-3.3-70b-versatile",
        groq_api_key="gsk-test",
    )
    groq_client = create_llm_client(groq_settings)
    assert isinstance(groq_client, OpenAICompatibleLLMClient)
    assert groq_client.base_url == "https://api.groq.com/openai/v1"

    bad_settings = Settings(_env_file=None, llm_provider="unknown_provider")
    with pytest.raises(ValueError):
        create_llm_client(bad_settings)


def test_chat_endpoint_non_streaming_and_no_context_filter() -> None:
    pipeline, llm = _build_chat_pipeline(
        ["Buyers can return defective goods within 7 days [Ngu\u1ed3n: Decree 52/2013/ND-CP, \u0110i\u1ec1u 10]."]
    )
    app = create_app()
    app.dependency_overrides[get_chat_pipeline] = lambda: pipeline
    client = TestClient(app)

    response = client.post(
        "/chat",
        json={
            "query": "What is the return window for defective goods?",
            "filters": {"effective_status": "active", "source_type": "decree"},
            "stream": False,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["has_context"] is True
    assert "Buyers can return defective goods within 7 days" in payload["answer"]
    assert pipeline.prompt_config.disclaimer in payload["answer"]
    assert len(payload["citations"]) == 1
    assert payload["citations"][0]["article"] == "10"
    assert llm.call_count == 1

    no_context_response = client.post(
        "/chat",
        json={
            "query": "What is the return window?",
            "filters": {"effective_status": "expired"},
            "stream": False,
        },
    )
    assert no_context_response.status_code == 200
    no_context_payload = no_context_response.json()
    assert no_context_payload["has_context"] is False
    assert pipeline.prompt_config.no_context_response in no_context_payload["answer"]
    assert pipeline.prompt_config.disclaimer in no_context_payload["answer"]
    assert no_context_payload["citations"] == []
    assert llm.call_count == 1


def test_greeting_without_source_reference_returns_no_citations() -> None:
    pipeline, _ = _build_chat_pipeline(["Hello! How can I help you with e-commerce policies?"])
    app = create_app()
    app.dependency_overrides[get_chat_pipeline] = lambda: pipeline
    client = TestClient(app)

    response = client.post("/chat", json={"query": "hello", "stream": False})

    assert response.status_code == 200
    payload = response.json()
    assert payload["citations"] == []


def test_chat_endpoint_sse_streaming() -> None:
    pipeline, _ = _build_chat_pipeline(
        ["Return window ", "is 7 days [Ngu\u1ed3n: Decree 52/2013/ND-CP, \u0110i\u1ec1u 10]."]
    )
    app = create_app()
    app.dependency_overrides[get_chat_pipeline] = lambda: pipeline
    client = TestClient(app)

    with client.stream(
        "POST",
        "/chat",
        json={"query": "Return window?", "stream": True},
    ) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]
        raw_body = "".join(response.iter_text())

    frames = [block.strip() for block in raw_body.strip().split("\n\n") if block.strip()]
    events: list[tuple[str, dict[str, object]]] = []
    for frame in frames:
        event_name = ""
        data_str = ""
        for line in frame.split("\n"):
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_str = line[len("data: ") :]
        events.append((event_name, json.loads(data_str)))

    token_text = "".join(str(data["text"]) for name, data in events if name == "token")
    assert "Return window is 7 days" in token_text
    assert pipeline.prompt_config.disclaimer in token_text

    citation_events = [data for name, data in events if name == "citations"]
    assert len(citation_events) == 1
    assert len(citation_events[0]["citations"]) == 1

    done_events = [data for name, data in events if name == "done"]
    assert done_events == [{"has_context": True}]


def test_compact_history_trims_window_and_strips_disclaimer() -> None:
    disclaimer = "Note: reference only."
    raw = [
        ChatMessage(role="user", content=f"Question {i}")
        if i % 2 == 0
        else ChatMessage(role="assistant", content=f"{'A' * 100}\n\n{disclaimer}")
        for i in range(8)
    ]

    compacted = compact_history(
        raw,
        disclaimer=disclaimer,
        max_messages=4,
        max_assistant_chars=30,
    )

    assert len(compacted) == 4
    assert compacted[0].content == "Question 4"
    assert disclaimer not in compacted[1].content
    assert compacted[1].content.endswith("...")
    assert len(compacted[1].content) <= 33


def test_chat_endpoint_with_history_triggers_query_rewrite() -> None:
    pipeline, llm = _build_chat_pipeline(
        ["Defective goods return window is 7 days [Ngu\u1ed3n: Decree 52/2013/ND-CP, \u0110i\u1ec1u 10]."]
    )
    app = create_app()
    app.dependency_overrides[get_chat_pipeline] = lambda: pipeline
    client = TestClient(app)

    response = client.post(
        "/chat",
        json={
            "query": "What if I changed my mind?",
            "history": [
                {"role": "user", "content": "Can I return defective items?"},
                {"role": "assistant", "content": "Yes, within 7 days."},
            ],
            "stream": False,
        },
    )

    assert response.status_code == 200
    assert llm.call_count == 2
    assert "Recent conversation:" in llm.last_user_prompt


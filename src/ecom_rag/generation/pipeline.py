from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from ecom_rag.generation.citation import (
    Citation,
    append_disclaimer,
    build_citations,
    filter_used_citations,
    format_context_blocks,
)
from ecom_rag.generation.llm_client import LLMClient
from ecom_rag.generation.prompts import (
    ChatMessage,
    PromptConfig,
    build_rewrite_prompt,
    build_user_prompt,
    compact_history,
)
from ecom_rag.retrieval.reranker import RetrievalPipeline
from ecom_rag.retrieval.vector_store import MetadataFilter, RetrievedChunk


class ChatResponseData(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    has_context: bool
    rewritten_query: str | None = None


class RAGChatPipeline:
    def __init__(
        self,
        retrieval_pipeline: RetrievalPipeline,
        llm_client: LLMClient,
        prompt_config: PromptConfig,
        min_rerank_score: float | None = None,
        max_history_messages: int = 6,
        max_history_assistant_chars: int = 350,
    ) -> None:
        self.retrieval_pipeline = retrieval_pipeline
        self.llm_client = llm_client
        self.prompt_config = prompt_config
        self.min_rerank_score = min_rerank_score
        self.max_history_messages = max_history_messages
        self.max_history_assistant_chars = max_history_assistant_chars

    def _filter_by_score(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if self.min_rerank_score is None:
            return chunks
        return [
            item
            for item in chunks
            if item.rerank_score is None or item.rerank_score >= self.min_rerank_score
        ]

    def _is_no_context_answer(self, text: str) -> bool:
        return self.prompt_config.no_context_response.strip().lower() in text.strip().lower()

    def _prepare_history(self, history: list[ChatMessage] | None) -> list[ChatMessage]:
        return compact_history(
            history=history,
            disclaimer=self.prompt_config.disclaimer,
            max_messages=self.max_history_messages,
            max_assistant_chars=self.max_history_assistant_chars,
        )

    def _resolve_search_query(
        self,
        query: str,
        compacted_history: list[ChatMessage],
    ) -> str:
        if not compacted_history:
            return query
        rewrite_prompt = build_rewrite_prompt(query, compacted_history)
        rewritten = self.llm_client.generate(
            system_prompt=self.prompt_config.query_rewrite_system_prompt,
            user_prompt=rewrite_prompt,
        ).strip()
        return rewritten or query

    def answer(
        self,
        query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
    ) -> ChatResponseData:
        compacted_history = self._prepare_history(history)
        search_query = self._resolve_search_query(query, compacted_history)

        retrieved = self._filter_by_score(
            self.retrieval_pipeline.retrieve(
                query=search_query,
                metadata_filter=metadata_filter,
                top_k=top_k,
            )
        )
        if not retrieved:
            return ChatResponseData(
                answer=append_disclaimer(
                    self.prompt_config.no_context_response,
                    self.prompt_config.disclaimer,
                ),
                citations=[],
                retrieved_chunks=[],
                has_context=False,
                rewritten_query=search_query if compacted_history else None,
            )

        context_blocks = format_context_blocks(retrieved, self.prompt_config)
        user_prompt = build_user_prompt(
            query,
            context_blocks,
            self.prompt_config,
            history=compacted_history,
        )
        raw_answer = self.llm_client.generate(
            system_prompt=self.prompt_config.system_prompt,
            user_prompt=user_prompt,
        )

        has_context = not self._is_no_context_answer(raw_answer)
        all_citations = build_citations(retrieved, self.prompt_config) if has_context else []
        citations = filter_used_citations(raw_answer, all_citations)
        final_answer = append_disclaimer(raw_answer, self.prompt_config.disclaimer)

        return ChatResponseData(
            answer=final_answer,
            citations=citations,
            retrieved_chunks=retrieved,
            has_context=has_context,
            rewritten_query=search_query if compacted_history else None,
        )

    def stream_answer(
        self,
        query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
    ) -> Iterator[dict[str, Any]]:
        compacted_history = self._prepare_history(history)
        search_query = self._resolve_search_query(query, compacted_history)

        retrieved = self._filter_by_score(
            self.retrieval_pipeline.retrieve(
                query=search_query,
                metadata_filter=metadata_filter,
                top_k=top_k,
            )
        )
        if not retrieved:
            fallback = append_disclaimer(
                self.prompt_config.no_context_response,
                self.prompt_config.disclaimer,
            )
            yield {"event": "token", "data": {"text": fallback}}
            yield {"event": "citations", "data": {"citations": []}}
            yield {"event": "done", "data": {"has_context": False}}
            return

        context_blocks = format_context_blocks(retrieved, self.prompt_config)
        user_prompt = build_user_prompt(
            query,
            context_blocks,
            self.prompt_config,
            history=compacted_history,
        )

        collected_parts: list[str] = []
        for token in self.llm_client.stream(
            system_prompt=self.prompt_config.system_prompt,
            user_prompt=user_prompt,
        ):
            collected_parts.append(token)
            yield {"event": "token", "data": {"text": token}}

        raw_answer = "".join(collected_parts).strip()
        if self.prompt_config.disclaimer and self.prompt_config.disclaimer not in raw_answer:
            suffix = f"\n\n{self.prompt_config.disclaimer}"
            yield {"event": "token", "data": {"text": suffix}}

        has_context = not self._is_no_context_answer(raw_answer)
        all_citations = build_citations(retrieved, self.prompt_config) if has_context else []
        citations = filter_used_citations(raw_answer, all_citations)
        yield {
            "event": "citations",
            "data": {"citations": [citation.model_dump() for citation in citations]},
        }
        yield {"event": "done", "data": {"has_context": has_context}}

import logging
from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel

from ecom_rag.generation.citation import (
    Citation,
    append_disclaimer,
    build_citations,
    clean_answer,
    filter_used_citations,
    format_context_blocks,
)
from ecom_rag.generation.llm_client import LLMClient, TokenUsage
from ecom_rag.generation.prompts import (
    ChatMessage,
    PromptConfig,
    build_rewrite_prompt,
    build_user_prompt,
    compact_history,
)
from ecom_rag.retrieval.reranker import RetrievalPipeline
from ecom_rag.retrieval.vector_store import MetadataFilter, RetrievedChunk

logger = logging.getLogger(__name__)


def _merge_usage(first: TokenUsage | None, second: TokenUsage | None) -> TokenUsage | None:
    if first is None:
        return second
    if second is None:
        return first
    return TokenUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        completion_tokens=first.completion_tokens + second.completion_tokens,
        total_tokens=first.total_tokens + second.total_tokens,
    )


class ChatResponseData(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: list[RetrievedChunk]
    has_context: bool
    rewritten_query: str | None = None
    usage: TokenUsage | None = None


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

    def _retrieve(
        self,
        query: str,
        search_query: str,
        metadata_filter: MetadataFilter | None,
        top_k: int | None,
    ) -> list[RetrievedChunk]:
        queries = [query]
        if search_query.strip() and search_query.strip() != query.strip():
            queries.append(search_query)
        return self._filter_by_score(
            self.retrieval_pipeline.retrieve_many(
                queries=queries,
                rerank_query=query,
                metadata_filter=metadata_filter,
                top_k=top_k,
            )
        )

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
    ) -> tuple[str, TokenUsage | None]:
        if not compacted_history:
            return query, None
        rewrite_prompt = build_rewrite_prompt(query, compacted_history)
        rewritten = self.llm_client.generate(
            system_prompt=self.prompt_config.query_rewrite_system_prompt,
            user_prompt=rewrite_prompt,
        ).strip()
        return rewritten or query, self.llm_client.last_usage

    def _log_usage(self, mode: str, usage: TokenUsage | None, retrieved_count: int) -> None:
        if usage is None:
            logger.info("Chat (%s) completed | retrieved=%d | usage=unavailable", mode, retrieved_count)
            return
        logger.info(
            "Chat (%s) completed | retrieved=%d | prompt_tokens=%d completion_tokens=%d total_tokens=%d",
            mode,
            retrieved_count,
            usage.prompt_tokens,
            usage.completion_tokens,
            usage.total_tokens,
        )

    def answer(
        self,
        query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
    ) -> ChatResponseData:
        compacted_history = self._prepare_history(history)
        search_query, rewrite_usage = self._resolve_search_query(query, compacted_history)

        retrieved = self._retrieve(query, search_query, metadata_filter, top_k)
        if not retrieved:
            self._log_usage("json", rewrite_usage, 0)
            return ChatResponseData(
                answer=append_disclaimer(
                    self.prompt_config.no_context_response,
                    self.prompt_config.disclaimer,
                ),
                citations=[],
                retrieved_chunks=[],
                has_context=False,
                rewritten_query=search_query if compacted_history else None,
                usage=rewrite_usage,
            )

        context_blocks = format_context_blocks(retrieved, self.prompt_config)
        user_prompt = build_user_prompt(
            query,
            context_blocks,
            self.prompt_config,
            history=compacted_history,
        )
        raw_answer = clean_answer(
            self.llm_client.generate(
                system_prompt=self.prompt_config.system_prompt,
                user_prompt=user_prompt,
            )
        )
        total_usage = _merge_usage(rewrite_usage, self.llm_client.last_usage)
        self._log_usage("json", total_usage, len(retrieved))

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
            usage=total_usage,
        )

    def stream_answer(
        self,
        query: str,
        metadata_filter: MetadataFilter | None = None,
        top_k: int | None = None,
        history: list[ChatMessage] | None = None,
    ) -> Iterator[dict[str, Any]]:
        compacted_history = self._prepare_history(history)
        search_query, rewrite_usage = self._resolve_search_query(query, compacted_history)

        retrieved = self._retrieve(query, search_query, metadata_filter, top_k)
        if not retrieved:
            self._log_usage("stream", rewrite_usage, 0)
            fallback = append_disclaimer(
                self.prompt_config.no_context_response,
                self.prompt_config.disclaimer,
            )
            yield {"event": "token", "data": {"text": fallback}}
            yield {"event": "citations", "data": {"citations": []}}
            done_data: dict[str, Any] = {"has_context": False}
            if rewrite_usage is not None:
                done_data["usage"] = rewrite_usage.model_dump()
            yield {"event": "done", "data": done_data}
            return

        context_blocks = format_context_blocks(retrieved, self.prompt_config)
        user_prompt = build_user_prompt(
            query,
            context_blocks,
            self.prompt_config,
            history=compacted_history,
        )

        collected_parts: list[str] = []
        pending = ""
        for token in self.llm_client.stream(
            system_prompt=self.prompt_config.system_prompt,
            user_prompt=user_prompt,
        ):
            pending += token
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                cleaned_line = clean_answer(line)
                if not cleaned_line and line.strip():
                    continue
                piece = f"{cleaned_line}\n"
                collected_parts.append(piece)
                yield {"event": "token", "data": {"text": piece}}
        if pending:
            tail = clean_answer(pending)
            if tail:
                collected_parts.append(tail)
                yield {"event": "token", "data": {"text": tail}}

        total_usage = _merge_usage(rewrite_usage, self.llm_client.last_usage)
        self._log_usage("stream", total_usage, len(retrieved))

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
        done_payload: dict[str, Any] = {"has_context": has_context}
        if total_usage is not None:
            done_payload["usage"] = total_usage.model_dump()
        yield {"event": "done", "data": done_payload}

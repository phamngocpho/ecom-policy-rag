import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class PromptConfig(BaseModel):
    system_prompt: str = (
        "You are an e-commerce policy Q&A assistant. Answer strictly based on the provided "
        "context excerpts and cite every factual claim using the exact citation label shown "
        "with each excerpt. Do not speculate. If the context does not contain enough "
        "information, reply with the exact fallback message. When excerpts conflict, "
        "prefer law over decree, decree over circular, and circular over platform policy. "
        "Prefer active text over amended text, and both over expired text. A missing "
        "effective date is unknown, not newer. If a document is amended, follow the "
        "instrument named in amended_by for the articles it changes."
    )
    query_rewrite_system_prompt: str = (
        "Rewrite the latest user follow-up question into a single standalone search query "
        "using the recent conversation history. Return only the rewritten query text."
    )
    user_prompt_template: str = "Context:\n{context}\n\nQuestion:\n{question}\n\nAnswer:"
    no_context_response: str = "No relevant regulation was found."
    disclaimer: str = "Note: This information is for reference only and is not legal advice."
    citation_prefix: str = "Source"
    article_label: str = "Article"
    clause_label: str = "Clause"
    section_label: str = "Section"


def load_prompt_config(path: Path | None) -> PromptConfig:
    if path and path.is_file():
        data = json.loads(path.read_text(encoding="utf-8"))
        return PromptConfig.model_validate(data)
    return PromptConfig()


def compact_history(
    history: list[ChatMessage] | None,
    disclaimer: str = "",
    max_messages: int = 6,
    max_assistant_chars: int = 350,
) -> list[ChatMessage]:
    if not history:
        return []

    recent = history[-max_messages:]
    compacted: list[ChatMessage] = []
    for message in recent:
        text = message.content.strip()
        if not text:
            continue
        if message.role == "assistant":
            if disclaimer:
                text = text.replace(disclaimer, "").strip()
            if len(text) > max_assistant_chars:
                text = f"{text[:max_assistant_chars].rstrip()}..."
        compacted.append(ChatMessage(role=message.role, content=text))
    return compacted


def format_history_block(history: list[ChatMessage]) -> str:
    lines = [f"{msg.role.capitalize()}: {msg.content}" for msg in history]
    return "\n".join(lines)


def build_rewrite_prompt(question: str, history: list[ChatMessage]) -> str:
    history_text = format_history_block(history)
    return f"Recent conversation:\n{history_text}\n\nLatest question:\n{question}\n\nStandalone query:"


def build_user_prompt(
    question: str,
    context_blocks: list[str],
    config: PromptConfig,
    history: list[ChatMessage] | None = None,
) -> str:
    joined_context = "\n\n---\n\n".join(context_blocks)
    base_prompt = config.user_prompt_template.format(context=joined_context, question=question)
    if not history:
        return base_prompt
    history_block = format_history_block(history)
    return f"Recent conversation:\n{history_block}\n\n{base_prompt}"

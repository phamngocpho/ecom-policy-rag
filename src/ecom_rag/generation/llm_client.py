import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel

from ecom_rag.config import Settings

if TYPE_CHECKING:
    from anthropic import Anthropic

PROVIDER_BASE_URLS: dict[str, str] = {
    "xai": "https://api.x.ai/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openai": "https://api.openai.com/v1",
}


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class LLMClient(ABC):
    last_usage: TokenUsage | None = None

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str: ...

    @abstractmethod
    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]: ...


class AnthropicLLMClient(LLMClient):
    def __init__(
        self,
        api_key: str | None,
        model_name: str = "claude-3-5-sonnet-20241022",
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.last_usage: TokenUsage | None = None
        self._client: Anthropic | None = None

    @property
    def client(self) -> "Anthropic":
        if self._client is None:
            if not self.api_key:
                raise ValueError("ANTHROPIC_API_KEY is required for AnthropicLLMClient")
            from anthropic import Anthropic

            self._client = Anthropic(api_key=self.api_key)
        return self._client

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.last_usage = None
        response = self.client.messages.create(
            model=self.model_name,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        usage = getattr(response, "usage", None)
        if usage is not None:
            prompt_t = int(getattr(usage, "input_tokens", 0) or 0)
            completion_t = int(getattr(usage, "output_tokens", 0) or 0)
            self.last_usage = TokenUsage(
                prompt_tokens=prompt_t,
                completion_tokens=completion_t,
                total_tokens=prompt_t + completion_t,
            )
        parts = [block.text for block in response.content if getattr(block, "type", None) == "text"]
        return "".join(parts).strip()

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        self.last_usage = None
        with self.client.messages.stream(
            model=self.model_name,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        ) as stream:
            yield from stream.text_stream
            final_msg = stream.get_final_message()
            usage = getattr(final_msg, "usage", None)
            if usage is not None:
                prompt_t = int(getattr(usage, "input_tokens", 0) or 0)
                completion_t = int(getattr(usage, "output_tokens", 0) or 0)
                self.last_usage = TokenUsage(
                    prompt_tokens=prompt_t,
                    completion_tokens=completion_t,
                    total_tokens=prompt_t + completion_t,
                )


class OpenAICompatibleLLMClient(LLMClient):
    def __init__(
        self,
        api_key: str | None,
        base_url: str,
        model_name: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.last_usage: TokenUsage | None = None

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ValueError("API key is required for OpenAICompatibleLLMClient")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _payload(self, system_prompt: str, user_prompt: str, stream: bool) -> dict[str, object]:
        payload: dict[str, object] = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    def _parse_usage(self, raw_usage: dict[str, object] | None) -> TokenUsage | None:
        if not isinstance(raw_usage, dict):
            return None
        prompt_t = int(raw_usage.get("prompt_tokens", 0) or 0)
        completion_t = int(raw_usage.get("completion_tokens", 0) or 0)
        total_t = int(raw_usage.get("total_tokens", prompt_t + completion_t) or 0)
        return TokenUsage(
            prompt_tokens=prompt_t,
            completion_tokens=completion_t,
            total_tokens=total_t,
        )

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.last_usage = None
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=self._payload(system_prompt, user_prompt, stream=False),
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        self.last_usage = self._parse_usage(data.get("usage"))
        content = data["choices"][0]["message"]["content"]
        return str(content).strip()

    def stream(self, system_prompt: str, user_prompt: str) -> Iterator[str]:
        self.last_usage = None
        with httpx.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers=self._headers(),
            json=self._payload(system_prompt, user_prompt, stream=True),
            timeout=self.timeout_seconds,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                raw_data = line[len("data: ") :].strip()
                if raw_data == "[DONE]":
                    break
                chunk = json.loads(raw_data)
                if chunk.get("usage"):
                    self.last_usage = self._parse_usage(chunk["usage"])
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta", {})
                text = delta.get("content")
                if text:
                    yield str(text)


def create_llm_client(settings: Settings) -> LLMClient:
    provider = settings.llm_provider.strip().lower()
    if provider == "anthropic":
        return AnthropicLLMClient(
            api_key=settings.anthropic_api_key or settings.llm_api_key,
            model_name=settings.llm_model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if provider in PROVIDER_BASE_URLS or provider == "openai_compatible":
        base_url = settings.llm_base_url or PROVIDER_BASE_URLS.get(provider)
        if not base_url:
            raise ValueError("LLM_BASE_URL is required for openai_compatible provider")
        api_key = settings.llm_api_key
        if provider == "xai":
            api_key = settings.xai_api_key or settings.llm_api_key
        elif provider == "groq":
            api_key = settings.groq_api_key or settings.llm_api_key
        return OpenAICompatibleLLMClient(
            api_key=api_key,
            base_url=base_url,
            model_name=settings.llm_model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")

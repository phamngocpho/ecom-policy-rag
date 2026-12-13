import math
import time
from typing import TYPE_CHECKING, Any, Protocol

import httpx

from ecom_rag.config import Settings

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"


class DenseEmbedder(Protocol):
    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> "SentenceTransformer":
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        dim = self.model.get_sentence_embedding_dimension()
        if dim is None:
            sample = self.embed_query("dimension_probe")
            return len(sample)
        return int(dim)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


class GeminiEmbedder:
    def __init__(
        self,
        api_key: str | None,
        model_name: str = "gemini-embedding-001",
        batch_size: int = 32,
        output_dimensionality: int | None = None,
        base_url: str = GEMINI_API_BASE_URL,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name.removeprefix("models/")
        self.batch_size = min(batch_size, 100)
        self.output_dimensionality = output_dimensionality
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._dimension: int | None = output_dimensionality

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbedder")
        return {
            "x-goog-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def _build_request_item(self, text: str, task_type: str) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": f"models/{self.model_name}",
            "content": {"parts": [{"text": text}]},
            "taskType": task_type,
        }
        if self.output_dimensionality is not None:
            payload["outputDimensionality"] = self.output_dimensionality
        return payload

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            sample = self.embed_query("dimension_probe")
            self._dimension = len(sample)
        return self._dimension

    def _post_with_retry(self, url: str, payload: dict[str, Any]) -> httpx.Response:
        delays = (5.0, 15.0, 30.0, 60.0, 60.0)
        last_response: httpx.Response | None = None
        for attempt in range(len(delays) + 1):
            response = httpx.post(
                url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout_seconds,
            )
            if response.status_code not in {429, 503}:
                response.raise_for_status()
                return response
            last_response = response
            if attempt < len(delays):
                retry_after = response.headers.get("retry-after")
                wait_seconds = float(retry_after) if retry_after and retry_after.isdigit() else delays[attempt]
                time.sleep(wait_seconds)
        if last_response is not None:
            last_response.raise_for_status()
        raise RuntimeError("Embedding request failed after retries")

    def embed_query(self, text: str) -> list[float]:
        url = f"{self.base_url}/models/{self.model_name}:embedContent"
        response = self._post_with_retry(url, self._build_request_item(text, "RETRIEVAL_QUERY"))
        values = [float(v) for v in response.json()["embedding"]["values"]]
        self._dimension = len(values)
        return _l2_normalize(values)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/models/{self.model_name}:batchEmbedContents"
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            if start > 0:
                time.sleep(1.0)
            batch = texts[start : start + self.batch_size]
            body = {
                "requests": [
                    self._build_request_item(text, "RETRIEVAL_DOCUMENT") for text in batch
                ]
            }
            response = self._post_with_retry(url, body)
            for item in response.json()["embeddings"]:
                values = [float(v) for v in item["values"]]
                self._dimension = len(values)
                all_vectors.append(_l2_normalize(values))
        return all_vectors


def create_embedder(settings: Settings) -> DenseEmbedder:
    provider = settings.embedding_provider.strip().lower()
    if provider == "sentence_transformers":
        return SentenceTransformerEmbedder(
            model_name=settings.embedding_model_name,
            device=settings.embedding_device,
            batch_size=settings.embedding_batch_size,
        )
    if provider == "gemini":
        model_name = settings.embedding_model_name
        if model_name == "BAAI/bge-m3":
            model_name = "gemini-embedding-001"
        return GeminiEmbedder(
            api_key=settings.gemini_api_key,
            model_name=model_name,
            batch_size=settings.embedding_batch_size,
            output_dimensionality=settings.embedding_output_dim,
        )
    if provider == "jina":
        model_name = settings.embedding_model_name
        if model_name in {"BAAI/bge-m3", "gemini-embedding-001"}:
            model_name = "jina-embeddings-v3"
        return JinaEmbedder(
            api_key=settings.jina_api_key,
            model_name=model_name,
            batch_size=settings.embedding_batch_size,
            output_dimensionality=settings.embedding_output_dim,
        )
    raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")


class JinaEmbedder:
    def __init__(
        self,
        api_key: str | None,
        model_name: str = "jina-embeddings-v3",
        batch_size: int = 32,
        output_dimensionality: int | None = None,
        api_url: str = JINA_EMBEDDINGS_URL,
        timeout_seconds: float = 60.0,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.batch_size = min(batch_size, 100)
        self.output_dimensionality = output_dimensionality
        self.api_url = api_url
        self.timeout_seconds = timeout_seconds
        self._dimension: int | None = output_dimensionality

    def _headers(self) -> dict[str, str]:
        if not self.api_key:
            raise ValueError("JINA_API_KEY is required for JinaEmbedder")
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _post_with_retry(self, payload: dict[str, Any]) -> httpx.Response:
        delays = (2.0, 5.0, 15.0, 30.0)
        last_response: httpx.Response | None = None
        for attempt in range(len(delays) + 1):
            response = httpx.post(
                self.api_url,
                headers=self._headers(),
                json=payload,
                timeout=self.timeout_seconds,
            )
            if response.status_code not in {429, 503}:
                response.raise_for_status()
                return response
            last_response = response
            if attempt < len(delays):
                time.sleep(delays[attempt])
        if last_response is not None:
            last_response.raise_for_status()
        raise RuntimeError("Jina embedding request failed after retries")

    def _embed_batch(self, texts: list[str], task: str) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "task": task,
            "input": texts,
        }
        if self.output_dimensionality is not None:
            payload["dimensions"] = self.output_dimensionality
        response = self._post_with_retry(payload)
        items = sorted(response.json()["data"], key=lambda item: int(item["index"]))
        vectors: list[list[float]] = []
        for item in items:
            values = [float(v) for v in item["embedding"]]
            self._dimension = len(values)
            vectors.append(_l2_normalize(values))
        return vectors

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            sample = self.embed_query("dimension_probe")
            self._dimension = len(sample)
        return self._dimension

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text], task="retrieval.query")[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            all_vectors.extend(self._embed_batch(batch, task="retrieval.passage"))
        return all_vectors

"""HTTP-based embedders for OpenAI-compatible and Ollama endpoints."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from ..errors import EmbedderError
from ..vectors import unit_vector


def _require_httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise EmbedderError(
            "EMBEDDER_UNAVAILABLE",
            "HTTP embedders require httpx. Install with: pip install 'intent-router-py[http]'",
        ) from exc
    return httpx


class OpenAICompatibleEmbedder:
    """Embedder calling an OpenAI-compatible ``POST /embeddings`` endpoint."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        dimension: int | None = None,
        timeout_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self._httpx = _require_httpx()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension = dimension
        self._owns_client = client is None
        self._client = client or self._httpx.Client(timeout=timeout_seconds)

        resolved_key = api_key
        if resolved_key is None and api_key_env:
            resolved_key = os.getenv(api_key_env)
        self._api_key = resolved_key

    @property
    def model_id(self) -> str:
        return f"openai:{self._model}"

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload: dict[str, Any] = {"model": self._model, "input": list(texts)}
        try:
            response = self._client.post(
                f"{self._base_url}/embeddings",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            body = response.json()
        except self._httpx.HTTPError as exc:
            raise EmbedderError("EMBEDDER_HTTP_ERROR", f"Embedding request failed: {exc}", retryable=True) from exc
        except ValueError as exc:
            raise EmbedderError("EMBEDDER_RESPONSE_INVALID", f"Invalid JSON response: {exc}") from exc

        items = body.get("data")
        if not isinstance(items, list) or len(items) != len(texts):
            raise EmbedderError(
                "ROUTER_VECTOR",
                "Embedding endpoint returned a mismatched number of vectors.",
            )

        sorted_items = sorted(items, key=lambda item: int(item.get("index", 0)))
        vectors: list[list[float]] = []
        for item in sorted_items:
            raw = item.get("embedding")
            if not isinstance(raw, list):
                raise EmbedderError("ROUTER_VECTOR", "Missing 'embedding' list in response item.")
            vectors.append(list(unit_vector(raw, self._dimension)))
        return vectors

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()


class OllamaEmbedder:
    """Embedder calling a local or remote Ollama ``POST /api/embed`` endpoint."""

    def __init__(
        self,
        *,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        dimension: int | None = None,
        timeout_seconds: float = 30.0,
        client: Any | None = None,
    ) -> None:
        self._httpx = _require_httpx()
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._dimension = dimension
        self._owns_client = client is None
        self._client = client or self._httpx.Client(timeout=timeout_seconds)

    @property
    def model_id(self) -> str:
        return f"ollama:{self._model}"

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []

        payload = {"model": self._model, "input": list(texts)}
        try:
            response = self._client.post(f"{self._base_url}/api/embed", json=payload)
            response.raise_for_status()
            body = response.json()
        except self._httpx.HTTPError as exc:
            raise EmbedderError("EMBEDDER_HTTP_ERROR", f"Ollama embedding request failed: {exc}", retryable=True) from exc
        except ValueError as exc:
            raise EmbedderError("EMBEDDER_RESPONSE_INVALID", f"Invalid JSON response: {exc}") from exc

        raw_embeddings = body.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
            raise EmbedderError(
                "ROUTER_VECTOR",
                "Ollama endpoint returned a mismatched number of embeddings.",
            )

        return [list(unit_vector(vec, self._dimension)) for vec in raw_embeddings]

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

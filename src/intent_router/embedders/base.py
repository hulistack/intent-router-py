"""Embedder protocol and callable wrapper."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

from ..vectors import unit_vector


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by synchronous embedding providers."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the embedding model used for cache keys."""
        ...

    @property
    def dimension(self) -> int | None:
        """Expected embedding dimension, or None if determined dynamically."""
        ...

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a non-empty sequence of strings into float vectors."""
        ...

    def close(self) -> None:
        """Release underlying resources."""
        ...


class CallableEmbedder:
    """Adapter wrapping a simple Python callable as an ``Embedder``."""

    def __init__(
        self,
        fn: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        *,
        model_id: str = "callable",
        dimension: int | None = None,
        normalize: bool = True,
    ) -> None:
        self._fn = fn
        self._model_id = model_id
        self._dimension = dimension
        self._normalize = normalize

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int | None:
        return self._dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        raw_vectors = self._fn(list(texts))
        if self._normalize:
            return [list(unit_vector(vec, self._dimension)) for vec in raw_vectors]
        return [list(float(x) for x in vec) for vec in raw_vectors]

    def close(self) -> None:
        return None

"""Embedder abstractions, factories, and pinned artifact utilities."""

from __future__ import annotations

from ..config import EmbedderConfig
from ..errors import ConfigError
from .artifacts import (
    EMBEDDING_REVISION,
    MULTILINGUAL_E5_SMALL_ARTIFACTS,
    ModelArtifact,
    provision_models,
    verify_artifact,
    verify_models,
)
from .base import CallableEmbedder, Embedder
from .http import OllamaEmbedder, OpenAICompatibleEmbedder
from .onnx import OnnxE5Embedder


def create_embedder(config: EmbedderConfig) -> Embedder | None:
    """Instantiate an ``Embedder`` from an ``EmbedderConfig``."""
    if config.provider in {"none", "custom"}:
        return None

    if config.provider == "onnx":
        if not config.model_dir:
            raise ConfigError("embedder.model_dir is required when embedder.provider is 'onnx'.")
        return OnnxE5Embedder(
            model_dir=config.model_dir,
            verify_checksums=config.verify_checksums,
            max_tokens=config.max_tokens,
            threads=config.threads,
            dimension=config.dimension or 384,
        )

    if config.provider == "openai":
        if not config.model:
            raise ConfigError("embedder.model is required when embedder.provider is 'openai'.")
        return OpenAICompatibleEmbedder(
            model=config.model,
            base_url=config.base_url or "https://api.openai.com/v1",
            api_key_env=config.api_key_env or "OPENAI_API_KEY",
            dimension=config.dimension,
            timeout_seconds=config.timeout_seconds,
        )

    if config.provider == "ollama":
        if not config.model:
            raise ConfigError("embedder.model is required when embedder.provider is 'ollama'.")
        return OllamaEmbedder(
            model=config.model,
            base_url=config.base_url or "http://127.0.0.1:11434",
            dimension=config.dimension,
            timeout_seconds=config.timeout_seconds,
        )

    raise ConfigError(f"Unsupported embedder provider: {config.provider}")


__all__ = [
    "EMBEDDING_REVISION",
    "MULTILINGUAL_E5_SMALL_ARTIFACTS",
    "CallableEmbedder",
    "Embedder",
    "ModelArtifact",
    "OllamaEmbedder",
    "OnnxE5Embedder",
    "OpenAICompatibleEmbedder",
    "create_embedder",
    "provision_models",
    "verify_artifact",
    "verify_models",
]

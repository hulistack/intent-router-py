"""Configuration-driven hybrid SQLite RAG intent router for AI agent tool selection."""

from __future__ import annotations

from .adapters import extract_tool_name
from .config import (
    EmbedderConfig,
    RetrievalMode,
    RouterConfig,
    RoutingConfig,
    StorageConfig,
    ToolDefinition,
    export_json_schema,
    load_config,
    load_config_dict,
)
from .embedders import (
    EMBEDDING_REVISION,
    MULTILINGUAL_E5_SMALL_ARTIFACTS,
    CallableEmbedder,
    Embedder,
    ModelArtifact,
    OllamaEmbedder,
    OnnxE5Embedder,
    OpenAICompatibleEmbedder,
    create_embedder,
    provision_models,
    verify_artifact,
    verify_models,
)
from .errors import (
    ArtifactError,
    ConfigError,
    EmbedderError,
    IntentRouterError,
    RouterNotReadyError,
    StorageError,
)
from .models import MatchedAnchor, RoutingResult, ToolScore
from .router import IntentRouter
from .storage import IndexedAnchor, SQLiteToolStore, StoredTool
from .vectors import cosine_similarity, pack_vector, unit_vector, unpack_vector

__version__ = "0.1.0"

__all__ = [
    "EMBEDDING_REVISION",
    "MULTILINGUAL_E5_SMALL_ARTIFACTS",
    "ArtifactError",
    "CallableEmbedder",
    "ConfigError",
    "Embedder",
    "EmbedderConfig",
    "EmbedderError",
    "IndexedAnchor",
    "IntentRouter",
    "IntentRouterError",
    "MatchedAnchor",
    "ModelArtifact",
    "OllamaEmbedder",
    "OnnxE5Embedder",
    "OpenAICompatibleEmbedder",
    "RetrievalMode",
    "RouterConfig",
    "RouterNotReadyError",
    "RoutingConfig",
    "RoutingResult",
    "SQLiteToolStore",
    "StorageConfig",
    "StorageError",
    "StoredTool",
    "ToolDefinition",
    "ToolScore",
    "__version__",
    "cosine_similarity",
    "create_embedder",
    "export_json_schema",
    "extract_tool_name",
    "load_config",
    "load_config_dict",
    "pack_vector",
    "provision_models",
    "unit_vector",
    "unpack_vector",
    "verify_artifact",
    "verify_models",
]

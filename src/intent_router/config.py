"""Configuration models and YAML/JSON/TOML loaders for intent-router-py."""

from __future__ import annotations

import hashlib
import json
import tomllib
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .errors import ConfigError


class RetrievalMode(StrEnum):
    """Supported retrieval strategies for tool routing."""

    HYBRID = "hybrid"
    SEMANTIC = "semantic"
    LEXICAL = "lexical"


class ToolDefinition(BaseModel):
    """Declarative definition of a routable tool and its intent anchors."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1, description="Unique identifier of the tool.")
    name: str | None = Field(
        default=None,
        description="Optional display or callable name; defaults to id.",
    )
    description: str = Field(..., min_length=1, description="Human-readable tool description.")
    anchors: dict[str, list[str]] | list[str] = Field(
        default_factory=dict,
        description="Representative user utterances (flat list or locale-keyed mapping).",
    )
    tags: list[str] = Field(default_factory=list, description="Optional tags for filtering.")
    always_include: bool = Field(
        default=False,
        description="If true, include this tool even when its score is below threshold.",
    )
    enabled: bool = Field(default=True, description="Whether this tool participates in routing.")
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary metadata returned with routing results.",
    )

    @field_validator("id", "description")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Value must not be empty or whitespace.")
        return stripped

    @field_validator("name")
    @classmethod
    def _strip_optional_name(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    @field_validator("tags")
    @classmethod
    def _normalize_tags(cls, value: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in value:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result

    @property
    def display_name(self) -> str:
        """Return the tool name, falling back to its id."""
        return self.name or self.id

    def iter_anchors(self, *, include_description: bool = True) -> list[tuple[str, str, str]]:
        """Return deduplicated ``(locale, kind, text)`` tuples for indexing."""
        collected: list[tuple[str, str, str]] = []
        seen: set[tuple[str, str, str]] = set()

        def _add(locale: str, kind: str, raw_text: str) -> None:
            text = raw_text.strip()
            if not text:
                return
            item = (locale, kind, text)
            if item not in seen:
                seen.add(item)
                collected.append(item)

        if isinstance(self.anchors, list):
            for text in self.anchors:
                _add("default", "anchor", text)
        else:
            for locale, texts in self.anchors.items():
                loc = locale.strip() or "default"
                for text in texts:
                    _add(loc, "anchor", text)

        if include_description:
            _add("default", "description", f"{self.display_name}: {self.description}")

        return collected


class RoutingConfig(BaseModel):
    """Scoring, thresholding, and candidate cap settings."""

    model_config = ConfigDict(extra="forbid")

    mode: RetrievalMode = Field(default=RetrievalMode.HYBRID)
    threshold: float = Field(default=0.45, ge=0.0, lt=1.0)
    max_tools: int = Field(default=5, ge=1, le=100)
    min_tools: int = Field(default=0, ge=0, le=100)
    semantic_weight: float = Field(default=0.7, ge=0.0, le=1.0)
    lexical_weight: float = Field(default=0.3, ge=0.0, le=1.0)
    include_description_as_anchor: bool = Field(default=True)
    query_prefix: str = Field(default="query: ")
    anchor_prefix: str = Field(default="query: ")

    @model_validator(mode="after")
    def _validate_bounds(self) -> RoutingConfig:
        if self.min_tools > self.max_tools:
            raise ValueError("min_tools cannot be greater than max_tools.")
        if self.mode == RetrievalMode.HYBRID and (self.semantic_weight + self.lexical_weight) <= 0.0:
            raise ValueError("Hybrid mode requires semantic_weight + lexical_weight > 0.")
        return self


class StorageConfig(BaseModel):
    """SQLite RAG storage settings."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(default=":memory:")
    auto_sync: bool = Field(default=True)
    wal_mode: bool = Field(default=True)


class EmbedderConfig(BaseModel):
    """Embedding backend configuration."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["onnx", "openai", "ollama", "none", "custom"] = Field(default="none")
    model: str | None = Field(default=None)
    model_dir: str | None = Field(default=None)
    base_url: str | None = Field(default=None)
    api_key_env: str | None = Field(default=None)
    dimension: int | None = Field(default=None, ge=1)
    max_tokens: int = Field(default=512, ge=1)
    timeout_seconds: float = Field(default=30.0, gt=0.0)
    threads: int = Field(default=1, ge=1)
    verify_checksums: bool = Field(default=True)


class RouterConfig(BaseModel):
    """Top-level configuration object defining tools, storage, embedder, and routing rules."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(default="1")
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    embedder: EmbedderConfig = Field(default_factory=EmbedderConfig)
    tools: list[ToolDefinition] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_unique_tool_ids(self) -> RouterConfig:
        seen: set[str] = set()
        duplicates: list[str] = []
        for tool in self.tools:
            if tool.id in seen:
                duplicates.append(tool.id)
            seen.add(tool.id)
        if duplicates:
            raise ValueError(f"Duplicate tool ids found: {', '.join(sorted(set(duplicates)))}")
        return self

    def enabled_tools(self) -> list[ToolDefinition]:
        """Return only enabled tool definitions in declaration order."""
        return [tool for tool in self.tools if tool.enabled]

    def fingerprint(self, embedder_id: str | None = None) -> str:
        """Compute a deterministic SHA-256 fingerprint for index cache validation."""
        payload = {
            "version": self.version,
            "embedder_id": embedder_id,
            "anchor_prefix": self.routing.anchor_prefix,
            "include_description_as_anchor": self.routing.include_description_as_anchor,
            "tools": [
                {
                    "id": tool.id,
                    "name": tool.display_name,
                    "description": tool.description,
                    "tags": tool.tags,
                    "always_include": tool.always_include,
                    "metadata": tool.metadata,
                    "anchors": tool.iter_anchors(
                        include_description=self.routing.include_description_as_anchor
                    ),
                }
                for tool in sorted(self.enabled_tools(), key=lambda t: t.id)
            ],
        }
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config_dict(data: Mapping[str, Any]) -> RouterConfig:
    """Validate an in-memory mapping into a ``RouterConfig``."""
    try:
        return RouterConfig.model_validate(dict(data))
    except ValidationError as exc:
        raise ConfigError(f"Configuration validation failed: {exc}") from exc


def load_config(path: str | Path) -> RouterConfig:
    """Load and validate a YAML, JSON, or TOML router configuration file."""
    config_path = Path(path).expanduser()
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}", code="CONFIG_NOT_FOUND")
    if not config_path.is_file():
        raise ConfigError(f"Configuration path is not a file: {config_path}", code="CONFIG_INVALID")

    resolved_path = config_path.resolve()
    base_dir = resolved_path.parent
    suffix = resolved_path.suffix.lower()

    try:
        raw_text = resolved_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Failed to read configuration file {resolved_path}: {exc}") from exc

    try:
        if suffix in {".yaml", ".yml"}:
            parsed = yaml.safe_load(raw_text)
        elif suffix == ".json":
            parsed = json.loads(raw_text)
        elif suffix == ".toml":
            parsed = tomllib.loads(raw_text)
        else:
            raise ConfigError(
                f"Unsupported config format '{suffix}'. Use .yaml, .yml, .json, or .toml."
            )
    except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to parse {resolved_path.name}: {exc}") from exc

    if not isinstance(parsed, Mapping):
        raise ConfigError("Top-level configuration must be a mapping/object.")

    config = load_config_dict(parsed)

    # Resolve relative filesystem paths relative to the config file directory.
    if config.storage.path != ":memory:":
        storage_path = Path(config.storage.path).expanduser()
        if not storage_path.is_absolute():
            config.storage.path = str((base_dir / storage_path).resolve())

    if config.embedder.model_dir is not None:
        model_dir = Path(config.embedder.model_dir).expanduser()
        if not model_dir.is_absolute():
            config.embedder.model_dir = str((base_dir / model_dir).resolve())

    return config


def export_json_schema() -> dict[str, Any]:
    """Return the JSON Schema dictionary for ``RouterConfig``."""
    return RouterConfig.model_json_schema()

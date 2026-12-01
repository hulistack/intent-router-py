"""Configuration-driven hybrid SQLite RAG intent router."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from time import perf_counter
from types import TracebackType
from typing import Any, Self, TypeVar, overload

from .adapters import extract_tool_name
from .config import RetrievalMode, RouterConfig, load_config, load_config_dict
from .embedders import Embedder, create_embedder
from .errors import ConfigError, EmbedderError, RouterNotReadyError
from .models import MatchedAnchor, RoutingResult, ToolScore
from .storage import IndexedAnchor, SQLiteToolStore, StoredTool
from .vectors import unit_vector

T = TypeVar("T")
F = TypeVar("F", bound=Callable[..., Any])


class IntentRouter:
    """Routes user queries to relevant tools using hybrid SQLite RAG."""

    def __init__(
        self,
        config: RouterConfig,
        *,
        embedder: Embedder | None = None,
        store: SQLiteToolStore | None = None,
    ) -> None:
        self._config = config
        self._owns_embedder = embedder is None
        self._embedder = embedder if embedder is not None else create_embedder(config.embedder)
        self._owns_store = store is None
        self._store = store if store is not None else SQLiteToolStore(
            config.storage.path, wal_mode=config.storage.wal_mode
        )
        self._warmed = False
        self._callables: dict[str, Callable[..., Any]] = {}

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        embedder: Embedder | None = None,
        warm: bool = False,
    ) -> IntentRouter:
        """Create a router from a YAML, JSON, or TOML configuration file."""
        config = load_config(path)
        router = cls(config, embedder=embedder)
        if warm:
            router.warm()
        return router

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        embedder: Embedder | None = None,
        warm: bool = False,
    ) -> IntentRouter:
        """Create a router from an in-memory configuration mapping."""
        config = load_config_dict(data)
        router = cls(config, embedder=embedder)
        if warm:
            router.warm()
        return router

    @property
    def config(self) -> RouterConfig:
        """Return the validated router configuration."""
        return self._config

    @property
    def store(self) -> SQLiteToolStore:
        """Return the underlying SQLite RAG store."""
        return self._store

    @property
    def cache_key(self) -> str:
        """Return the deterministic fingerprint for the current config and embedder."""
        embedder_id = self._embedder.model_id if self._embedder is not None else None
        return self._config.fingerprint(embedder_id=embedder_id)

    def ready(self) -> bool:
        """Return True when the router index is warmed and ready to route."""
        return self._warmed

    def warm(self, *, force: bool = False) -> bool:
        """Sync enabled tools and anchor embeddings into SQLite.

        Returns True if the store was re-indexed, or False on a cache hit.
        """
        mode = self._config.routing.mode
        if mode in (RetrievalMode.HYBRID, RetrievalMode.SEMANTIC) and self._embedder is None:
            raise ConfigError(
                "Semantic or hybrid mode requires an embedder "
                "(configure embedder.provider, pass embedder=..., or set routing.mode='lexical')."
            )

        if not force and self._store.is_synced(self.cache_key):
            self._warmed = True
            return False

        enabled_tools = self._config.enabled_tools()
        if not enabled_tools:
            raise ConfigError("At least one tool must have enabled=true.")

        raw_anchors: list[tuple[str, str, str, str]] = []
        include_desc = self._config.routing.include_description_as_anchor
        for tool in enabled_tools:
            for locale, kind, text in tool.iter_anchors(include_description=include_desc):
                raw_anchors.append((tool.id, locale, kind, text))

        indexed_anchors: list[IndexedAnchor] = []
        dimension: int | None = self._embedder.dimension if self._embedder is not None else None

        if self._embedder is not None and raw_anchors:
            prefix = self._config.routing.anchor_prefix
            texts = [f"{prefix}{text}" for _, _, _, text in raw_anchors]
            raw_vectors = self._embedder.embed(texts)
            if len(raw_vectors) != len(raw_anchors):
                raise EmbedderError(
                    "ROUTER_VECTOR",
                    f"Anchor embedding count mismatch: expected {len(raw_anchors)}, got {len(raw_vectors)}.",
                )
            expected_dim = self._embedder.dimension
            for (tool_id, locale, kind, text), raw_vec in zip(raw_anchors, raw_vectors, strict=True):
                norm_vec = unit_vector(raw_vec, expected_dim)
                if expected_dim is None:
                    expected_dim = len(norm_vec)
                dimension = expected_dim
                indexed_anchors.append(
                    IndexedAnchor(
                        tool_id=tool_id,
                        locale=locale,
                        kind=kind,
                        text=text,
                        embedding=norm_vec,
                    )
                )
        else:
            for tool_id, locale, kind, text in raw_anchors:
                indexed_anchors.append(
                    IndexedAnchor(
                        tool_id=tool_id,
                        locale=locale,
                        kind=kind,
                        text=text,
                        embedding=None,
                    )
                )

        self._store.sync(
            enabled_tools,
            indexed_anchors,
            fingerprint=self.cache_key,
            embedder_id=self._embedder.model_id if self._embedder is not None else None,
            dimension=dimension,
        )
        self._warmed = True
        return True

    async def awarm(self, *, force: bool = False) -> bool:
        """Asynchronously warm the router in a worker thread."""
        return await asyncio.to_thread(self.warm, force=force)

    def route(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        mode: RetrievalMode | str | None = None,
        tags: Sequence[str] | None = None,
        allowed_tools: Sequence[str] | None = None,
        locale: str | None = None,
    ) -> RoutingResult:
        """Select and rank tools for ``query`` using the configured SQLite RAG strategy."""
        if not self._warmed:
            raise RouterNotReadyError()

        started = perf_counter()
        effective_mode = RetrievalMode(mode) if mode is not None else self._config.routing.mode
        effective_threshold = (
            self._config.routing.threshold if threshold is None else float(threshold)
        )
        effective_top_k = self._config.routing.max_tools if top_k is None else int(top_k)

        if not (0.0 <= effective_threshold < 1.0):
            raise ConfigError("threshold must be in [0.0, 1.0).")
        if effective_top_k < 1:
            raise ConfigError("top_k must be >= 1.")

        candidates = self._store.load_tools(tags=tags, allowed_tools=allowed_tools)
        if not candidates:
            return RoutingResult(
                query=query,
                mode=effective_mode,
                tools=[],
                scores=[],
                cache_key=self.cache_key,
                latency_ms=(perf_counter() - started) * 1000.0,
            )

        candidate_ids = {tool.id for tool in candidates}
        cleaned_query = query.strip()

        if not cleaned_query:
            empty_scores = [
                self._build_score(tool, 0.0, None, None, None, selected=tool.always_include, always_included=tool.always_include)
                for tool in sorted(candidates, key=lambda item: item.id)
            ]
            selected = [item for item in empty_scores if item.selected]
            return RoutingResult(
                query=query,
                mode=effective_mode,
                tools=selected,
                scores=empty_scores,
                cache_key=self.cache_key,
                latency_ms=(perf_counter() - started) * 1000.0,
            )

        semantic_hits: dict[str, tuple[float, MatchedAnchor]] = {}
        lexical_hits: dict[str, tuple[float, MatchedAnchor]] = {}

        if effective_mode in (RetrievalMode.HYBRID, RetrievalMode.SEMANTIC):
            if self._embedder is None:
                raise EmbedderError(
                    "EMBEDDER_UNAVAILABLE",
                    "Semantic or hybrid routing requires an embedder.",
                )
            prefixed = f"{self._config.routing.query_prefix}{cleaned_query}"
            vectors = self._embedder.embed([prefixed])
            if len(vectors) != 1:
                raise EmbedderError(
                    "ROUTER_VECTOR",
                    f"Query embedding count mismatch: expected 1, got {len(vectors)}.",
                )
            query_vector = unit_vector(vectors[0], self._embedder.dimension)
            semantic_hits = self._store.search_semantic(
                query_vector, candidate_tool_ids=candidate_ids, locale=locale
            )

        if effective_mode in (RetrievalMode.HYBRID, RetrievalMode.LEXICAL):
            lexical_hits = self._store.search_lexical(
                cleaned_query, candidate_tool_ids=candidate_ids, locale=locale
            )

        w_sem = self._config.routing.semantic_weight
        w_lex = self._config.routing.lexical_weight

        scored_entries: list[tuple[StoredTool, float, float | None, float | None, MatchedAnchor | None]] = []
        for tool in candidates:
            sem_entry = semantic_hits.get(tool.id)
            lex_entry = lexical_hits.get(tool.id)
            sem_score = sem_entry[0] if sem_entry is not None else None
            lex_score = lex_entry[0] if lex_entry is not None else None

            if effective_mode == RetrievalMode.SEMANTIC:
                combined = sem_score if sem_score is not None else 0.0
                anchor = sem_entry[1] if sem_entry is not None else None
            elif effective_mode == RetrievalMode.LEXICAL:
                combined = lex_score if lex_score is not None else 0.0
                anchor = lex_entry[1] if lex_entry is not None else None
            else:
                sem_clamped = max(0.0, sem_score) if sem_score is not None else 0.0
                lex_val = lex_score if lex_score is not None else 0.0
                combined = (w_sem * sem_clamped + w_lex * lex_val) / (w_sem + w_lex)
                if sem_entry is not None and lex_entry is not None:
                    anchor = (
                        sem_entry[1]
                        if (w_sem * sem_clamped) >= (w_lex * lex_val)
                        else lex_entry[1]
                    )
                else:
                    anchor = sem_entry[1] if sem_entry is not None else (lex_entry[1] if lex_entry else None)

            scored_entries.append((tool, combined, sem_score, lex_score, anchor))

        scored_entries.sort(
            key=lambda item: (
                -item[1],
                -(item[2] if item[2] is not None else -1.0),
                -(item[3] if item[3] is not None else 0.0),
                item[0].id,
            )
        )

        selected_ids: list[str] = []
        selected_set: set[str] = set()

        for tool, combined, _, _, _ in scored_entries:
            if len(selected_ids) >= effective_top_k:
                break
            if combined >= effective_threshold:
                selected_ids.append(tool.id)
                selected_set.add(tool.id)

        min_tools = min(self._config.routing.min_tools, effective_top_k)
        if len(selected_ids) < min_tools:
            for tool, _, _, _, _ in scored_entries:
                if len(selected_ids) >= min_tools:
                    break
                if tool.id not in selected_set:
                    selected_ids.append(tool.id)
                    selected_set.add(tool.id)

        always_included_ids: set[str] = set()
        for tool, _, _, _, _ in scored_entries:
            if tool.always_include and tool.id not in selected_set:
                selected_ids.append(tool.id)
                selected_set.add(tool.id)
                always_included_ids.add(tool.id)

        score_by_id: dict[str, ToolScore] = {}
        all_scores: list[ToolScore] = []
        for tool, combined, sem_score, lex_score, anchor in scored_entries:
            item = self._build_score(
                tool,
                combined,
                sem_score,
                lex_score,
                anchor,
                selected=tool.id in selected_set,
                always_included=tool.id in always_included_ids,
            )
            score_by_id[tool.id] = item
            all_scores.append(item)

        selected_tools = [score_by_id[tool_id] for tool_id in selected_ids]

        return RoutingResult(
            query=query,
            mode=effective_mode,
            tools=selected_tools,
            scores=all_scores,
            cache_key=self.cache_key,
            latency_ms=(perf_counter() - started) * 1000.0,
        )

    async def aroute(
        self,
        query: str,
        *,
        top_k: int | None = None,
        threshold: float | None = None,
        mode: RetrievalMode | str | None = None,
        tags: Sequence[str] | None = None,
        allowed_tools: Sequence[str] | None = None,
        locale: str | None = None,
    ) -> RoutingResult:
        """Asynchronously route ``query`` in a worker thread."""
        return await asyncio.to_thread(
            self.route,
            query,
            top_k=top_k,
            threshold=threshold,
            mode=mode,
            tags=tags,
            allowed_tools=allowed_tools,
            locale=locale,
        )

    def register_tool(self, tool_id: str, func: F) -> F:
        """Bind a Python callable to a configured ``tool_id``."""
        known_ids = {tool.id for tool in self._config.tools}
        if tool_id not in known_ids:
            raise ConfigError(f"Cannot register callable for unknown tool_id '{tool_id}'.")
        self._callables[tool_id] = func
        return func

    @overload
    def tool(self, target: F) -> F: ...

    @overload
    def tool(self, target: str | None = None) -> Callable[[F], F]: ...

    def tool(self, target: str | Callable[..., Any] | None = None) -> Any:
        """Decorator binding a function to a configured tool id (or its ``__name__``)."""
        if callable(target):
            tool_name = getattr(target, "__name__", "")
            if not isinstance(tool_name, str) or not tool_name:
                raise ConfigError("Callable decorated with @router.tool must have a __name__.")
            return self.register_tool(tool_name, target)

        def decorator(func: F) -> F:
            if isinstance(target, str):
                resolved_id = target
            else:
                func_name = getattr(func, "__name__", "")
                if not isinstance(func_name, str) or not func_name:
                    raise ConfigError("Callable decorated with @router.tool must have a __name__.")
                resolved_id = func_name
            return self.register_tool(resolved_id, func)

        return decorator

    def select_callables(self, query: str, **route_kwargs: Any) -> list[Callable[..., Any]]:
        """Route ``query`` and return bound Python callables in rank order."""
        result = self.route(query, **route_kwargs)
        return [
            self._callables[tool_id]
            for tool_id in result.tool_ids
            if tool_id in self._callables
        ]

    def filter_tools(
        self,
        query: str,
        tools: Sequence[T],
        *,
        key: Callable[[T], str] | None = None,
        **route_kwargs: Any,
    ) -> list[T]:
        """Filter and rank arbitrary tool objects (callables, OpenAI/Anthropic dicts, MCP tools)."""
        by_name: dict[str, list[T]] = {}
        for item in tools:
            name = key(item) if key is not None else extract_tool_name(item)
            by_name.setdefault(name, []).append(item)

        result = self.route(query, **route_kwargs)
        selected: list[T] = []
        for tool_score in result.tools:
            matched = by_name.get(tool_score.tool_id)
            if not matched and tool_score.name != tool_score.tool_id:
                matched = by_name.get(tool_score.name)
            if matched:
                selected.extend(matched)
        return selected

    def select_schemas(
        self,
        query: str,
        schemas: Sequence[Mapping[str, Any]],
        **route_kwargs: Any,
    ) -> list[Mapping[str, Any]]:
        """Filter and rank OpenAI/Anthropic/MCP tool schema mappings."""
        return self.filter_tools(query, schemas, **route_kwargs)

    @staticmethod
    def _build_score(
        tool: StoredTool,
        score: float,
        semantic_score: float | None,
        lexical_score: float | None,
        matched_anchor: MatchedAnchor | None,
        *,
        selected: bool,
        always_included: bool,
    ) -> ToolScore:
        return ToolScore(
            tool_id=tool.id,
            name=tool.name,
            description=tool.description,
            score=score,
            semantic_score=semantic_score,
            lexical_score=lexical_score,
            selected=selected,
            always_included=always_included,
            matched_anchor=matched_anchor,
            tags=list(tool.tags),
            metadata=tool.metadata,
        )

    def close(self) -> None:
        """Close owned store and embedder resources."""
        self._warmed = False
        if self._owns_store:
            self._store.close()
        if self._owns_embedder and self._embedder is not None:
            self._embedder.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await asyncio.to_thread(self.close)

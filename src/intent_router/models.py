"""Structured output models returned by IntentRouter."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from .config import RetrievalMode


class MatchedAnchor(BaseModel):
    """Best matching anchor or description for a routed tool."""

    text: str
    locale: str
    kind: str
    score: float


class ToolScore(BaseModel):
    """Score breakdown and metadata for a single candidate tool."""

    tool_id: str
    name: str
    description: str
    score: float
    semantic_score: float | None = None
    lexical_score: float | None = None
    selected: bool
    always_included: bool = False
    matched_anchor: MatchedAnchor | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RoutingResult(BaseModel):
    """Result returned by ``IntentRouter.route``."""

    query: str
    mode: RetrievalMode
    tools: list[ToolScore] = Field(default_factory=list)
    scores: list[ToolScore] = Field(default_factory=list)
    cache_key: str
    latency_ms: float

    @property
    def tool_ids(self) -> list[str]:
        """Return ordered IDs of the selected tools."""
        return [tool.tool_id for tool in self.tools]

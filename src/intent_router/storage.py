"""Hybrid SQLite RAG storage combining float32 vector BLOBs and FTS5 BM25."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import ToolDefinition
from .errors import StorageError
from .models import MatchedAnchor
from .vectors import cosine_similarity, pack_vector, unpack_vector

SCHEMA_VERSION = 1
_WORD_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Strip combining diacritics, lowercase, and collapse whitespace."""
    decomposed = unicodedata.normalize("NFD", text.lower())
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip()


def _tokenize_normalized(text: str) -> set[str]:
    return {normalize_text(tok) for tok in _WORD_RE.findall(text) if tok}


def build_fts_query(query: str) -> tuple[str, set[str]]:
    """Build a safe SQLite FTS5 MATCH expression and normalized token set."""
    raw_tokens = _WORD_RE.findall(query)
    unique_tokens: list[str] = []
    seen_lower: set[str] = set()
    normalized_tokens: set[str] = set()

    for token in raw_tokens:
        norm = normalize_text(token)
        if not norm:
            continue
        normalized_tokens.add(norm)
        if norm not in seen_lower:
            seen_lower.add(norm)
            escaped = token.replace('"', '""')
            unique_tokens.append(f'"{escaped}"')

    return " OR ".join(unique_tokens), normalized_tokens


@dataclass(frozen=True, slots=True)
class IndexedAnchor:
    """Anchor record prepared for SQLite persistence."""

    tool_id: str
    locale: str
    kind: str
    text: str
    embedding: Sequence[float] | None = None


@dataclass(frozen=True, slots=True)
class StoredTool:
    """Tool metadata retrieved from SQLite."""

    id: str
    name: str
    description: str
    tags: tuple[str, ...]
    always_include: bool
    metadata: dict[str, Any]


class SQLiteToolStore:
    """Thread-safe SQLite store for tool definitions, vector BLOBs, and FTS5 index."""

    def __init__(self, path: str | Path = ":memory:", *, wal_mode: bool = True) -> None:
        self._path = str(path)
        self._lock = threading.RLock()

        if self._path != ":memory:":
            db_path = Path(self._path).expanduser()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._path = str(db_path)

        try:
            self._conn = sqlite3.connect(self._path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA foreign_keys = ON")
            if wal_mode and self._path != ":memory:":
                self._conn.execute("PRAGMA journal_mode = WAL")
            self._ensure_schema()
        except sqlite3.Error as exc:
            raise StorageError("STORAGE_INIT_FAILED", f"Failed to initialize SQLite store: {exc}") from exc

    @property
    def path(self) -> str:
        return self._path

    def _ensure_schema(self) -> None:
        with self._lock, self._conn:
            current_version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if current_version not in (0, SCHEMA_VERSION):
                # Reset stale schema version cleanly so re-syncing rebuilds the index.
                self._conn.executescript(
                    """
                    DROP TABLE IF EXISTS tool_anchors_fts;
                    DROP TABLE IF EXISTS tool_anchors;
                    DROP TABLE IF EXISTS tools;
                    DROP TABLE IF EXISTS router_meta;
                    """
                )

            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS router_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tools (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    always_include INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS tool_anchors (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tool_id TEXT NOT NULL REFERENCES tools(id) ON DELETE CASCADE,
                    locale TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    normalized_text TEXT NOT NULL,
                    embedding BLOB
                );
                CREATE INDEX IF NOT EXISTS idx_tool_anchors_tool_id
                    ON tool_anchors(tool_id);
                CREATE VIRTUAL TABLE IF NOT EXISTS tool_anchors_fts USING fts5(
                    tool_id UNINDEXED,
                    anchor_id UNINDEXED,
                    locale UNINDEXED,
                    kind UNINDEXED,
                    text,
                    tags,
                    tokenize='unicode61 remove_diacritics 2'
                );
                """
            )
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def get_meta(self) -> dict[str, str]:
        """Return all key-value pairs stored in ``router_meta``."""
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM router_meta").fetchall()
            return {str(row["key"]): str(row["value"]) for row in rows}

    def is_synced(self, fingerprint: str) -> bool:
        """Return True if the database already matches ``fingerprint`` and contains tools."""
        with self._lock:
            meta = self.get_meta()
            if meta.get("fingerprint") != fingerprint:
                return False
            count_row = self._conn.execute("SELECT COUNT(*) AS cnt FROM tools").fetchone()
            return bool(count_row and int(count_row["cnt"]) > 0)

    def sync(
        self,
        tools: Sequence[ToolDefinition],
        anchors: Sequence[IndexedAnchor],
        *,
        fingerprint: str,
        embedder_id: str | None,
        dimension: int | None,
    ) -> None:
        """Atomically replace stored tools, anchors, embeddings, and FTS5 index."""
        tool_tags_map = {tool.id: " ".join(tool.tags) for tool in tools}
        synced_at = datetime.now(tz=UTC).isoformat()

        with self._lock, self._conn:
            self._conn.execute("DELETE FROM tool_anchors_fts")
            self._conn.execute("DELETE FROM tool_anchors")
            self._conn.execute("DELETE FROM tools")
            self._conn.execute("DELETE FROM router_meta")

            self._conn.executemany(
                """
                INSERT INTO tools (id, name, description, tags_json, always_include, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        tool.id,
                        tool.display_name,
                        tool.description,
                        json.dumps(tool.tags, ensure_ascii=False),
                        1 if tool.always_include else 0,
                        json.dumps(tool.metadata, ensure_ascii=False),
                    )
                    for tool in tools
                ],
            )

            for anchor in anchors:
                blob = pack_vector(anchor.embedding) if anchor.embedding is not None else None
                cursor = self._conn.execute(
                    """
                    INSERT INTO tool_anchors (tool_id, locale, kind, text, normalized_text, embedding)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        anchor.tool_id,
                        anchor.locale,
                        anchor.kind,
                        anchor.text,
                        normalize_text(anchor.text),
                        blob,
                    ),
                )
                anchor_id = cursor.lastrowid
                self._conn.execute(
                    """
                    INSERT INTO tool_anchors_fts (tool_id, anchor_id, locale, kind, text, tags)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        anchor.tool_id,
                        anchor_id,
                        anchor.locale,
                        anchor.kind,
                        anchor.text,
                        tool_tags_map.get(anchor.tool_id, ""),
                    ),
                )

            meta_entries = [
                ("schema_version", str(SCHEMA_VERSION)),
                ("fingerprint", fingerprint),
                ("embedder_id", embedder_id or ""),
                ("dimension", str(dimension) if dimension is not None else ""),
                ("synced_at", synced_at),
            ]
            self._conn.executemany(
                "INSERT INTO router_meta (key, value) VALUES (?, ?)",
                meta_entries,
            )

    def load_tools(
        self,
        *,
        tags: Sequence[str] | None = None,
        allowed_tools: Sequence[str] | None = None,
    ) -> list[StoredTool]:
        """Load candidate tools filtered optionally by tags and allowed tool IDs."""
        tag_filter = {t.strip() for t in tags if t.strip()} if tags is not None else None
        allowed_filter = set(allowed_tools) if allowed_tools is not None else None

        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, description, tags_json, always_include, metadata_json FROM tools"
            ).fetchall()

        results: list[StoredTool] = []
        for row in rows:
            tool_id = str(row["id"])
            if allowed_filter is not None and tool_id not in allowed_filter:
                continue
            parsed_tags = tuple(str(item) for item in json.loads(str(row["tags_json"])))
            if tag_filter is not None and not (tag_filter & set(parsed_tags)):
                continue
            results.append(
                StoredTool(
                    id=tool_id,
                    name=str(row["name"]),
                    description=str(row["description"]),
                    tags=parsed_tags,
                    always_include=bool(row["always_include"]),
                    metadata=dict(json.loads(str(row["metadata_json"]))),
                )
            )
        return results

    def search_semantic(
        self,
        query_vector: Sequence[float],
        *,
        candidate_tool_ids: set[str],
        locale: str | None = None,
    ) -> dict[str, tuple[float, MatchedAnchor]]:
        """Score candidate tools by maximum cosine similarity across stored anchor BLOBs."""
        if not candidate_tool_ids:
            return {}

        placeholders = ",".join("?" for _ in candidate_tool_ids)
        params: list[Any] = sorted(candidate_tool_ids)
        sql = (
            "SELECT tool_id, locale, kind, text, embedding "
            f"FROM tool_anchors WHERE tool_id IN ({placeholders})"
        )
        if locale is not None:
            sql += " AND (locale = ? OR locale = 'default')"
            params.append(locale)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        if not rows:
            return {}

        best: dict[str, tuple[float, MatchedAnchor]] = {}
        missing_embeddings = 0
        for row in rows:
            blob = row["embedding"]
            if blob is None:
                missing_embeddings += 1
                continue
            anchor_vec = unpack_vector(bytes(blob))
            score = cosine_similarity(query_vector, anchor_vec)
            tool_id = str(row["tool_id"])
            current = best.get(tool_id)
            if current is None or score > current[0]:
                best[tool_id] = (
                    score,
                    MatchedAnchor(
                        text=str(row["text"]),
                        locale=str(row["locale"]),
                        kind=str(row["kind"]),
                        score=score,
                    ),
                )

        if not best and missing_embeddings > 0:
            raise StorageError(
                "STORAGE_NO_EMBEDDINGS",
                "Stored anchors do not contain vector embeddings. Re-index with an embedder enabled.",
            )
        return best

    def search_lexical(
        self,
        query: str,
        *,
        candidate_tool_ids: set[str],
        locale: str | None = None,
    ) -> dict[str, tuple[float, MatchedAnchor]]:
        """Score candidate tools using SQLite FTS5 BM25 normalized into [0, 1]."""
        if not candidate_tool_ids:
            return {}

        fts_query, query_tokens = build_fts_query(query)
        if not fts_query or not query_tokens:
            return {}

        placeholders = ",".join("?" for _ in candidate_tool_ids)
        params: list[Any] = [fts_query, *sorted(candidate_tool_ids)]
        sql = (
            "SELECT tool_id, locale, kind, text, tags, bm25(tool_anchors_fts) AS rank "
            "FROM tool_anchors_fts "
            f"WHERE tool_anchors_fts MATCH ? AND tool_id IN ({placeholders})"
        )
        if locale is not None:
            sql += " AND (locale = ? OR locale = 'default')"
            params.append(locale)

        with self._lock:
            total_docs_row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM tool_anchors_fts"
            ).fetchone()
            total_docs = int(total_docs_row["cnt"]) if total_docs_row else 0
            rows = self._conn.execute(sql, params).fetchall()

        best: dict[str, tuple[float, MatchedAnchor]] = {}
        for row in rows:
            raw_bm25 = max(0.0, -float(row["rank"]))
            # SQLite FTS5 IDF clamps near 1e-6 when a corpus has <= 3 documents; fall back to token overlap.
            if total_docs <= 3 and raw_bm25 < 1e-3:
                doc_tokens = _tokenize_normalized(f"{row['text']} {row['tags']}")
                score = len(query_tokens & doc_tokens) / len(query_tokens)
            else:
                score = raw_bm25 / (2.0 + raw_bm25)

            tool_id = str(row["tool_id"])
            current = best.get(tool_id)
            if current is None or score > current[0]:
                best[tool_id] = (
                    score,
                    MatchedAnchor(
                        text=str(row["text"]),
                        locale=str(row["locale"]),
                        kind=str(row["kind"]),
                        score=score,
                    ),
                )
        return best

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

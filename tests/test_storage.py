from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from intent_router.config import ToolDefinition
from intent_router.errors import StorageError
from intent_router.storage import IndexedAnchor, SQLiteToolStore, build_fts_query, normalize_text
from intent_router.vectors import unit_vector


def test_normalize_text_and_fts_query_sanitization() -> None:
    assert normalize_text("  Zpožděná   ZÁSILKA  ") == "zpozdena zasilka"
    fts_expr, tokens = build_fts_query('Track "P1" OR NOT (order-package) * test?')
    assert '"Track"' in fts_expr
    assert '"OR"' in fts_expr
    assert '"NOT"' in fts_expr
    assert tokens == {"track", "p1", "or", "not", "order", "package", "test"}


def test_persistent_sqlite_store_wal_fts_diacritics_and_filtering(tmp_path: Path) -> None:
    db_file = tmp_path / "rag" / "tools.db"
    store = SQLiteToolStore(db_file, wal_mode=True)
    try:
        tools = [
            ToolDefinition(
                id="track_shipment",
                description="Track parcel delivery and courier status",
                tags=["shipping", "orders"],
            ),
            ToolDefinition(
                id="process_refund",
                description="Process product returns and refunds",
                tags=["billing", "returns"],
            ),
            ToolDefinition(
                id="check_store_inventory",
                description="Check retail store stock for pickup",
                tags=["retail"],
            ),
        ]
        anchors = [
            IndexedAnchor(
                tool_id="track_shipment",
                locale="cs",
                kind="anchor",
                text="Sledovat stav zásilky a doručení balíku",
                embedding=unit_vector([1.0, 0.0, 0.0]),
            ),
            IndexedAnchor(
                tool_id="process_refund",
                locale="en",
                kind="anchor",
                text="Return damaged item and request a refund",
                embedding=unit_vector([0.0, 1.0, 0.0]),
            ),
            IndexedAnchor(
                tool_id="check_store_inventory",
                locale="en",
                kind="anchor",
                text="Check store stock availability",
                embedding=unit_vector([0.0, 0.0, 1.0]),
            ),
        ]
        store.sync(
            tools,
            anchors,
            fingerprint="fp-1",
            embedder_id="test-emb",
            dimension=3,
        )

        assert store.is_synced("fp-1")
        assert not store.is_synced("fp-2")
        meta = store.get_meta()
        assert meta["embedder_id"] == "test-emb"
        assert meta["dimension"] == "3"

        # Tag and allowed_tools filtering
        shipping_tools = store.load_tools(tags=["shipping"])
        assert [t.id for t in shipping_tools] == ["track_shipment"]
        subset = store.load_tools(allowed_tools=["process_refund", "check_store_inventory"])
        assert {t.id for t in subset} == {"process_refund", "check_store_inventory"}

        # Czech diacritic-insensitive FTS5 query + operator safety
        lex_hits = store.search_lexical(
            'zasilky doruceni OR "baliku" NOT (bad-query*)',
            candidate_tool_ids={"track_shipment", "process_refund", "check_store_inventory"},
        )
        assert "track_shipment" in lex_hits
        assert lex_hits["track_shipment"][0] > 0.0

        # Semantic query
        sem_hits = store.search_semantic(
            unit_vector([0.05, 0.99, 0.0]),
            candidate_tool_ids={"track_shipment", "process_refund", "check_store_inventory"},
        )
        assert sem_hits["process_refund"][0] > sem_hits["track_shipment"][0]
    finally:
        store.close()

    # Verify schema version persisted on disk
    raw_conn = sqlite3.connect(db_file)
    try:
        version = raw_conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == 1
    finally:
        raw_conn.close()


def test_search_semantic_errors_when_embeddings_missing() -> None:
    store = SQLiteToolStore(":memory:")
    try:
        tools = [ToolDefinition(id="t1", description="Test tool")]
        anchors = [IndexedAnchor(tool_id="t1", locale="default", kind="anchor", text="hello", embedding=None)]
        store.sync(tools, anchors, fingerprint="fp", embedder_id=None, dimension=None)

        with pytest.raises(StorageError) as exc_info:
            store.search_semantic([1.0, 0.0], candidate_tool_ids={"t1"})
        assert exc_info.value.code == "STORAGE_NO_EMBEDDINGS"
    finally:
        store.close()

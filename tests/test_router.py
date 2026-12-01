from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path

import pytest

from intent_router import (
    CallableEmbedder,
    ConfigError,
    IntentRouter,
    RetrievalMode,
    RouterNotReadyError,
)


def _keyword_vector_embedder(call_counter: list[int] | None = None) -> CallableEmbedder:
    """Deterministic 4D embedder projecting domain keywords onto orthogonal axes."""

    def _encode(texts: Sequence[str]) -> list[list[float]]:
        if call_counter is not None:
            call_counter.append(len(texts))
        vectors: list[list[float]] = []
        for raw in texts:
            text = raw.lower()
            v0 = 1.0 if any(w in text for w in ("package", "shipment", "parcel", "balík", "balik", "zásilk", "zasilk")) else 0.05
            v1 = 1.0 if any(w in text for w in ("refund", "return", "damaged", "vrácen", "vracen", "reklamac")) else 0.05
            v2 = 1.0 if any(w in text for w in ("headphones", "laptop", "catalog", "product", "espresso")) else 0.05
            v3 = 1.0 if any(w in text for w in ("invoice", "vat", "receipt", "billing")) else 0.05
            vectors.append([v0, v1, v2, v3])
        return vectors

    return CallableEmbedder(_encode, model_id="test-keyword-4d", dimension=4)


def _sample_config_dict(storage_path: str = ":memory:", mode: str = "hybrid") -> dict:
    return {
        "version": "1",
        "routing": {
            "mode": mode,
            "threshold": 0.45,
            "max_tools": 2,
            "min_tools": 0,
            "semantic_weight": 0.7,
            "lexical_weight": 0.3,
        },
        "storage": {"path": storage_path},
        "embedder": {"provider": "custom" if mode != "lexical" else "none"},
        "tools": [
            {
                "id": "track_shipment",
                "description": "Track parcel delivery status and carrier updates",
                "tags": ["shipping"],
                "anchors": {
                    "en": ["Track shipment status and package delivery"],
                    "cs": ["Sledovat stav zásilky a doručení balíku"],
                },
            },
            {
                "id": "process_refund",
                "description": "Process item returns and refund payouts",
                "tags": ["returns"],
                "anchors": {
                    "en": ["Return damaged item and request a refund"],
                    "cs": ["Chci vrátit zboží a požádat o refundaci"],
                },
            },
            {
                "id": "search_product_catalog",
                "description": "Search headphones, laptops, and espresso machines",
                "tags": ["catalog"],
                "anchors": {
                    "en": ["Find wireless headphones and espresso machines"],
                },
            },
            {
                "id": "download_tax_invoice",
                "description": "Download PDF tax invoice and billing receipt",
                "always_include": False,
                "anchors": {"en": ["Download billing VAT invoice PDF"]},
            },
        ],
    }


def test_route_before_warm_raises() -> None:
    router = IntentRouter.from_dict(_sample_config_dict(), embedder=_keyword_vector_embedder())
    try:
        assert not router.ready()
        with pytest.raises(RouterNotReadyError):
            router.route("Where is my package?")
    finally:
        router.close()


def test_hybrid_semantic_and_lexical_modes_and_out_of_domain_gating() -> None:
    embedder = _keyword_vector_embedder()
    with IntentRouter.from_dict(_sample_config_dict(), embedder=embedder) as router:
        assert router.warm() is True
        assert router.ready()

        # Hybrid mode selects shipment tracking first
        res_cs = router.route("Sledovat stav zásilky a doručení balíku")
        assert res_cs.tool_ids[0] == "track_shipment"
        assert res_cs.tools[0].semantic_score is not None
        assert res_cs.tools[0].lexical_score is not None

        # Semantic-only override
        res_sem = router.route(
            "I want a refund for a damaged order",
            mode=RetrievalMode.SEMANTIC,
            threshold=0.8,
        )
        assert res_sem.tool_ids == ["process_refund"]

        # Lexical-only override
        res_lex = router.route("wireless headphones", mode="lexical", threshold=0.2)
        assert res_lex.tool_ids == ["search_product_catalog"]

        # Out-of-domain query returns []
        res_ood = router.route("What is the weather forecast for tomorrow?", threshold=0.65)
        assert res_ood.tool_ids == []


def test_min_tools_and_always_include() -> None:
    cfg = _sample_config_dict(mode="lexical")
    cfg["routing"]["threshold"] = 0.95
    cfg["routing"]["min_tools"] = 1
    cfg["routing"]["max_tools"] = 2
    cfg["tools"][3]["always_include"] = True

    with IntentRouter.from_dict(cfg) as router:
        router.warm()
        # "delivery" matches track_shipment below threshold 0.95, so min_tools promotes it
        # and download_tax_invoice is appended via always_include.
        res = router.route("delivery")
        assert len(res.tool_ids) == 2
        assert res.tool_ids[0] == "track_shipment"
        assert "download_tax_invoice" in res.tool_ids
        always_item = next(item for item in res.tools if item.tool_id == "download_tax_invoice")
        assert always_item.always_included is True


def test_persistent_sqlite_cache_skips_reembedding(tmp_path: Path) -> None:
    db_path = tmp_path / "router_cache.db"
    calls: list[int] = []

    with IntentRouter.from_dict(
        _sample_config_dict(storage_path=str(db_path)),
        embedder=_keyword_vector_embedder(calls),
    ) as router1:
        assert router1.warm() is True
        assert len(calls) == 1  # Anchor batch embedded once

    calls.clear()
    with IntentRouter.from_dict(
        _sample_config_dict(storage_path=str(db_path)),
        embedder=_keyword_vector_embedder(calls),
    ) as router2:
        # Cache hit on warm(): zero anchor embeddings computed!
        assert router2.warm() is False
        assert calls == []
        res = router2.route("Return damaged item for a refund")
        assert res.tool_ids[0] == "process_refund"
        assert len(calls) == 1  # Only the query was embedded


def test_hybrid_without_embedder_raises_config_error() -> None:
    cfg = _sample_config_dict(mode="hybrid")
    cfg["embedder"]["provider"] = "none"
    with IntentRouter.from_dict(cfg) as router:
        with pytest.raises(ConfigError):
            router.warm()


def test_callable_registration_and_framework_tool_filtering() -> None:
    cfg = _sample_config_dict(mode="lexical")
    cfg["routing"]["threshold"] = 0.2

    with IntentRouter.from_dict(cfg, warm=True) as router:
        @router.tool
        def track_shipment() -> str:
            return "tracking"

        @router.tool("process_refund")
        def refund_order() -> str:
            return "refund"

        selected_fns = router.select_callables("package delivery carrier updates")
        assert selected_fns == [track_shipment]

        # OpenAI format dicts
        openai_schemas = [
            {"type": "function", "function": {"name": "search_product_catalog", "parameters": {}}},
            {"type": "function", "function": {"name": "process_refund", "parameters": {}}},
            {"type": "function", "function": {"name": "track_shipment", "parameters": {}}},
        ]
        filtered_openai = router.select_schemas("damaged item refund", openai_schemas)
        assert [s["function"]["name"] for s in filtered_openai] == ["process_refund"]

        # Anthropic & MCP-like objects
        class McpTool:
            def __init__(self, name: str) -> None:
                self.name = name

        mcp_tools = [McpTool("search_product_catalog"), McpTool("track_shipment")]
        filtered_mcp = router.filter_tools("wireless headphones", mcp_tools)
        assert [t.name for t in filtered_mcp] == ["search_product_catalog"]


def test_async_awarm_and_aroute() -> None:
    async def _run() -> None:
        async with IntentRouter.from_dict(
            _sample_config_dict(mode="lexical"),
        ) as router:
            await router.awarm()
            res = await router.aroute("damaged item refund", threshold=0.2)
            assert res.tool_ids[0] == "process_refund"

    asyncio.run(_run())

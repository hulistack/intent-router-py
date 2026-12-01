"""Command-line interface for intent-router-py."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from .config import RetrievalMode, export_json_schema, load_config
from .embedders import provision_models, verify_models
from .errors import IntentRouterError
from .router import IntentRouter


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="intent-router",
        description="Configuration-driven hybrid SQLite RAG intent router CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate_cmd = sub.add_parser("validate", help="Validate a router configuration file.")
    validate_cmd.add_argument("config", help="Path to YAML, JSON, or TOML config file.")

    index_cmd = sub.add_parser("index", help="Build or sync the SQLite RAG tool index.")
    index_cmd.add_argument("config", help="Path to YAML, JSON, or TOML config file.")
    index_cmd.add_argument("--force", action="store_true", help="Force re-indexing even on cache hit.")

    route_cmd = sub.add_parser("route", help="Route a query against a configured router.")
    route_cmd.add_argument("config", help="Path to YAML, JSON, or TOML config file.")
    route_cmd.add_argument("query", help="Natural-language query to route.")
    route_cmd.add_argument("--top-k", type=int, default=None, help="Maximum tools to select.")
    route_cmd.add_argument("--threshold", type=float, default=None, help="Minimum score threshold.")
    route_cmd.add_argument(
        "--mode",
        choices=[m.value for m in RetrievalMode],
        default=None,
        help="Override retrieval mode.",
    )
    route_cmd.add_argument(
        "--tags",
        default=None,
        help="Comma-separated tag filter.",
    )
    route_cmd.add_argument(
        "--locale",
        default=None,
        help="Optional anchor locale filter (e.g. en, cs).",
    )
    route_cmd.add_argument("--json", action="store_true", dest="as_json", help="Print JSON output.")

    sub.add_parser("schema", help="Export the JSON Schema for RouterConfig.")

    prov_cmd = sub.add_parser(
        "provision-models",
        help="Download and verify pinned Xenova/multilingual-e5-small ONNX artifacts.",
    )
    prov_cmd.add_argument("--dir", default="./models", help="Target models directory.")

    verify_cmd = sub.add_parser(
        "verify-models",
        help="Verify SHA-256 checksums for pinned ONNX artifacts.",
    )
    verify_cmd.add_argument("--dir", default="./models", help="Models directory to verify.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for the ``intent-router`` CLI."""
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        if args.command == "validate":
            config = load_config(args.config)
            enabled = config.enabled_tools()
            print(
                f"Valid configuration: {len(enabled)} enabled tools "
                f"({len(config.tools)} total), mode={config.routing.mode.value}, "
                f"fingerprint={config.fingerprint()[:12]}"
            )
            return 0

        if args.command == "index":
            with IntentRouter.from_config(args.config) as router:
                rebuilt = router.warm(force=args.force)
                status = "re-indexed" if rebuilt else "cache-hit"
                print(
                    f"Index ready ({status}): storage={router.store.path}, "
                    f"cache_key={router.cache_key[:12]}"
                )
            return 0

        if args.command == "route":
            tags = [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else None
            config = load_config(args.config)
            if args.mode is not None:
                config.routing.mode = RetrievalMode(args.mode)
                if config.routing.mode == RetrievalMode.LEXICAL:
                    config.embedder.provider = "none"
            with IntentRouter(config) as router:
                router.warm()
                result = router.route(
                    args.query,
                    top_k=args.top_k,
                    threshold=args.threshold,
                    mode=args.mode,
                    tags=tags,
                    locale=args.locale,
                )
            if args.as_json:
                print(result.model_dump_json(indent=2))
            else:
                if not result.tools:
                    print("No tools matched threshold.")
                for idx, tool in enumerate(result.tools, start=1):
                    flag = " [always]" if tool.always_included else ""
                    print(f"{idx}. {tool.tool_id} (score={tool.score:.4f}){flag}")
            return 0

        if args.command == "schema":
            print(json.dumps(export_json_schema(), indent=2))
            return 0

        if args.command == "provision-models":
            paths = provision_models(args.dir)
            print(f"Provisioned and verified {len(paths)} artifacts in {args.dir}.")
            return 0

        if args.command == "verify-models":
            verify_models(args.dir)
            print(f"All pinned model checksums match in {args.dir}.")
            return 0

        return 1
    except IntentRouterError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

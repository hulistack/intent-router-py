# intent-router-py

Configuration-driven hybrid SQLite RAG intent router for AI agent tool selection.

`intent-router-py` lets you declare your agent's tools and intent anchors in a single config file, index them into a portable SQLite database (combining `float32` embedding BLOBs with SQLite FTS5 BM25), and dynamically select only the most relevant tools for each user query.

## Features

- **Declarative Configuration**: Define tools, multilingual intent anchors (`en`, `cs`, etc.), tags, `always_include` rules, and retrieval thresholds in YAML, JSON, or TOML validated with Pydantic v2.
- **Hybrid SQLite RAG**: Combines cosine similarity over `float32` embedding BLOBs with SQLite FTS5 BM25 (`unicode61 remove_diacritics 2`) in a single file with WAL mode and zero external vector database services.
- **Fingerprint-Cached Indexing**: Computes a SHA-256 config + embedder fingerprint so persistent SQLite databases skip redundant re-embedding on startup.
- **Pluggable Embedders**:
  - `[onnx]`: Offline CPU `Xenova/multilingual-e5-small` (384d, pinned HuggingFace revision with SHA-256 checksum verification).
  - `[http]`: OpenAI-compatible (`/embeddings`) and Ollama (`/api/embed`) endpoints.
  - Custom: Wrap any Python embedding function with `CallableEmbedder` or implement the `Embedder` protocol.
  - Pure lexical mode (`mode: lexical`): Works out of the box with zero embedding models.
- **Framework-Agnostic Integration**: Bind Python callables with `@router.tool` or filter existing OpenAI, Anthropic, MCP, or PydanticAI tool lists via `router.filter_tools(...)` / `router.select_schemas(...)`.

## Minimum Hardware Requirements

`intent-router-py` is designed to run on modest CPU-only hardware with no GPU required:

| Mode / Extra | CPU | RAM | Disk | Notes |
|---|---|---|---|---|
| **Core (`mode: lexical`) or Hosted HTTP (`[http]`)** | 1 vCPU (no GPU) | ~64 MB | < 20 MB | Requires Python 3.11+ with SQLite FTS5 enabled (included in standard Python builds). |
| **Local CPU ONNX (`[onnx]` with `multilingual-e5-small` q8)** | 1 vCPU (`x86_64` / `arm64`, no GPU) | ~512 MB | ~200 MB | Single-threaded by default (`embedder.threads: 1`); ~135 MB for pinned ONNX + tokenizer files plus the SQLite index. |
| **Local Ollama (`[http]` with local Ollama)** | 1–2 vCPU (no GPU) | ~1 GB+ | ~300 MB+ | Depends on the Ollama embedding model (e.g., `nomic-embed-text`). |

## Installation

```bash
# Core library (YAML/JSON/TOML config + SQLite FTS5 + custom embedders)
pip install intent-router-py

# With local CPU ONNX multilingual-e5-small support
pip install "intent-router-py[onnx]"

# With OpenAI / Ollama HTTP embedder support
pip install "intent-router-py[http]"

# Everything
pip install "intent-router-py[all]"
```

## Quickstart

### 1. Define `tools.yaml`

```yaml
version: "1"

routing:
  mode: hybrid          # hybrid | semantic | lexical
  threshold: 0.45
  max_tools: 4
  semantic_weight: 0.7
  lexical_weight: 0.3

storage:
  path: "./router_index.db"

embedder:
  provider: onnx        # onnx | openai | ollama | none | custom
  model_dir: "./models"

tools:
  - id: track_shipment
    description: Track parcel delivery status, carrier updates, and estimated arrival dates.
    tags: [orders, shipping]
    anchors:
      en:
        - "Where is my package right now?"
        - "Track shipment status and estimated delivery date for my order."
      cs:
        - "Kde se právě nachází můj balík?"

  - id: process_refund
    description: Initiate item returns, return labels, and check refund payout status.
    tags: [orders, returns]
    anchors:
      en:
        - "I want to return an item and get a refund."
```

### 2. Route queries in Python

```python
from intent_router import IntentRouter

with IntentRouter.from_config("tools.yaml") as router:
    router.warm()  # Syncs SQLite RAG index; no-op on subsequent runs when config is unchanged

    result = router.route("Kde se právě nachází můj balík?")
    print(result.tool_ids)  # ['track_shipment']
    for match in result.tools:
        print(match.tool_id, match.score, match.matched_anchor)
```

### 3. Filter callables or LLM tool schemas

```python
@router.tool("track_shipment")
def track_shipment(order_id: str) -> dict:
    ...

# Callable selection
callables = router.select_callables("Where is my package?")

# OpenAI / Anthropic / MCP tool schema filtering
selected_openai_tools = router.select_schemas("Where is my package?", openai_tools)
selected_mcp_tools = router.filter_tools("Where is my package?", mcp_tools)
```

## CLI Usage

```bash
# Validate config
intent-router validate examples/ecommerce_support.yaml

# Build or verify persistent SQLite index
intent-router index examples/ecommerce_support.yaml

# Route a query
intent-router route examples/ecommerce_support.yaml \
  "Kde se právě nachází můj balík?" --mode lexical --json

# Export JSON Schema for RouterConfig (for editor autocomplete & CI)
intent-router schema > router-config.schema.json

# Download and SHA-256 verify pinned multilingual-e5-small ONNX artifacts
intent-router provision-models --dir ./models
intent-router verify-models --dir ./models
```

## SQLite RAG Architecture

`SQLiteToolStore` maintains four structures inside one `.db` file:

1. `router_meta`: Stores `schema_version`, SHA-256 `fingerprint`, `embedder_id`, `dimension`, and `synced_at`.
2. `tools`: Canonical tool definitions, tags, `always_include` flag, and JSON metadata.
3. `tool_anchors`: Each anchor utterance and tool description alongside its little-endian `float32` L2-normalized vector `BLOB`.
4. `tool_anchors_fts`: SQLite FTS5 virtual table using `unicode61 remove_diacritics 2` for diacritic-insensitive BM25 lexical scoring across anchor text and tags.

During `route()`, candidates are filtered by optional `tags` / `allowed_tools`, scored via cosine similarity and/or FTS5 BM25, combined with `semantic_weight` and `lexical_weight`, and gated by `threshold`, `min_tools`, `max_tools`, and `always_include`.

## Development & Publishing to PyPI

```bash
pip install -e ".[dev]"
pytest -v
python -m build
twine check dist/*
```

Pushing [Conventional Commits](https://www.conventionalcommits.org/) to `main` automatically runs [`.github/workflows/publish.yml`](.github/workflows/publish.yml) using `python-semantic-release`:

- **Version calculation**: Determines the next semantic version from commits since the last tag (`fix:` / `perf:` -> patch, `feat:` -> minor, `BREAKING CHANGE:` / `!:` -> minor while on `0.x.y`, or major once `1.0.0+` / `major_on_zero = true`).
- **Release & PyPI publish**: Bumps `pyproject.toml` and `src/intent_router/__init__.py`, updates `CHANGELOG.md`, commits and tags `vX.Y.Z`, creates a GitHub Release, and publishes to PyPI via Trusted Publishing.
- **Manual tags**: Pushing a `v*` tag manually (e.g., `git tag v0.1.0 && git push --tags`) still triggers verification and PyPI publishing.

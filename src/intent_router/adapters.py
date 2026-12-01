"""Framework-agnostic tool name extraction helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def extract_tool_name(tool: Any) -> str:
    """Extract a tool identifier/name from callables, OpenAI/Anthropic dicts, or objects."""
    if isinstance(tool, str):
        name = tool.strip()
        if name:
            return name
        raise TypeError("Tool string name must not be empty.")

    if isinstance(tool, Mapping):
        # OpenAI function tool schema: {"type": "function", "function": {"name": "..."}}
        fn_block = tool.get("function")
        if isinstance(fn_block, Mapping):
            fn_name = fn_block.get("name")
            if isinstance(fn_name, str) and fn_name.strip():
                return fn_name.strip()

        # Flat tool schema (Anthropic, MCP JSON, custom dict)
        for field in ("name", "id"):
            value = tool.get(field)
            if isinstance(value, str) and value.strip():
                return value.strip()

        raise TypeError(f"Could not extract tool name from mapping keys: {list(tool.keys())}")

    for attr in ("name", "id", "__name__"):
        value = getattr(tool, attr, None)
        if isinstance(value, str) and value.strip():
            return value.strip()

    raise TypeError(f"Unsupported tool object of type {type(tool).__name__}: missing name/id/__name__.")

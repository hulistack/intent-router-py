from __future__ import annotations

import json
from pathlib import Path

import pytest

from intent_router.config import (
    RetrievalMode,
    ToolDefinition,
    export_json_schema,
    load_config,
    load_config_dict,
)
from intent_router.errors import ConfigError


def test_load_yaml_json_toml_and_relative_paths(tmp_path: Path) -> None:
    yaml_path = tmp_path / "router.yaml"
    yaml_path.write_text(
        """
version: "1"
routing:
  mode: hybrid
  threshold: 0.5
  max_tools: 3
storage:
  path: "data/index.db"
embedder:
  provider: onnx
  model_dir: "models"
tools:
  - id: accounts
    description: Inspect accounts
    anchors:
      en: ["Show accounts"]
      cs: ["Ukaž účty"]
""",
        encoding="utf-8",
    )
    cfg = load_config(yaml_path)
    assert cfg.routing.mode == RetrievalMode.HYBRID
    assert cfg.storage.path == str((tmp_path / "data" / "index.db").resolve())
    assert cfg.embedder.model_dir == str((tmp_path / "models").resolve())

    json_path = tmp_path / "router.json"
    json_path.write_text(
        json.dumps(
            {
                "routing": {"mode": "lexical"},
                "storage": {"path": ":memory:"},
                "tools": [{"id": "t1", "description": "Tool one", "anchors": ["one", "one"]}],
            }
        ),
        encoding="utf-8",
    )
    cfg_json = load_config(json_path)
    assert cfg_json.storage.path == ":memory:"
    assert cfg_json.tools[0].iter_anchors(include_description=False) == [
        ("default", "anchor", "one")
    ]

    toml_path = tmp_path / "router.toml"
    toml_path.write_text(
        """
version = "1"
[routing]
mode = "lexical"

[[tools]]
id = "t_toml"
description = "TOML tool"
anchors = ["alpha", "beta"]
""",
        encoding="utf-8",
    )
    cfg_toml = load_config(toml_path)
    assert cfg_toml.tools[0].id == "t_toml"


def test_config_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    with pytest.raises(ConfigError) as missing:
        load_config(tmp_path / "missing.yaml")
    assert missing.value.code == "CONFIG_NOT_FOUND"

    bad_ext = tmp_path / "router.txt"
    bad_ext.write_text("{}", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(bad_ext)

    # Duplicate tool IDs
    with pytest.raises(ConfigError):
        load_config_dict(
            {
                "tools": [
                    {"id": "dup", "description": "First"},
                    {"id": "dup", "description": "Second"},
                ]
            }
        )

    # min_tools > max_tools
    with pytest.raises(ConfigError):
        load_config_dict(
            {
                "routing": {"min_tools": 4, "max_tools": 2},
                "tools": [{"id": "a", "description": "Tool A"}],
            }
        )

    # hybrid weights both zero
    with pytest.raises(ConfigError):
        load_config_dict(
            {
                "routing": {"mode": "hybrid", "semantic_weight": 0.0, "lexical_weight": 0.0},
                "tools": [{"id": "a", "description": "Tool A"}],
            }
        )

    # invalid threshold
    with pytest.raises(ConfigError):
        load_config_dict(
            {
                "routing": {"threshold": 1.0},
                "tools": [{"id": "a", "description": "Tool A"}],
            }
        )


def test_fingerprint_changes_on_enabled_tool_or_embedder_change() -> None:
    base = load_config_dict(
        {
            "tools": [
                {"id": "a", "description": "Alpha", "anchors": ["one"]},
                {"id": "b", "description": "Beta", "enabled": False},
            ]
        }
    )
    same = load_config_dict(
        {
            "tools": [
                {"id": "b", "description": "Beta modified", "enabled": False},
                {"id": "a", "description": "Alpha", "anchors": ["one"]},
            ]
        }
    )
    assert base.fingerprint("emb-1") == same.fingerprint("emb-1")
    assert base.fingerprint("emb-1") != base.fingerprint("emb-2")

    modified = load_config_dict(
        {
            "tools": [
                {"id": "a", "description": "Alpha", "anchors": ["one", "two"]},
            ]
        }
    )
    assert base.fingerprint("emb-1") != modified.fingerprint("emb-1")


def test_tool_definition_anchor_deduplication_and_schema_export() -> None:
    tool = ToolDefinition(
        id="find_users",
        description="Search users",
        anchors={"cs": ["  Najdi uživatele ", "Najdi uživatele", ""], "en": ["Find users"]},
    )
    anchors = tool.iter_anchors(include_description=True)
    assert anchors == [
        ("cs", "anchor", "Najdi uživatele"),
        ("en", "anchor", "Find users"),
        ("default", "description", "find_users: Search users"),
    ]

    schema = export_json_schema()
    assert schema["title"] == "RouterConfig"
    assert "tools" in schema["properties"]

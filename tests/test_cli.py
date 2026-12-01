from __future__ import annotations

import json
from pathlib import Path

from intent_router.cli import main

EXAMPLE_CONFIG = Path(__file__).resolve().parent.parent / "examples" / "ecommerce_support.yaml"


def test_cli_validate_and_schema(capsys) -> None:
    rc = main(["validate", str(EXAMPLE_CONFIG)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Valid configuration: 8 enabled tools" in out

    rc_schema = main(["schema"])
    assert rc_schema == 0
    schema = json.loads(capsys.readouterr().out)
    assert schema["title"] == "RouterConfig"


def test_cli_index_and_route_json(tmp_path: Path, capsys) -> None:
    cfg_copy = tmp_path / "router.yaml"
    raw = EXAMPLE_CONFIG.read_text(encoding="utf-8").replace(
        'path: ":memory:"',
        'path: "index.db"',
    )
    cfg_copy.write_text(raw, encoding="utf-8")

    assert main(["index", str(cfg_copy)]) == 0
    out_first = capsys.readouterr().out
    assert "re-indexed" in out_first

    assert main(["index", str(cfg_copy)]) == 0
    out_second = capsys.readouterr().out
    assert "cache-hit" in out_second

    assert (
        main(
            [
                "route",
                str(cfg_copy),
                "Sledovat stav zasilky a doruceni baliku",
                "--mode",
                "lexical",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["tools"][0]["tool_id"] == "track_shipment"

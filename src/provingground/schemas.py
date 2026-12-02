"""Access to the published JSON Schemas (packaged in the wheel, or read from the repo)."""

from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any, cast


def load_json_schema(filename: str) -> dict[str, Any]:
    packaged = resources.files("provingground") / "schema" / filename
    if packaged.is_file():
        return cast(dict[str, Any], json.loads(packaged.read_text()))
    repo = Path(__file__).resolve().parents[2] / "schema" / filename
    return cast(dict[str, Any], json.loads(repo.read_text()))

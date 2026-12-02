"""Scorecard schema access and validation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any, cast

import jsonschema

SCHEMA_VERSION = "0.1.0"


def load_schema() -> dict[str, Any]:
    packaged = resources.files("provingground") / "schema" / "scorecard.v0.schema.json"
    if packaged.is_file():
        return cast(dict[str, Any], json.loads(packaged.read_text()))
    repo = Path(__file__).resolve().parents[2] / "schema" / "scorecard.v0.schema.json"
    return cast(dict[str, Any], json.loads(repo.read_text()))


def validate(scorecard: Mapping[str, Any]) -> None:
    """Raise jsonschema.ValidationError if the scorecard does not match schema v0."""
    jsonschema.Draft202012Validator(
        load_schema(), format_checker=jsonschema.FormatChecker()
    ).validate(scorecard)

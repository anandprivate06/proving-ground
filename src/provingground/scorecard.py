"""Scorecard schema access and validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jsonschema

from provingground.schemas import load_json_schema

SCHEMA_VERSION = "0.1.0"


def load_schema() -> dict[str, Any]:
    return load_json_schema("scorecard.v0.schema.json")


def validate(scorecard: Mapping[str, Any]) -> None:
    """Raise jsonschema.ValidationError if the scorecard does not match schema v0."""
    jsonschema.Draft202012Validator(
        load_schema(), format_checker=jsonschema.FormatChecker()
    ).validate(scorecard)

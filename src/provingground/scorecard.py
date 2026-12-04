"""Scorecard schema access and validation (v0, v1 and v1.1, selected by ``schema_version``).

v1.1 (``1.1.0``) is v1 plus the domain-shift ladder fields; only runs of a suite with a
``shift_ladder`` produce it. Every other run keeps producing v1 (``1.0.0``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jsonschema

from provingground.schemas import load_json_schema

SCHEMA_VERSION = "0.1.0"
SCHEMA_VERSION_V1 = "1.0.0"
SCHEMA_VERSION_V1_1 = "1.1.0"
SCHEMA_FILES = {
    SCHEMA_VERSION: "scorecard.v0.schema.json",
    SCHEMA_VERSION_V1: "scorecard.v1.schema.json",
    SCHEMA_VERSION_V1_1: "scorecard.v1.1.schema.json",
}
V1_VERSIONS = frozenset({SCHEMA_VERSION_V1, SCHEMA_VERSION_V1_1})
"""Scorecard versions of the v1 family (Scoring v1, recomputed by ``pg validate``)."""


def load_schema(version: str = SCHEMA_VERSION) -> dict[str, Any]:
    if version not in SCHEMA_FILES:
        raise ValueError(f"unknown Scorecard schema_version {version!r}")
    return load_json_schema(SCHEMA_FILES[version])


def schema_label(scorecard: Mapping[str, Any]) -> str:
    """``"v1"`` for Scorecard v1 and v1.1 (both carry Scoring v1), else ``"v0"``."""
    return "v1" if scorecard.get("schema_version") in V1_VERSIONS else "v0"


def validate(scorecard: Mapping[str, Any]) -> None:
    """Raise jsonschema.ValidationError if the scorecard does not match its declared schema.

    The schema is chosen by ``schema_version`` (ADR-0007); anything that is not a known v1
    version is validated against v0, whose ``const`` then rejects it.
    """
    version = scorecard.get("schema_version")
    schema = load_schema(version if version in SCHEMA_FILES else SCHEMA_VERSION)
    jsonschema.Draft202012Validator(schema, format_checker=jsonschema.FormatChecker()).validate(
        scorecard
    )

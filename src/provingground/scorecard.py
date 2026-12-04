"""Scorecard schema access and validation (v0, v1 and v1.1, selected by ``schema_version``).

v1.1 (``1.1.0``) is v1 plus the embodiment block (ADR-0016) and the domain-shift ladder fields
(ADR-0012); only runs with an embodiment or a suite ``shift_ladder`` produce it. Every other
run keeps producing v1 (``1.0.0``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jsonschema

from provingground.schemas import load_json_schema

SCHEMA_VERSION = "0.1.0"
SCHEMA_VERSION_V1 = "1.0.0"
SCHEMA_VERSION_V1_1 = "1.1.0"
V1_FAMILY = (SCHEMA_VERSION_V1, SCHEMA_VERSION_V1_1)
SCHEMA_FILES = {
    SCHEMA_VERSION: "scorecard.v0.schema.json",
    SCHEMA_VERSION_V1: "scorecard.v1.schema.json",
    SCHEMA_VERSION_V1_1: "scorecard.v1.1.schema.json",
}


def load_schema(version: str = SCHEMA_VERSION) -> dict[str, Any]:
    if version not in SCHEMA_FILES:
        raise ValueError(f"unknown Scorecard schema_version {version!r}")
    return load_json_schema(SCHEMA_FILES[version])


def schema_label(scorecard: Mapping[str, Any]) -> str:
    """``"v1"`` for Scorecard v1 and v1.1 (both carry Scoring v1), else ``"v0"``."""
    return "v1" if scorecard.get("schema_version") in V1_FAMILY else "v0"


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
    _check_embodiment(scorecard)
    if "subsystem" in scorecard:
        from provingground.embodiment.subsystem import check_subsystem

        check_subsystem(scorecard)
    else:
        _check_no_orphan_first_confidence(scorecard)
    _check_gate(scorecard)
    _check_nonce_source(scorecard)


def _check_no_orphan_first_confidence(scorecard: Mapping[str, Any]) -> None:
    """``episode_outcomes[].first_confidence`` is the input of the ``subsystem`` block (issue
    #50) and is written only by fault-injection runs, which always write that block; without
    the block nothing reads or checks it, so it is rejected."""
    for r in scorecard.get("results", []):
        for e in r.get("episode_outcomes") or ():
            if "first_confidence" in e:
                raise jsonschema.ValidationError(
                    "results[].episode_outcomes[].first_confidence requires a subsystem block"
                )


def _check_nonce_source(scorecard: Mapping[str, Any]) -> None:
    """A VEXLARI-verified ladder Scorecard that records a nonce source must record ``host``.

    A nonce chosen by whoever started the run lets them precompute the blinded reset seeds,
    so the hosted service's certified and cloud runs use their own (issue #55). An absent
    source is unknown, not an error: Scorecards from 0.4.0 and earlier (including verified
    ones) did not record it and stay valid (``pg validate`` prints a note). Self-assessed
    Scorecards may record any source; it is self-reported.
    """
    ladder = scorecard.get("manifest", {}).get("shift_ladder")
    scoring = scorecard.get("scoring")
    if not isinstance(ladder, Mapping) or not isinstance(scoring, Mapping):
        return
    source = ladder.get("nonce_source")
    if scoring.get("assessment") == "vexlari-verified" and source not in (None, "host"):
        raise jsonschema.ValidationError(
            "manifest.shift_ladder.nonce_source must be 'host' on a vexlari-verified Scorecard "
            f"(got {source!r}): certified and cloud runs use the host's own shift nonce"
        )


def _check_gate(scorecard: Mapping[str, Any]) -> None:
    """If the Scorecard records gate metrics (ADR-0021), they must be internally consistent."""
    if "gate" in scorecard.get("manifest", {}) or any(
        isinstance(r, Mapping) and "gate" in r for r in scorecard.get("results", [])
    ):
        from provingground.gate.verify import check_gate_block

        check_gate_block(scorecard)


def _check_embodiment(scorecard: Mapping[str, Any]) -> None:
    """If the Scorecard records an embodiment manifest, it must be valid and match its hash.

    Scorecards without ``manifest.embodiment`` (everything before ADR-0016) are unaffected.
    """
    block = scorecard.get("manifest", {}).get("embodiment")
    if block is None:
        return
    # Local import keeps this module light for callers that never touch embodiments.
    from provingground.embodiment import EmbodimentError, embodiment_hash, validate_manifest

    try:
        validate_manifest(block["document"])
    except EmbodimentError as exc:
        raise jsonschema.ValidationError(f"manifest.embodiment.document: {exc}") from exc
    doc = block["document"]
    for key in ("name", "version"):
        if block[key] != doc.get(key):
            raise jsonschema.ValidationError(
                f"manifest.embodiment.{key} {block[key]!r} does not match the document's "
                f"{doc.get(key)!r}"
            )
    if embodiment_hash(block["document"]) != block["sha256"]:
        raise jsonschema.ValidationError(
            "manifest.embodiment.sha256 does not match the canonical hash of the document"
        )

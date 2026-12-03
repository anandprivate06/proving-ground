"""Load the SAI schemas (packaged in the wheel, or read from the repo) and validate messages."""

from __future__ import annotations

import json
from collections.abc import Mapping
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, cast

import jsonschema
import referencing

SAI_VERSION = "0.1"
MESSAGE_SCHEMA = "v0.1/message.schema.json"
DEFAULT_DOMAIN = "generic"


def _read(relative: str) -> dict[str, Any]:
    packaged = resources.files("provingground.sai") / "schemas" / relative
    if packaged.is_file():
        return cast(dict[str, Any], json.loads(packaged.read_text(encoding="utf-8")))
    repo = Path(__file__).resolve().parents[3] / "schemas" / "sai" / relative
    return cast(dict[str, Any], json.loads(repo.read_text(encoding="utf-8")))


@cache
def load_message_schema() -> dict[str, Any]:
    return _read(MESSAGE_SCHEMA)


@cache
def domain_registry() -> dict[str, dict[str, Any]]:
    """Domain id -> registry entry (``schema``, ``kind_requires``, ``description``)."""
    return cast(dict[str, dict[str, Any]], _read("domains/index.json")["domains"])


@cache
def load_domain_schema(domain: str) -> dict[str, Any]:
    entry = domain_registry().get(domain)
    if entry is None:
        raise KeyError(f"unknown SAI domain {domain!r}")
    return _read(f"domains/{entry['schema']}")


def make_validator(schema: dict[str, Any]) -> jsonschema.Draft202012Validator:
    """Validator with an empty registry: an unresolved ``$ref`` fails and is never fetched."""
    return jsonschema.Draft202012Validator(schema, registry=referencing.Registry())


@cache
def _message_validator() -> jsonschema.Draft202012Validator:
    return make_validator(load_message_schema())


@cache
def _domain_validator(domain: str) -> jsonschema.Draft202012Validator:
    return make_validator(load_domain_schema(domain))


def _fmt(err: jsonschema.ValidationError) -> str:
    loc = "/".join(str(p) for p in err.absolute_path)
    return f"{loc}: {err.message}" if loc else err.message


def validate_message(message: object) -> list[str]:
    """Envelope errors for one message (empty list if valid). Does not check the domain payload."""
    errors = sorted(_message_validator().iter_errors(message), key=lambda e: list(e.absolute_path))
    return [_fmt(e) for e in errors]


def validate_payload(message: Mapping[str, Any]) -> list[str]:
    """Domain-payload errors for an envelope-valid message (empty list if valid).

    Checks that the domain is registered, that ``payload_schema`` (if given) matches the registry
    entry (it is never fetched), that the payload validates against the domain schema, and that
    the keys the registry requires for the message kind are present.
    """
    domain = message.get("domain", DEFAULT_DOMAIN)
    entry = domain_registry().get(domain)
    if entry is None:
        return [f"unknown domain {domain!r}"]
    schema = load_domain_schema(domain)
    declared = message.get("payload_schema")
    if declared is not None and declared != schema["$id"]:
        return [f"payload_schema {declared!r} does not match domain {domain!r} ({schema['$id']})"]
    payload = message["payload"]
    errors = [
        "payload/" + _fmt(e) if e.absolute_path else "payload: " + e.message
        for e in sorted(_domain_validator(domain).iter_errors(payload), key=lambda e: e.message)
    ]
    required = entry.get("kind_requires", {}).get(message["kind"], [])
    errors += [
        f"payload: kind {message['kind']!r} in domain {domain!r} requires key {key!r}"
        for key in required
        if key not in payload
    ]
    return errors

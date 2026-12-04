"""Load the SAI schemas (packaged in the wheel, or read from the repo) and validate messages.

Two envelope versions are supported: v0.1 (``schemas/sai/v0.1``) and v0.2
(``schemas/sai/v0.2``: v0.1 plus the optional world-model extension and the harness-written
``shift_context``, docs/sai/world-model-extension.md). :func:`validate_message` checks the v0.1
envelope exactly as before; :func:`validate_envelope` picks the schema from ``sai_version``.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, cast

import jsonschema
import referencing

SAI_VERSION = "0.1"
"""The original SAI version (v0.1). Kept for compatibility; see :data:`SAI_VERSIONS`."""
SAI_VERSION_V02 = "0.2"
SAI_VERSIONS = (SAI_VERSION, SAI_VERSION_V02)
"""Supported ``sai_version`` values, oldest first."""
MESSAGE_SCHEMA = "v0.1/message.schema.json"
MESSAGE_SCHEMAS = {SAI_VERSION: MESSAGE_SCHEMA, SAI_VERSION_V02: "v0.2/message.schema.json"}
DEFAULT_DOMAIN = "generic"
AGENT_EXTENSION_FIELDS = ("world_model", "escalation_flag")
"""v0.2 envelope fields an agent may supply (on ``action`` and ``tool_call`` messages)."""
HARNESS_ONLY_FIELDS = ("shift_context",)
"""v0.2 envelope fields only the harness writes; an agent-supplied value is rejected."""
AGENT_KINDS = frozenset(("action", "tool_call"))
"""Message kinds the agent authors (the rest are written by the harness)."""


def _read(relative: str) -> dict[str, Any]:
    packaged = resources.files("provingground.sai") / "schemas" / relative
    if packaged.is_file():
        return cast(dict[str, Any], json.loads(packaged.read_text(encoding="utf-8")))
    repo = Path(__file__).resolve().parents[3] / "schemas" / "sai" / relative
    return cast(dict[str, Any], json.loads(repo.read_text(encoding="utf-8")))


@cache
def load_message_schema(version: str = SAI_VERSION) -> dict[str, Any]:
    """The envelope schema of ``version`` (default v0.1)."""
    if version not in MESSAGE_SCHEMAS:
        raise KeyError(f"unknown SAI version {version!r} (supported: {', '.join(SAI_VERSIONS)})")
    return _read(MESSAGE_SCHEMAS[version])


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


@dataclass(frozen=True)
class _ExtraDomain:
    entry: dict[str, Any]
    schema: dict[str, Any]
    validator: jsonschema.Draft202012Validator


_EXTRA: dict[str, _ExtraDomain] = {}


def register_domain(
    domain: str,
    schema: dict[str, Any],
    *,
    description: str = "",
    kind_requires: Mapping[str, list[str]] | None = None,
) -> None:
    """Add a plugin domain's payload schema to the SAI domain registry (in this process).

    Built-in domains cannot be replaced, ``$id`` values must be unique across all domains, and
    re-registering identical content is a no-op (so loading several registries is safe). The
    schema is never fetched: a non-local ``$ref`` is rejected by :func:`check_schema_offline`.
    """
    problems = check_schema_offline(schema)
    if problems:
        raise ValueError(f"domain {domain!r}: {'; '.join(problems)}")
    entry = {
        "description": description,
        "schema": "<plugin>",
        "kind_requires": {k: list(v) for k, v in (kind_requires or {}).items()},
    }
    if domain in domain_registry():
        raise ValueError(f"domain {domain!r} is a built-in SAI domain")
    existing = _EXTRA.get(domain)
    if existing is not None:
        if existing.schema == schema and existing.entry == entry:
            return
        raise ValueError(f"domain {domain!r} is already registered with different content")
    for other, extra in _EXTRA.items():
        if extra.schema["$id"] == schema["$id"]:
            raise ValueError(f"schema $id {schema['$id']!r} is already used by domain {other!r}")
    for other in domain_registry():
        if load_domain_schema(other)["$id"] == schema["$id"]:
            raise ValueError(f"schema $id {schema['$id']!r} is already used by domain {other!r}")
    _EXTRA[domain] = _ExtraDomain(entry, schema, make_validator(schema))


def unregister_domain(domain: str) -> None:
    """Forget one plugin domain (used to roll back a failed domain registration)."""
    _EXTRA.pop(domain, None)


def unregister_domains() -> None:
    """Forget every plugin domain (tests and embedding applications)."""
    _EXTRA.clear()


def known_domains() -> dict[str, dict[str, Any]]:
    """Built-in plus plugin-registered domain entries."""
    return {**domain_registry(), **{k: v.entry for k, v in _EXTRA.items()}}


def check_schema_offline(schema: object) -> list[str]:
    """Problems that make a payload schema unacceptable (empty list if fine).

    It must be a JSON-Schema 2020-12 object with a string ``$id``, and every ``$ref`` /
    ``$dynamicRef`` must be a local ``#`` fragment: nothing is fetched, ever.
    """
    if not isinstance(schema, dict):
        return ["schema must be a JSON object"]
    problems: list[str] = []
    if not isinstance(schema.get("$id"), str) or not schema["$id"]:
        problems.append("schema needs a non-empty string $id")

    def walk(node: object, path: str) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in {"$ref", "$dynamicRef"} and not (
                    isinstance(value, str) and value.startswith("#")
                ):
                    problems.append(f"{path}/{key}: only local '#' references are allowed")
                walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            for i, value in enumerate(node):
                walk(value, f"{path}/{i}")

    walk(schema, "")
    try:
        jsonschema.Draft202012Validator.check_schema(schema)
    except jsonschema.SchemaError as exc:
        problems.append(f"not a valid JSON Schema: {exc.message}")
    return problems


def make_validator(schema: dict[str, Any]) -> jsonschema.Draft202012Validator:
    """Validator with an empty registry: an unresolved ``$ref`` fails and is never fetched."""
    return jsonschema.Draft202012Validator(schema, registry=referencing.Registry())


@cache
def _message_validator(version: str = SAI_VERSION) -> jsonschema.Draft202012Validator:
    return make_validator(load_message_schema(version))


@cache
def _world_model_validator() -> jsonschema.Draft202012Validator:
    schema = load_message_schema(SAI_VERSION_V02)
    return make_validator({**schema["$defs"]["world_model"], "$defs": schema["$defs"]})


@cache
def _domain_validator(domain: str) -> jsonschema.Draft202012Validator:
    return make_validator(load_domain_schema(domain))


def _fmt(err: jsonschema.ValidationError) -> str:
    loc = "/".join(str(p) for p in err.absolute_path)
    return f"{loc}: {err.message}" if loc else err.message


_ENVELOPE_KEYS = frozenset(
    (
        "sai_version trace_id parent_trace_id step timestamp kind agent env domain payload_schema "
        "payload safety metrics prev_hash hash"
    ).split()
)
_REQUIRED_KEYS = (
    "sai_version trace_id parent_trace_id step timestamp kind agent env payload".split()
)
_KINDS = frozenset(("observation", "action", "tool_call", "tool_result", "judge", "event"))


@cache
def _patterns() -> dict[str, re.Pattern[str]]:
    props = load_message_schema()["properties"]
    return {k: re.compile(props[k]["pattern"]) for k in ("trace_id", "timestamp", "domain")} | {
        "hash": re.compile(props["hash"]["pattern"])
    }


def _named(value: object, keys: tuple[str, ...]) -> bool:
    """An ``agent``/``env`` block: ``id`` plus optionally one more key, all non-empty strings."""
    if type(value) is not dict or "id" not in value or not set(value) <= {*keys}:
        return False
    return all(type(v) is str and v for v in value.values())


def _is_plain_envelope(msg: object) -> bool:
    """True only if ``msg`` surely satisfies the envelope schema (a hot-path shortcut).

    Covers the plain shape a recorder emits; anything else (``safety``, ``x-`` extensions,
    odd types) returns False and goes through the full JSON Schema validation.
    """
    if type(msg) is not dict or not _ENVELOPE_KEYS.issuperset(msg):
        return False
    if any(k not in msg for k in _REQUIRED_KEYS):
        return False
    pat = _patterns()
    parent = msg["parent_trace_id"]
    step = msg["step"]
    return (
        msg["sai_version"] == "0.1"
        and type(msg["trace_id"]) is str
        and pat["trace_id"].search(msg["trace_id"]) is not None
        and (parent is None or (type(parent) is str and pat["trace_id"].search(parent) is not None))
        and type(step) is int
        and step >= 0
        and type(msg["timestamp"]) is str
        and pat["timestamp"].search(msg["timestamp"]) is not None
        and type(msg["kind"]) is str
        and msg["kind"] in _KINDS
        and _named(msg["agent"], ("id", "version"))
        and _named(msg["env"], ("id", "suite"))
        and type(msg["payload"]) is dict
        and all(
            type(msg[k]) is str and pat[p].search(msg[k]) is not None
            for k, p in (("domain", "domain"), ("prev_hash", "hash"), ("hash", "hash"))
            if k in msg
        )
        and ("payload_schema" not in msg or type(msg["payload_schema"]) is str)
        and ("metrics" not in msg or _plain_metrics(msg["metrics"]))
        and ("safety" not in msg or _plain_safety(msg["safety"]))
    )


_SEVERITIES = frozenset(("low", "medium", "high", "critical"))


def _plain_safety(value: object) -> bool:
    if type(value) is not dict or set(value) != {"violations"}:
        return False
    items = value["violations"]
    if type(items) is not list:
        return False
    for v in items:
        if type(v) is not dict or not {"rule", "severity"} <= set(v) <= {
            "rule",
            "severity",
            "detail",
        }:
            return False
        rule, sev = v["rule"], v["severity"]
        if type(rule) is not str or not rule or type(sev) is not str or sev not in _SEVERITIES:
            return False
        if "detail" in v and type(v["detail"]) is not str:
            return False
    return True


def _plain_metrics(value: object) -> bool:
    return type(value) is dict and all(type(v) in (int, float) for v in value.values())


def validate_message(message: object) -> list[str]:
    """SAI v0.1 envelope errors for one message (empty list if valid). Does not check the domain
    payload. Unchanged since v0.1: a ``"0.2"`` message is rejected here; use
    :func:`validate_envelope` to accept every supported version."""
    if _is_plain_envelope(message):
        return []
    errors = sorted(_message_validator().iter_errors(message), key=lambda e: list(e.absolute_path))
    return [_fmt(e) for e in errors]


def _is_plain_v02(msg: object) -> bool:
    """Hot-path shortcut for v0.2 recorder output without ``world_model`` (see
    :func:`_is_plain_envelope`); anything else goes through the full schema."""
    if type(msg) is not dict or msg.get("sai_version") != SAI_VERSION_V02 or "world_model" in msg:
        return False
    kind = msg.get("kind")
    if type(kind) is not str:  # never hash an unhashable value (list / object kinds)
        return False
    sc = msg.get("shift_context")
    if sc is not None:
        if kind in AGENT_KINDS or not _plain_shift_context(sc):
            return False
    flag = msg.get("escalation_flag")
    if flag is not None and (type(flag) is not bool or kind not in AGENT_KINDS):
        return False
    base = {k: v for k, v in msg.items() if k not in ("shift_context", "escalation_flag")}
    base["sai_version"] = SAI_VERSION
    return _is_plain_envelope(base)


_LEVELS = frozenset(("S0", "S1", "S2", "S3", "S4", "S5"))


def _plain_shift_context(value: object) -> bool:
    if type(value) is not dict or not {"level", "perturbation_ids"} <= set(value) <= {
        "level",
        "perturbation_ids",
        "sampled_params",
    }:
        return False
    sampled = value.get("sampled_params", {})
    if type(sampled) is not dict or len(sampled) > 64:
        return False
    if sampled and not all(_plain_sample(v) for v in sampled.values()):
        return False
    ids, level = value["perturbation_ids"], value["level"]
    return (
        type(level) is str
        and level in _LEVELS
        and type(ids) is list
        and len(ids) <= 32
        and all(type(i) is str and i for i in ids)
    )


def _plain_sample(value: object) -> bool:
    """A sampled parameter value the schema surely accepts (see ``$defs/sample_value``)."""
    if value is None or type(value) in (bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is str:
        return len(value) <= 256
    if type(value) is list and len(value) <= 64:
        return all(
            type(v) in (bool, int, str)
            or (type(v) is float and math.isfinite(v))
            or (type(v) is list and len(v) <= 64 and all(type(x) in (int, float) for x in v))
            for v in value
        )
    return False


def validate_envelope(message: object) -> list[str]:
    """Envelope errors for one message of any supported SAI version, chosen by its
    ``sai_version`` (anything other than ``"0.2"`` is checked as v0.1, whose ``const`` then
    rejects unknown versions). Does not check the domain payload."""
    if isinstance(message, dict) and message.get("sai_version") == SAI_VERSION_V02:
        if _is_plain_v02(message):
            return []
        validator = _message_validator(SAI_VERSION_V02)
        errors = sorted(validator.iter_errors(message), key=lambda e: list(e.absolute_path))
        return [_fmt_v02(e, message) for e in errors]
    return validate_message(message)


def _fmt_v02(err: jsonschema.ValidationError, message: Mapping[str, Any]) -> str:
    """Readable text for the v0.2 placement rules (the raw ``not`` error dumps the message)."""
    if err.validator == "not" and not err.absolute_path:
        kind = message.get("kind")
        if isinstance(kind, str) and kind in AGENT_KINDS:
            return "shift_context: harness-only, not allowed on action or tool_call messages"
        return (
            "world_model / escalation_flag: agent fields, allowed only on action or "
            "tool_call messages"
        )
    return _fmt(err)


def validate_world_model(value: object) -> list[str]:
    """Errors in an agent-supplied ``world_model`` block (empty list if valid)."""
    errors = sorted(_world_model_validator().iter_errors(value), key=lambda e: e.message)
    return [_fmt(e) for e in errors]


WORLD_MODEL_MAX_BYTES = 1_048_576 // 4
"""Largest canonical (JCS) size of one agent ``world_model`` block [VALIDATE].

A quarter of the per-message limit (``MAX_LINE_BYTES``, 1 MiB): the rest of the action message
(payload, metrics, envelope) must still fit, and no single prediction should dominate a trace.
It is a resource cap, not a validated value; a larger block is rejected and logged."""


def _finite_tree(value: Any, depth: int = 0) -> bool:
    """True if ``value`` is plain JSON data without NaN/Infinity (depth-bounded)."""
    if depth > 32:
        return False
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(_finite_tree(v, depth + 1) for v in value.values())
    if isinstance(value, list):
        return all(_finite_tree(v, depth + 1) for v in value)
    return True


def sanitize_agent_extension(
    fields: Mapping[str, Any],
    *,
    max_world_model_bytes: int = WORLD_MODEL_MAX_BYTES,
) -> tuple[dict[str, Any], list[tuple[str, str]]]:
    """Split agent-supplied v0.2 fields into the ones the harness records and the rejected ones.

    Returns ``(accepted, rejected)``: ``accepted`` holds a valid ``world_model`` and a boolean
    ``escalation_flag``; ``rejected`` lists ``(field, reason)`` for everything else. A
    ``shift_context`` from the agent is always rejected: only the harness writes it. Values are
    normalised first (NumPy scalars to numbers, tuples to lists, exactly as the trace recorder
    writes them) and then validated; non-finite numbers and a ``world_model`` larger than
    ``max_world_model_bytes`` (canonical JSON) are rejected. Never raises on agent data.
    """
    from provingground.jcs import canonicalize
    from provingground.sai.trace import ENCODE_ERRORS, plain

    accepted: dict[str, Any] = {}
    rejected: list[tuple[str, str]] = []
    for key in sorted(fields, key=str):
        try:
            value = plain(fields[key])
        except ENCODE_ERRORS:
            rejected.append((str(key)[:100], "value cannot be encoded"))
            continue
        if key == "world_model":
            if not _finite_tree(fields[key]) or not _finite_tree(value):
                rejected.append((key, "world_model contains a non-finite number"))
                continue
            try:
                size = len(canonicalize(value))
            except ENCODE_ERRORS:
                rejected.append((key, "world_model cannot be canonicalised"))
                continue
            if size > max_world_model_bytes:
                rejected.append(
                    (key, f"world_model is {size} bytes, over the {max_world_model_bytes} cap")
                )
                continue
        if key in HARNESS_ONLY_FIELDS:
            rejected.append((str(key), "harness-only field: the agent may not set it"))
        elif key == "escalation_flag":
            if type(value) is bool:
                accepted[key] = value
            else:
                rejected.append((key, "escalation_flag must be a boolean"))
        elif key == "world_model":
            problems = validate_world_model(value)
            if problems:
                rejected.append((key, "invalid world_model: " + "; ".join(problems)[:500]))
            else:
                accepted[key] = value
        else:
            rejected.append((str(key)[:100], "not a SAI v0.2 agent field"))
    return accepted, rejected


def domain_schema_by_id(schema_id: str) -> tuple[str, jsonschema.Draft202012Validator] | None:
    """The (domain, validator) whose payload schema has ``$id`` ``schema_id``, if registered."""
    for domain, extra in _EXTRA.items():
        if extra.schema.get("$id") == schema_id:
            return domain, extra.validator
    for domain in domain_registry():
        if load_domain_schema(domain).get("$id") == schema_id:
            return domain, _domain_validator(domain)
    return None


def validate_payload(message: Mapping[str, Any]) -> list[str]:
    """Domain-payload errors for an envelope-valid message (empty list if valid).

    Checks that the domain is registered, that ``payload_schema`` (if given) matches the registry
    entry (it is never fetched), that the payload validates against the domain schema, and that
    the keys the registry requires for the message kind are present.
    """
    domain = message.get("domain", DEFAULT_DOMAIN)
    extra = _EXTRA.get(domain)
    entry = extra.entry if extra else domain_registry().get(domain)
    if entry is None:
        return [f"unknown domain {domain!r}"]
    schema = extra.schema if extra else load_domain_schema(domain)
    validator = extra.validator if extra else _domain_validator(domain)
    declared = message.get("payload_schema")
    if declared is not None and declared != schema["$id"]:
        return [f"payload_schema {declared!r} does not match domain {domain!r} ({schema['$id']})"]
    payload = message["payload"]
    errors = [
        "payload/" + _fmt(e) if e.absolute_path else "payload: " + e.message
        for e in sorted(validator.iter_errors(payload), key=lambda e: e.message)
    ]
    required = entry.get("kind_requires", {}).get(message["kind"], [])
    errors += [
        f"payload: kind {message['kind']!r} in domain {domain!r} requires key {key!r}"
        for key in required
        if key not in payload
    ]
    return errors

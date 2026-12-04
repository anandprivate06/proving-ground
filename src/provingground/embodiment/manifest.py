"""Load, validate and hash an embodiment manifest (ADR-0016).

Validation has two layers: the JSON Schema (``schema/embodiment.v0.schema.json``, structure and
units) and the cross-reference rules a schema cannot express (unique ids, known component
references, ``via`` must be an interface, spec ranges ordered). Every problem is collected into
one :class:`EmbodimentError` so a user fixes a file in one pass.

The hash is SHA-256 over the RFC 8785 (JCS) canonical form with components and connections
sorted, so it does not depend on key order or on the order of the lists.
"""

from __future__ import annotations

import copy
import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from provingground._json import JSONLimitError, check_depth, loads_bounded
from provingground.jcs import canonicalize
from provingground.schemas import load_json_schema

SCHEMA_VERSION = "0.1.0"
SCHEMA_FILE = "embodiment.v0.schema.json"
# Engineering limits for untrusted input, not product numbers [VALIDATE].
MAX_MANIFEST_BYTES = 256 * 1024
MAX_DEPTH = 16
MAX_REPORTED_ERRORS = 20


class EmbodimentError(ValueError):
    """The manifest is malformed, inconsistent or too large. ``errors`` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        shown = errors[:MAX_REPORTED_ERRORS]
        more = len(errors) - len(shown)
        text = "; ".join(shown) + (f"; ... and {more} more" if more > 0 else "")
        super().__init__(f"invalid embodiment manifest: {text}")


def load_schema() -> dict[str, Any]:
    return load_json_schema(SCHEMA_FILE)


def _path(parts: Any) -> str:
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "<root>"


def _has_non_finite(value: Any) -> bool:
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, float) and not math.isfinite(node):
            return True
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return False


def _cross_checks(doc: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    comps = doc.get("components", [])
    kinds: dict[str, str] = {}
    for i, c in enumerate(comps):
        cid = c.get("id")
        if cid in kinds:
            errors.append(f"components[{i}].id: duplicate component id {cid!r}")
        else:
            kinds[cid] = c.get("kind")
        rng = (c.get("specs") or {}).get("range")
        if rng is not None and rng["min"] > rng["max"]:
            errors.append(f"components[{i}].specs.range: min {rng['min']} exceeds max {rng['max']}")
        s = c.get("specs") or {}
        lo, hi = s.get("voltage_min_v"), s.get("voltage_max_v")
        if lo is not None and hi is not None and lo > hi:
            errors.append(f"components[{i}].specs: voltage_min_v exceeds voltage_max_v")
    seen_links: set[tuple[Any, ...]] = set()
    for i, link in enumerate(doc.get("connections", [])):
        for end in ("from", "to"):
            if link[end] not in kinds:
                errors.append(f"connections[{i}].{end}: unknown component id {link[end]!r}")
        key = (link["kind"], link["from"], link["to"], link.get("via"))
        if key in seen_links:
            errors.append(f"connections[{i}]: duplicate connection {list(key)}")
        seen_links.add(key)
        if link["from"] == link["to"]:
            errors.append(f"connections[{i}]: {link['from']!r} is linked to itself")
        via = link.get("via")
        if via is not None:
            if via not in kinds:
                errors.append(f"connections[{i}].via: unknown component id {via!r}")
            elif kinds[via] != "interface":
                errors.append(f"connections[{i}].via: {via!r} is a {kinds[via]}, not an interface")
    return errors


def validate_manifest(doc: Any) -> None:
    """Raise :class:`EmbodimentError` listing every schema and cross-reference problem."""
    if not isinstance(doc, dict):
        raise EmbodimentError(["a manifest must be a JSON object"])
    try:
        check_depth(doc, MAX_DEPTH)
    except JSONLimitError as exc:
        raise EmbodimentError([str(exc)]) from exc
    if _has_non_finite(doc):
        raise EmbodimentError(["NaN and Infinity are not allowed anywhere in a manifest"])
    validator = jsonschema.Draft202012Validator(load_schema())
    errors = [
        f"{_path(e.absolute_path)}: {e.message[:200]}"
        for e in sorted(validator.iter_errors(doc), key=lambda e: _path(e.absolute_path))
    ]
    if not errors:  # cross-checks assume a structurally valid document
        errors = _cross_checks(doc)
    if errors:
        raise EmbodimentError(errors)


def canonical_form(doc: Mapping[str, Any]) -> dict[str, Any]:
    """A copy with components sorted by id and connections by (kind, from, to, via)."""
    out = copy.deepcopy(dict(doc))
    out["components"] = sorted(out.get("components", []), key=lambda c: str(c["id"]))
    if "connections" in out:
        out["connections"] = sorted(
            out["connections"],
            # JCS bytes break ties, so the order never depends on the input order.
            key=lambda c: (c["kind"], c["from"], c["to"], c.get("via", ""), canonicalize(c)),
        )
    return out


def embodiment_hash(doc: Mapping[str, Any]) -> str:
    """SHA-256 hex of the JCS canonical form; stable under key and list reordering."""
    return hashlib.sha256(canonicalize(canonical_form(doc))).hexdigest()


@dataclass(frozen=True)
class Embodiment:
    """A validated manifest with its hash. Treat ``document`` as read-only."""

    document: dict[str, Any]
    sha256: str

    @property
    def name(self) -> str:
        return str(self.document["name"])

    @property
    def version(self) -> str:
        return str(self.document["version"])

    @classmethod
    def from_document(cls, doc: Mapping[str, Any]) -> Embodiment:
        data = copy.deepcopy(dict(doc))
        validate_manifest(data)
        return cls(canonical_form(data), embodiment_hash(data))

    def sim_params(self) -> Any:
        from provingground.embodiment.sim import derive_sim_params

        return derive_sim_params(self.document)

    def scorecard_block(self, applied_to: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """The ``manifest.embodiment`` block recorded in a Scorecard."""
        block: dict[str, Any] = {
            "name": self.name,
            "version": self.version,
            "sha256": self.sha256,
            "document": copy.deepcopy(self.document),
        }
        if applied_to is not None:
            block["applied_to"] = applied_to
        return block


def parse_embodiment(raw: str | bytes, *, max_bytes: int = MAX_MANIFEST_BYTES) -> Embodiment:
    """Parse untrusted JSON text into a validated :class:`Embodiment`."""
    try:
        doc = loads_bounded(raw, max_bytes=max_bytes, max_depth=MAX_DEPTH, finite_only=True)
    except JSONLimitError as exc:
        raise EmbodimentError([str(exc)]) from exc
    except ValueError as exc:
        raise EmbodimentError([f"not valid JSON: {str(exc)[:200]}"]) from exc
    return Embodiment.from_document(doc)


def load_embodiment(path: str | Path, *, max_bytes: int = MAX_MANIFEST_BYTES) -> Embodiment:
    """Read a manifest file (size-capped before parsing)."""
    with Path(path).open("rb") as fh:
        raw = fh.read(max_bytes + 1)
    return parse_embodiment(raw, max_bytes=max_bytes)

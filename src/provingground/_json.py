"""Bounded JSON parsing for untrusted input (agent replies, HTTP responses, IPC lines).

``json.loads`` on a deeply nested document raises ``RecursionError`` (not ``ValueError``), and
a merely deep result can still break later recursive code (schema validation, ``json.dumps``,
``copy.deepcopy``). :func:`loads_bounded` turns both into :class:`JSONLimitError`, a
``ValueError``, so callers can handle untrusted JSON with one ``except ValueError``.
"""

from __future__ import annotations

import json
from typing import Any

DEFAULT_MAX_DEPTH = 64


class JSONLimitError(ValueError):
    """The JSON document is too large or too deeply nested."""


def check_depth(value: Any, max_depth: int = DEFAULT_MAX_DEPTH) -> None:
    """Raise :class:`JSONLimitError` if containers nest deeper than ``max_depth`` (iterative)."""
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            children: Any = node.values()
        elif isinstance(node, list | tuple):
            children = node
        else:
            continue
        if depth > max_depth:
            raise JSONLimitError(f"JSON nesting exceeds {max_depth} levels")
        stack.extend((child, depth + 1) for child in children)


def _reject_constant(name: str) -> Any:
    raise JSONLimitError(f"non-finite number {name} is not allowed")


def _finite_float(text: str) -> float:
    value = float(text)
    if value in (float("inf"), float("-inf")):
        raise JSONLimitError(f"number {text[:32]} overflows")
    return value


def loads_bounded(
    raw: str | bytes,
    *,
    max_bytes: int | None = None,
    max_depth: int = DEFAULT_MAX_DEPTH,
    finite_only: bool = False,
) -> Any:
    """``json.loads`` with a size cap and a nesting cap; raises ``ValueError`` on any problem.

    With ``finite_only``, ``NaN``/``Infinity`` literals and numbers that overflow to infinity
    are rejected too.
    """
    if max_bytes is not None and len(raw) > max_bytes:
        raise JSONLimitError(f"JSON document exceeds {max_bytes} bytes")
    kwargs: dict[str, Any] = {}
    if finite_only:
        kwargs["parse_constant"] = _reject_constant
        kwargs["parse_float"] = _finite_float
    try:
        value = json.loads(raw, **kwargs)
    except RecursionError:
        raise JSONLimitError(f"JSON nesting exceeds {max_depth} levels") from None
    check_depth(value, max_depth)
    return value

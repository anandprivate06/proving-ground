"""Strict decoding helpers shared by the trust verifiers (all input is untrusted)."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Any

from provingground._json import JSONLimitError, check_depth

MAX_DEPTH = 32
HEX64 = re.compile(r"[0-9a-f]{64}")
# XML Schema dateTimeStamp (VC Data Model 2.0 section 4.9): the timezone is mandatory.
_DATETIME_STAMP = re.compile(r"-?\d{4,}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2})")


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise JSONLimitError(f"duplicate JSON member {key[:64]!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise JSONLimitError(f"non-finite number {name} is not allowed")


def strict_json(raw: str | bytes, *, max_bytes: int, what: str) -> Any:
    """Parse untrusted JSON: size cap, nesting cap, no duplicate members, no NaN/Infinity.

    Duplicate members are rejected because different parsers keep different duplicates, which
    would let two verifiers see two different documents behind one signature.
    """
    if len(raw) > max_bytes:
        raise JSONLimitError(f"{what} exceeds {max_bytes} bytes")
    try:
        value = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except RecursionError:
        raise JSONLimitError(f"{what}: JSON nesting too deep") from None
    except UnicodeDecodeError:
        raise JSONLimitError(f"{what} is not UTF-8") from None
    except json.JSONDecodeError as exc:
        raise JSONLimitError(f"{what} is not valid JSON ({exc.msg})") from None
    check_depth(value, MAX_DEPTH)
    return value


def parse_hex32(value: object, what: str) -> bytes:
    """A lowercase 64-character hex string (one SHA-256 digest)."""
    if not isinstance(value, str) or not HEX64.fullmatch(value):
        raise ValueError(f"{what} must be 64 lowercase hex characters")
    return bytes.fromhex(value)


def parse_datetime_stamp(value: object, what: str) -> datetime:
    """An XML Schema dateTimeStamp (RFC 3339 with a mandatory offset), as an aware datetime."""
    if not isinstance(value, str) or not _DATETIME_STAMP.fullmatch(value):
        raise ValueError(f"{what} must be a date-time with a timezone")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{what} is not a valid date-time") from None
    return parsed.astimezone(UTC)


def utcnow() -> datetime:
    return datetime.now(UTC)

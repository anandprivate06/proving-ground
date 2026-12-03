"""RFC 8785 JSON Canonicalization Scheme (JCS).

A small, dependency-free canonicaliser used to verify Scorecard signatures. It supports the
JSON data model produced by :func:`json.loads` (dict, list, str, int, float, bool, None).

Rules implemented (RFC 8785 section 3.2):
- no insignificant whitespace;
- object members sorted by the UTF-16 code units of their names;
- strings escaped as in ECMAScript ``JSON.stringify`` (only ``"``, ``\\`` and control
  characters are escaped; control characters without a short form use lowercase ``\\u00xx``);
- numbers serialised with the ECMAScript ``Number.prototype.toString`` algorithm
  (shortest round-trip digits, exponent form outside ``1e-7 <= |x| < 1e21``).
"""

from __future__ import annotations

import math
from json.encoder import encode_basestring
from typing import Any

__all__ = ["canonicalize", "format_number"]


def format_number(value: float | int) -> str:
    """Serialise a number the way ECMAScript ``Number.prototype.toString`` does."""
    if isinstance(value, bool):  # pragma: no cover - guarded by caller
        raise TypeError("bool is not a number")
    if isinstance(value, int):
        value = int(value)  # drop subclasses (their __str__/__repr__ must not leak)
        if abs(value) >= 2**53:
            # Integers beyond IEEE-754 safe range are serialised via their double value.
            return format_number(float(value))
        return str(value)
    value = float(value)  # drop subclasses such as numpy.float64
    if math.isnan(value) or math.isinf(value):
        raise ValueError("NaN and Infinity are not valid JSON numbers")
    if value == 0:
        return "0"  # also normalises -0
    plain = repr(value)
    if "e" not in plain:
        # repr() and ECMAScript agree on plain decimals (which cover 1e-4 <= |x| < 1e16);
        # only the trailing ".0" of whole numbers differs.
        return plain[:-2] if plain.endswith(".0") else plain
    sign = "-" if value < 0 else ""
    mantissa, _, exp_text = repr(abs(value)).partition("e")
    exp = int(exp_text) if exp_text else 0
    int_part, _, frac_part = mantissa.partition(".")
    digits = (int_part + frac_part).lstrip("0")
    # Position of the decimal point relative to the start of `digits` (ECMAScript "n").
    leading_zeros = len(int_part + frac_part) - len((int_part + frac_part).lstrip("0"))
    n = len(int_part) - leading_zeros + exp
    digits = digits.rstrip("0") or "0"
    k = len(digits)
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        exp_str = f"e{'+' if e >= 0 else '-'}{abs(e)}"
        out = digits + exp_str if k == 1 else digits[0] + "." + digits[1:] + exp_str
    return sign + out


def _encode(value: Any, parts: list[str]) -> None:
    if value is None:
        parts.append("null")
    elif value is True:
        parts.append("true")
    elif value is False:
        parts.append("false")
    elif isinstance(value, int | float):
        parts.append(format_number(value))
    elif isinstance(value, str):
        parts.append(encode_basestring(value))
    elif isinstance(value, list | tuple):
        parts.append("[")
        for i, item in enumerate(value):
            if i:
                parts.append(",")
            _encode(item, parts)
        parts.append("]")
    elif isinstance(value, dict):
        parts.append("{")
        if not all(isinstance(k, str) for k in value):
            raise TypeError("JSON object keys must be strings")
        keys = sorted(value)
        if not all(k.isascii() for k in keys):  # code-point order differs from UTF-16 order
            keys = sorted(value, key=lambda k: k.encode("utf-16-be"))
        for i, key in enumerate(keys):
            if i:
                parts.append(",")
            parts.append(encode_basestring(key))
            parts.append(":")
            _encode(value[key], parts)
        parts.append("}")
    else:
        raise TypeError(f"Unsupported type for JCS: {type(value).__name__}")


def canonicalize(value: Any) -> bytes:
    """Return the RFC 8785 canonical UTF-8 encoding of a JSON value."""
    parts: list[str] = []
    _encode(value, parts)
    return "".join(parts).encode("utf-8")

"""Hash-chained SAI traces (ADR-0010): recording, verification and replay digests.

Chain rule (v0.1, may change): every message carries ``prev_hash`` and ``hash``, both 64
lower-case hex characters. ``hash`` is the sha256 of the RFC 8785 (JCS) canonical form of the
message *without* its ``hash`` member (``prev_hash`` is included). The first message's
``prev_hash`` is the sha256 of the UTF-8 string ``"provingground-sai-trace-v0.1\\0" + trace_id``
(``trace_id`` lower-case). A trace file holds exactly one trace. The file sha256 is taken over
the file bytes as written: one canonical (JCS) message per line, each ending in ``"\\n"``.

The chain head (last hash, message count, file sha256, achieved SAI level) is recorded in the
Scorecard manifest as ``trace``. Tail truncation is only detectable against that head.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from json.encoder import encode_basestring
from typing import Any, BinaryIO

from provingground._json import check_depth
from provingground.jcs import canonicalize
from provingground.sai.conformance import (
    MAX_FILE_BYTES,
    MAX_LINE_BYTES,
    MAX_MESSAGES,
    bounded_lines,
    check_stream,
)

GENESIS_PREFIX = "provingground-sai-trace-v0.1"
VOLATILE_KEYS = ("trace_id", "timestamp", "prev_hash", "hash", "metrics")
SEVERITIES = ("low", "medium", "high", "critical")
MAX_DEPTH = 32
SAFE_INT = 2**53
_SURROGATES = re.compile("[\ud800-\udfff]")
ENCODE_ERRORS = (TypeError, ValueError, OverflowError, UnicodeError, RecursionError)


def genesis_hash(trace_id: str) -> str:
    return hashlib.sha256(f"{GENESIS_PREFIX}\0{trace_id.lower()}".encode()).hexdigest()


def message_hash(message: Mapping[str, Any]) -> str:
    body = {k: v for k, v in message.items() if k != "hash"}
    return hashlib.sha256(canonicalize(body)).hexdigest()


def replay_digest(messages: Iterable[Mapping[str, Any]]) -> str:
    """sha256 over the messages minus per-run fields (trace id, timestamps, hashes, metrics).

    Two runs of a deterministic environment with the same seed, suite and agent give the same
    digest; measured values (latency, CPU time) and the random trace id are excluded.
    """
    stripped = [{k: v for k, v in m.items() if k not in VOLATILE_KEYS} for m in messages]
    return hashlib.sha256(canonicalize(stripped)).hexdigest()


def _text(value: str) -> str:
    return _SURROGATES.sub("\ufffd", value)


def plain(value: Any, depth: int = 0) -> Any:
    """Convert a value to JSON data that JCS can always encode, without inventing content.

    - integers with absolute value of 2**53 or more are recorded as their decimal string
      (JCS would round them to a double); an integer too large to print becomes a marker string;
    - lone UTF-16 surrogates in strings (and keys) are replaced by U+FFFD;
    - non-finite floats become ``{"$float": "nan" | "inf" | "-inf"}`` (distinct from the strings);
    - tuples and NumPy-like values become lists/numbers, mapping keys become strings, anything
      else becomes its ``str``; nesting deeper than 32 becomes the string ``"<too deep>"``.
    """
    if depth > MAX_DEPTH:
        return "<too deep>"
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if -SAFE_INT < value < SAFE_INT:
            return int(value)
        try:
            return str(int(value))
        except ValueError:  # beyond Python's int-to-str digit limit
            return f"<integer, {int(value).bit_length()} bits>"
    if isinstance(value, str):
        return _text(str(value))
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else {"$float": str(float(value))}
    if isinstance(value, Mapping):
        return {_text(str(k)): plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v, depth + 1) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return plain(tolist(), depth + 1)
    return _text(str(value))


def _scalar(value: Any) -> Any:
    """NumPy scalars (np.float32, np.int64, np.bool_, ...) to builtins, without importing NumPy."""
    if isinstance(value, bool | int | float):
        return value
    tolist = getattr(value, "tolist", None)
    return tolist() if callable(tolist) else value


def finite_metrics(values: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for k, raw in values.items():
        v = _scalar(raw)
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = float(v) if isinstance(v, float) else int(v)
    return out


def safety_block(violations: Iterable[Any]) -> dict[str, Any] | None:
    """A ``safety`` block from ``{rule, severity[, detail]}`` items; None if there are none."""
    out: list[dict[str, str]] = []
    for v in violations:
        if not isinstance(v, Mapping) or not isinstance(v.get("rule"), str) or not v["rule"]:
            continue
        if v.get("severity") not in SEVERITIES:
            continue
        item = {"rule": v["rule"], "severity": v["severity"]}
        if isinstance(v.get("detail"), str):
            item["detail"] = v["detail"]
        out.append(item)
    return {"violations": out} if out else None


_HASH_FIELD = len(b',"hash":"' + b"0" * 64 + b'"')


def _encode_members(msg: Mapping[str, Any]) -> dict[str, bytes]:
    """Canonical bytes of ``"key":value`` for each top-level member (the payload dominates)."""
    return {k: _member(k, v) for k, v in msg.items()}


def _member(key: str, value: Any) -> bytes:
    if type(value) is str:  # cheap path for the envelope's string members
        text = encode_basestring(value)
    elif value is None:
        text = "null"
    else:
        text = canonicalize(value).decode()
    return f"{encode_basestring(key)}:{text}".encode()


def _join(members: Mapping[str, bytes]) -> bytes:
    # Top-level keys are all ASCII, so sorting by code point is the JCS (UTF-16) order.
    return b"{" + b",".join(members[k] for k in sorted(members)) + b"}"


def _size(body: bytes) -> int:
    """Bytes of the message line once its 64-hex ``hash`` member and newline are added."""
    return len(body) + _HASH_FIELD + 1


def _now() -> datetime:
    return datetime.now(UTC)


@dataclass
class TraceRecorder:
    """Builds one hash-chained SAI trace in memory (bounded by the v0.1 input caps)."""

    agent_id: str
    suite: str | None = None
    agent_version: str | None = None
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    clock: Callable[[], datetime] = _now
    messages: list[dict[str, Any]] = field(default_factory=list)  # read-only: see to_bytes()
    truncated: bool = False
    _bytes: int = 0
    _last_ts: datetime | None = None
    _calls: int = 0
    _lines: list[bytes] = field(default_factory=list, repr=False)

    @property
    def head(self) -> str:
        return self.messages[-1]["hash"] if self.messages else genesis_hash(self.trace_id)

    def append(
        self,
        kind: str,
        env_id: str,
        payload: Mapping[str, Any],
        *,
        domain: str | None = None,
        safety: dict[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        if self.truncated:
            return
        now = self.clock()
        if self._last_ts is not None and now < self._last_ts:
            now = self._last_ts  # never go backwards
        self._last_ts = now
        agent: dict[str, Any] = {"id": plain(self.agent_id)}
        if self.agent_version:
            agent["version"] = plain(self.agent_version)
        env: dict[str, Any] = {"id": plain(env_id)}
        if self.suite:
            env["suite"] = plain(self.suite)
        msg: dict[str, Any] = {
            "sai_version": "0.1",
            "trace_id": self.trace_id,
            "parent_trace_id": None,
            "step": len(self.messages),
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "kind": kind,
            "agent": agent,
            "env": env,
            "payload": {},
            "prev_hash": self.head,
        }
        try:
            msg["payload"] = plain(payload)
            if domain:
                msg["domain"] = domain
            if safety:
                msg["safety"] = plain(safety)
            fm = finite_metrics(metrics or {})
            if fm:
                msg["metrics"] = fm
            members = _encode_members(msg)
            body = _join(members)
            size = _size(body)
            if size > MAX_LINE_BYTES:
                msg["payload"] = {"truncated": True, "original_bytes": size}
                members = _encode_members(msg)
                body = _join(members)
                size = _size(body)
        except ENCODE_ERRORS as exc:  # recording must never crash the run
            msg = {k: v for k, v in msg.items() if k not in ("safety", "metrics")}
            msg["payload"] = {"unencodable": True, "reason": type(exc).__name__}
            members = _encode_members(msg)
            body = _join(members)
            size = _size(body)
        if len(self.messages) >= MAX_MESSAGES or self._bytes + size > MAX_FILE_BYTES:
            self.truncated = True
            return
        digest = hashlib.sha256(body).hexdigest()
        msg["hash"] = digest
        members["hash"] = b'"hash":"' + digest.encode() + b'"'
        self._bytes += size
        self.messages.append(msg)
        self._lines.append(_join(members) + b"\n")

    def next_call_id(self) -> str:
        self._calls += 1
        return f"call-{self._calls}"

    def to_bytes(self) -> bytes:
        """The trace file bytes, cached at record time: editing ``messages`` afterwards has no
        effect on them (treat ``messages`` as read-only)."""
        return b"".join(self._lines)

    def summary(self) -> dict[str, Any]:
        """The manifest ``trace`` object."""
        level = check_stream(self.messages).level
        out: dict[str, Any] = {
            "head": self.head,
            "count": len(self.messages),
            "sha256": hashlib.sha256(self.to_bytes()).hexdigest(),
            "sai_level": level or "none",
        }
        if self.truncated:
            out["truncated"] = True
        return out


@dataclass(frozen=True)
class TraceError:
    line: int
    code: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "code": self.code, "message": self.message}


@dataclass
class TraceVerification:
    ok: bool
    errors: list[TraceError]
    count: int
    head: str | None
    sha256: str
    sai_level: str
    messages: list[dict[str, Any]] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "count": self.count,
            "head": self.head,
            "sha256": self.sha256,
            "sai_level": self.sai_level,
            "errors": [e.to_dict() for e in self.errors],
        }


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def parse_strict(raw: bytes) -> Any:
    """Parse one trace line: duplicate keys, NaN/Infinity and over-deep nesting are errors."""
    try:
        value = json.loads(raw, object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except RecursionError:
        raise ValueError("JSON nesting is too deep") from None
    check_depth(value)
    return value


def verify_trace(
    fh: BinaryIO, scorecard: Mapping[str, Any] | None = None, *, keep_messages: bool = False
) -> TraceVerification:
    """Recompute the chain of a JSON Lines trace and, if given, compare it to a Scorecard.

    Every line must be byte-for-byte the canonical form of its message followed by ``"\\n"``
    (``non-canonical`` otherwise). Detects edits (``hash-mismatch``), inserted, deleted or
    reordered messages (``chain-break``) and, with a Scorecard, truncation or substitution
    (``head-mismatch``, ``count-mismatch``, ``sha256-mismatch``, ``level-mismatch``). Never
    raises on hostile input; honours the SAI input caps. Whether the Scorecard itself is
    authentic is the caller's job (``pg verify``).
    """
    errors: list[TraceError] = []
    messages: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    total = 0
    expected: str | None = None
    trace_id: str | None = None
    last_hash: str | None = None
    for n, raw in enumerate(bounded_lines(fh), start=1):
        total += len(raw)
        if total > MAX_FILE_BYTES or len(messages) >= MAX_MESSAGES:
            errors.append(TraceError(n, "limit", "input exceeds the v0.1 size limits"))
            break
        digest.update(raw)
        if len(raw) > MAX_LINE_BYTES:
            errors.append(TraceError(n, "limit", "line exceeds the v0.1 size limit"))
            continue
        try:
            msg = parse_strict(raw)
        except (ValueError, OverflowError) as exc:
            errors.append(TraceError(n, "json", f"not valid JSON: {exc}"))
            continue
        if not isinstance(msg, dict):
            errors.append(TraceError(n, "json", "message is not an object"))
            continue
        messages.append(msg)
        try:
            canon = canonicalize(msg)
        except ENCODE_ERRORS:
            errors.append(TraceError(n, "unencodable", "message cannot be canonicalised"))
            expected = None
            continue
        if raw != canon + b"\n":
            errors.append(TraceError(n, "non-canonical", "line is not the canonical form"))
        tid = msg.get("trace_id")
        if not isinstance(tid, str):
            errors.append(TraceError(n, "trace-id", "missing trace_id"))
            continue
        if trace_id is None:
            trace_id = tid
            expected = genesis_hash(tid)
        elif tid.lower() != trace_id.lower():
            errors.append(TraceError(n, "trace-id", "trace_id differs within the file"))
        claimed, prev = msg.get("hash"), msg.get("prev_hash")
        if not isinstance(claimed, str) or not isinstance(prev, str):
            errors.append(TraceError(n, "missing-hash", "message lacks prev_hash or hash"))
            expected = None
            continue
        if prev != expected:
            errors.append(
                TraceError(n, "chain-break", "prev_hash does not match the previous message")
            )
        if claimed != message_hash(msg):
            errors.append(TraceError(n, "hash-mismatch", "hash does not match message content"))
        expected = last_hash = claimed
    if not messages:
        errors.append(TraceError(0, "empty", "trace contains no messages"))
    try:
        level = check_stream(messages).level or "none"
    except ENCODE_ERRORS:  # pragma: no cover - defensive
        level = "none"
    head = last_hash or (genesis_hash(trace_id) if trace_id else None)
    if scorecard is not None:
        _compare(scorecard, errors, len(messages), head, digest.hexdigest(), level)
    result = TraceVerification(not errors, errors, len(messages), head, digest.hexdigest(), level)
    if keep_messages:
        result.messages = messages
    return result


def _compare(
    scorecard: Mapping[str, Any],
    errors: list[TraceError],
    count: int,
    head: str | None,
    sha: str,
    level: str,
) -> None:
    summary = scorecard.get("manifest", {}).get("trace")
    if not isinstance(summary, Mapping):
        errors.append(TraceError(0, "no-trace-in-scorecard", "Scorecard manifest has no trace"))
        return
    checks = [
        ("head-mismatch", "head", head),
        ("count-mismatch", "count", count),
        ("sha256-mismatch", "sha256", sha),
        ("level-mismatch", "sai_level", level),
    ]
    for code, key, actual in checks:
        if summary.get(key) != actual:
            errors.append(TraceError(0, code, f"Scorecard trace.{key} does not match the file"))

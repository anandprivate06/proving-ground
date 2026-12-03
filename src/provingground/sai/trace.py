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
import math
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, BinaryIO

from provingground._json import loads_bounded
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


def plain(value: Any, depth: int = 0) -> Any:
    """Convert a value to JSON data without inventing content.

    Tuples and NumPy-like values become lists/numbers, non-finite floats become their string
    name, mapping keys become strings, anything else becomes its ``str``.
    """
    if depth > MAX_DEPTH:
        return "<too deep>"
    if value is None or isinstance(value, bool | int | str):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {str(k): plain(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v, depth + 1) for v in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return plain(tolist(), depth + 1)
    return str(value)


def finite_metrics(values: Mapping[str, Any]) -> dict[str, float]:
    return {
        k: v
        for k, v in values.items()
        if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
    }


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
    messages: list[dict[str, Any]] = field(default_factory=list)
    truncated: bool = False
    _bytes: int = 0
    _last_ts: datetime | None = None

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
        agent: dict[str, Any] = {"id": self.agent_id}
        if self.agent_version:
            agent["version"] = self.agent_version
        env: dict[str, Any] = {"id": env_id}
        if self.suite:
            env["suite"] = self.suite
        msg: dict[str, Any] = {
            "sai_version": "0.1",
            "trace_id": self.trace_id,
            "parent_trace_id": None,
            "step": len(self.messages),
            "timestamp": now.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "kind": kind,
            "agent": agent,
            "env": env,
            "payload": plain(payload),
            "prev_hash": self.head,
        }
        if domain:
            msg["domain"] = domain
        if safety:
            msg["safety"] = safety
        fm = finite_metrics(metrics or {})
        if fm:
            msg["metrics"] = fm
        size = len(canonicalize({**msg, "hash": "0" * 64})) + 1
        if size > MAX_LINE_BYTES:
            msg["payload"] = {"truncated": True, "original_bytes": size}
            size = len(canonicalize({**msg, "hash": "0" * 64})) + 1
        if len(self.messages) >= MAX_MESSAGES or self._bytes + size > MAX_FILE_BYTES:
            self.truncated = True
            return
        msg["hash"] = message_hash(msg)
        self._bytes += size
        self.messages.append(msg)

    def to_bytes(self) -> bytes:
        return b"".join(canonicalize(m) + b"\n" for m in self.messages)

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "count": self.count,
            "head": self.head,
            "sha256": self.sha256,
            "sai_level": self.sai_level,
            "errors": [e.to_dict() for e in self.errors],
        }


def verify_trace(fh: BinaryIO, scorecard: Mapping[str, Any] | None = None) -> TraceVerification:
    """Recompute the chain of a JSON Lines trace and, if given, compare it to a Scorecard.

    Detects edits (``hash-mismatch``), inserted, deleted or reordered messages
    (``chain-break``) and, with a Scorecard, truncation or substitution (``head-mismatch``,
    ``count-mismatch``, ``sha256-mismatch``, ``level-mismatch``). Honours the SAI input caps.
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
        if not raw.strip():
            continue
        try:
            msg = loads_bounded(raw, max_bytes=MAX_LINE_BYTES)
        except ValueError as exc:
            errors.append(TraceError(n, "json", f"not valid JSON: {exc}"))
            continue
        if not isinstance(msg, dict):
            errors.append(TraceError(n, "json", "message is not an object"))
            continue
        messages.append(msg)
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
        try:
            computed = message_hash(msg)
        except (TypeError, ValueError):
            computed = ""
        if claimed != computed:
            errors.append(TraceError(n, "hash-mismatch", "hash does not match message content"))
        expected = last_hash = claimed
    if not messages:
        errors.append(TraceError(0, "empty", "trace contains no messages"))
    level = check_stream(messages).level or "none"
    if scorecard is not None:
        _compare(scorecard, errors, len(messages), last_hash, digest.hexdigest(), level)
    return TraceVerification(
        not errors, errors, len(messages), last_hash, digest.hexdigest(), level
    )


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

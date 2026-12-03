"""SAI v0.1 conformance checking over a stream of messages (JSON Lines).

Levels are cumulative. The rules are defined in ``docs/sai/conformance.md``; ADR-0009 leaves
the exact requirements open, so every rule here is v0.1 and may change.

Basic     every message is a valid envelope; the stream has at least one ``observation`` and one
          ``action`` or ``tool_call`` message; sai_version, trace and timestamps parse.
Standard  Basic plus, per trace: steps strictly increase, timestamps never go backwards, and
          every payload validates against its domain schema. (A safety violation is signalled
          by a non-empty ``safety.violations`` on the message where it occurs; the envelope
          schema already validates that block.)
Full      Standard plus, per trace: steps are contiguous from 0, ``action`` and ``tool_result``
          messages carry non-empty ``metrics``, every ``tool_call`` is paired with exactly one
          later ``tool_result`` via ``payload.call_id``, and ``parent_trace_id`` is constant
          within a trace and parent links between traces in the file are acyclic (a parent
          outside the file is allowed).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, BinaryIO

from provingground._json import loads_bounded
from provingground.sai.schemas import validate_message, validate_payload

LEVELS = ("basic", "standard", "full")
# v0.1 input limits (conservative; may change). Exceeding a limit is a Basic error.
MAX_LINE_BYTES = 1_048_576  # 1 MiB per message
MAX_FILE_BYTES = 67_108_864  # 64 MiB per file
MAX_MESSAGES = 100_000  # non-blank lines per file


@dataclass(frozen=True)
class ConformanceError:
    level: str  # the lowest level at which this rule applies
    line: int  # 1-based position in the stream
    code: str
    message: str
    trace_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "line": self.line,
            "code": self.code,
            "message": self.message,
            "trace_id": self.trace_id,
        }


@dataclass
class ConformanceReport:
    level: str | None  # highest level achieved, or None if not even Basic
    errors: list[ConformanceError] = field(default_factory=list)
    messages: int = 0
    traces: int = 0

    def errors_up_to(self, level: str) -> list[ConformanceError]:
        cap = LEVELS.index(level)
        return [e for e in self.errors if LEVELS.index(e.level) <= cap]

    def passes(self, level: str | None = None) -> bool:
        """True if ``level`` is met (``None``: at least Basic)."""
        if self.level is None:
            return False
        return LEVELS.index(self.level) >= LEVELS.index(level or "basic")

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "messages": self.messages,
            "traces": self.traces,
            "errors": [e.to_dict() for e in self.errors],
        }


def _parse_ts(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _basic(items: list[tuple[int, Any]], errors: list[ConformanceError]) -> list[tuple[int, Any]]:
    """Envelope checks; returns the (line, message) pairs that are valid envelopes."""
    good: list[tuple[int, Any]] = []
    kinds: set[str] = set()
    for line, msg in items:
        problems = validate_message(msg)
        trace = msg.get("trace_id") if isinstance(msg, dict) else None
        if not problems and _parse_ts(msg["timestamp"]) is None:
            problems = ["timestamp: not a valid RFC 3339 date-time"]
        if not problems and isinstance(msg["step"], float):
            problems = ["step: must be an integer, not a float"]
        for p in problems:
            errors.append(ConformanceError("basic", line, "envelope", p, trace))
        if not problems:
            good.append((line, msg))
            kinds.add(msg["kind"])
    if not items:
        errors.append(ConformanceError("basic", 0, "empty", "stream contains no messages"))
    else:
        if "observation" not in kinds:
            errors.append(
                ConformanceError("basic", 0, "missing-kind", "no 'observation' message in stream")
            )
        if not kinds & {"action", "tool_call"}:
            errors.append(
                ConformanceError(
                    "basic", 0, "missing-kind", "no 'action' or 'tool_call' message in stream"
                )
            )
    return good


def _standard(
    traces: dict[str, list[tuple[int, dict[str, Any]]]], errors: list[ConformanceError]
) -> None:
    for tid, msgs in traces.items():
        prev_step: int | None = None
        prev_ts: datetime | None = None
        for line, msg in msgs:
            if prev_step is not None and msg["step"] <= prev_step:
                errors.append(
                    ConformanceError(
                        "standard", line, "step-order", f"step {msg['step']} after {prev_step}", tid
                    )
                )
            prev_step = msg["step"]
            ts = _parse_ts(msg["timestamp"])
            if ts is not None:
                if prev_ts is not None and ts < prev_ts:
                    errors.append(
                        ConformanceError(
                            "standard", line, "timestamp-order", "timestamp goes backwards", tid
                        )
                    )
                prev_ts = ts
            for p in validate_payload(msg):
                errors.append(ConformanceError("standard", line, "payload", p, tid))


def _full(
    traces: dict[str, list[tuple[int, dict[str, Any]]]], errors: list[ConformanceError]
) -> None:
    def err(line: int, code: str, text: str, tid: str) -> None:
        errors.append(ConformanceError("full", line, code, text, tid))

    for tid, msgs in traces.items():
        steps = [m["step"] for _, m in msgs]
        if steps != list(range(len(steps))):
            err(msgs[0][0], "step-contiguous", "steps must run 0, 1, 2, ... without gaps", tid)
        open_calls: dict[str, int] = {}
        seen_calls: set[str] = set()
        for line, msg in msgs:
            kind, payload = msg["kind"], msg["payload"]
            if kind in {"action", "tool_result"} and not msg.get("metrics"):
                err(line, "metrics-missing", f"{kind} message without non-empty metrics", tid)
            if kind not in {"tool_call", "tool_result"}:
                continue
            call_id = payload.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                err(line, "call-id-missing", f"{kind} without payload.call_id", tid)
            elif kind == "tool_call":
                if call_id in seen_calls:
                    err(line, "call-id-duplicate", f"call_id {call_id!r} reused", tid)
                seen_calls.add(call_id)
                open_calls[call_id] = line
            elif open_calls.pop(call_id, None) is None:
                err(line, "result-unpaired", f"tool_result {call_id!r} has no open tool_call", tid)
        for call_id, line in open_calls.items():
            err(line, "call-unpaired", f"tool_call {call_id!r} has no tool_result", tid)
        if len({_parent(m) for _, m in msgs}) > 1:
            err(msgs[0][0], "parent-inconsistent", "parent_trace_id varies within a trace", tid)

    parents = {tid: _parent(msgs[0][1]) for tid, msgs in traces.items()}
    for tid, parent in parents.items():
        line = traces[tid][0][0]
        if parent is None:
            continue
        if parent == tid:
            err(line, "parent-cycle", "trace is its own parent", tid)
        else:
            seen = {tid}
            cur: str | None = parent
            while cur is not None and cur in parents and cur not in seen:
                seen.add(cur)
                cur = parents[cur]
            if cur == tid:  # blame only traces that are part of the cycle
                err(line, "parent-cycle", "parent linkage forms a cycle", tid)


def _parent(msg: dict[str, Any]) -> str | None:
    value = msg["parent_trace_id"]
    return value.lower() if isinstance(value, str) else None


def _achieved(errors: list[ConformanceError]) -> str | None:
    failing = {e.level for e in errors}
    achieved: str | None = None
    for lvl in LEVELS:
        if lvl in failing:
            break
        achieved = lvl
    return achieved


def _check(items: list[tuple[int, Any]], pre: list[ConformanceError]) -> ConformanceReport:
    errors = list(pre)
    good = _basic(items, errors)
    traces: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for line, msg in good:
        traces[msg["trace_id"].lower()].append((line, msg))
    # Higher levels are always evaluated so the report explains what is missing; a level counts
    # only when it and every lower level are error-free.
    _standard(traces, errors)
    _full(traces, errors)
    return ConformanceReport(
        level=_achieved(errors), errors=errors, messages=len(items), traces=len(traces)
    )


def check_stream(messages: Iterable[Any]) -> ConformanceReport:
    """Check an iterable of already-parsed messages. ``line`` is the 1-based position."""
    return _check(list(enumerate(messages, start=1)), [])


def check_jsonl(lines: Iterable[str | bytes]) -> ConformanceReport:
    """Check JSON Lines input. Blank lines are skipped; bad lines are Basic errors.

    Stops with a ``limit`` error after MAX_MESSAGES non-blank lines or MAX_FILE_BYTES in total.
    """
    items: list[tuple[int, Any]] = []
    pre: list[ConformanceError] = []
    total = 0
    for n, raw in enumerate(lines, start=1):
        total += len(raw)
        if total > MAX_FILE_BYTES or len(items) + len(pre) >= MAX_MESSAGES:
            pre.append(ConformanceError("basic", n, "limit", "input exceeds the v0.1 size limits"))
            break
        if not raw.strip():
            continue
        try:
            items.append((n, loads_bounded(raw, max_bytes=MAX_LINE_BYTES)))
        except ValueError as exc:
            pre.append(ConformanceError("basic", n, "json", f"not valid JSON: {exc}"))
    return _check(items, pre)


def bounded_lines(fh: BinaryIO) -> Iterator[bytes]:
    """Yield lines without ever buffering more than MAX_LINE_BYTES + 1 of one line.

    An over-long line is yielded truncated to MAX_LINE_BYTES + 1 bytes (so it is rejected by the
    size check) and the rest of that line is discarded unread into memory.
    """
    while True:
        line = fh.readline(MAX_LINE_BYTES + 1)
        if not line:
            return
        if len(line) > MAX_LINE_BYTES and not line.endswith(b"\n"):
            while True:
                rest = fh.readline(MAX_LINE_BYTES + 1)
                if not rest or rest.endswith(b"\n"):
                    break
        yield line


def check_file(fh: BinaryIO) -> ConformanceReport:
    """Check a binary file object of JSON Lines with bounded memory per line."""
    return check_jsonl(bounded_lines(fh))

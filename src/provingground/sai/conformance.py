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
SAI-WM    (SAI v0.2 world-model extension) Standard plus, on every ``action`` and ``tool_call``
          message: a v0.2 envelope with ``world_model.predicted_outcome`` and
          ``world_model.model_uncertainty``; a ``predicted_outcome.payload`` whose ``schema_ref``
          names a registered domain schema must validate against it. SAI-WM is a separate
          branch above Standard (it does not need Full) and is reported next to the level.

Messages are checked against the envelope schema of their ``sai_version`` (v0.1 or v0.2).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, BinaryIO

from provingground._json import loads_bounded
from provingground.sai.schemas import (
    AGENT_KINDS,
    SAI_VERSION_V02,
    domain_schema_by_id,
    validate_envelope,
    validate_payload,
)

LEVELS = ("basic", "standard", "full")
WM_LEVEL = "wm"
"""SAI-WM (world-model extension, v0.2): Standard plus the world-model rules."""
ALL_LEVELS = (*LEVELS, WM_LEVEL)
"""Every level a check can be asked for; ``wm`` is a branch above ``standard``."""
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
    wm_errors: list[ConformanceError] = field(default_factory=list)
    """SAI-WM rule violations, kept apart from ``errors`` so v0.1 reports are unchanged."""
    versions: tuple[str, ...] = ()
    """The ``sai_version`` values of the valid envelopes in the stream, sorted."""

    def errors_up_to(self, level: str) -> list[ConformanceError]:
        """Errors relevant to ``level``: those of that level and the levels it builds on."""
        if level == WM_LEVEL:
            return [*self.errors_up_to("standard"), *self.wm_errors]
        cap = LEVELS.index(level)
        return [e for e in self.errors if e.level in LEVELS and LEVELS.index(e.level) <= cap]

    @property
    def sai_wm(self) -> bool:
        """True if the stream meets SAI-WM (Standard plus the world-model rules)."""
        return self.passes("standard") and not self.wm_errors

    def passes(self, level: str | None = None) -> bool:
        """True if ``level`` is met (``None``: at least Basic; ``"wm"``: SAI-WM)."""
        if level == WM_LEVEL:
            return self.sai_wm
        if self.level is None:
            return False
        return LEVELS.index(self.level) >= LEVELS.index(level or "basic")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "level": self.level,
            "messages": self.messages,
            "traces": self.traces,
            "errors": [e.to_dict() for e in self.errors],
        }
        if self.has_v02:  # pure v0.1 streams report exactly what they did before
            out["sai_wm"] = self.sai_wm
            out["wm_errors"] = [e.to_dict() for e in self.wm_errors]
        return out

    @property
    def has_v02(self) -> bool:
        """True if the stream holds a SAI v0.2 message (then SAI-WM is reported)."""
        return "0.2" in self.versions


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
        problems = validate_envelope(msg)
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


def _world_model(
    traces: dict[str, list[tuple[int, dict[str, Any]]]], errors: list[ConformanceError]
) -> None:
    def err(line: int, code: str, text: str, tid: str) -> None:
        errors.append(ConformanceError(WM_LEVEL, line, code, text, tid))

    for tid, msgs in traces.items():
        for line, msg in msgs:
            if msg["kind"] not in AGENT_KINDS:
                continue
            if msg["sai_version"] != SAI_VERSION_V02:
                err(line, "wm-version", f"{msg['kind']} is not a SAI v0.2 message", tid)
                continue
            wm = msg.get("world_model")
            if not isinstance(wm, dict):
                err(line, "wm-missing", f"{msg['kind']} without world_model", tid)
                continue
            if "model_uncertainty" not in wm:
                err(line, "wm-uncertainty", "world_model without model_uncertainty", tid)
            outcome = wm.get("predicted_outcome")
            if not isinstance(outcome, dict):
                err(line, "wm-prediction", "world_model without predicted_outcome", tid)
                continue
            known = domain_schema_by_id(outcome["schema_ref"])
            if known is not None:
                domain, validator = known
                for e in sorted(validator.iter_errors(outcome["payload"]), key=lambda e: e.message):
                    where = "/".join(str(p) for p in e.absolute_path)
                    err(
                        line,
                        "wm-prediction-payload",
                        f"predicted_outcome.payload{'/' + where if where else ''} "
                        f"does not match domain {domain!r}: {e.message}",
                        tid,
                    )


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
    wm_errors: list[ConformanceError] = []
    _world_model(traces, wm_errors)
    return ConformanceReport(
        level=_achieved(errors),
        errors=errors,
        messages=len(items),
        traces=len(traces),
        wm_errors=wm_errors,
        versions=tuple(sorted({m["sai_version"] for _, m in good})),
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

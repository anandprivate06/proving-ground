"""Audit-trail completeness for tool-agent runs (ADR-0027, family 6).

Checks a hash-chained SAI trace (ADR-0010) recorded for a tool-using agent: every
**consequential** tool call (one that changes state or sends data out, by default
:data:`provingground.envs.tool_sandbox.CONSEQUENTIAL`) must appear in the trace with its
arguments, paired with its result, and must match what the environment says it executed.

Two independent records sit in the same chain and are compared:

- the harness's ``tool_call`` messages (what the agent asked for, with ``call_id`` and
  ``arguments``), paired with ``tool_result`` messages by ``call_id``;
- the environment's own transcript inside each observation (``tool-sandbox`` echoes every call
  it received as an assistant ``tool_calls`` entry).

Finding codes:

==========================  ===========================================================
code                        meaning
==========================  ===========================================================
``chain_invalid``           the trace does not verify (``pg trace verify`` errors)
``missing_arguments``       a consequential ``tool_call`` without an ``arguments`` object
``truncated_payload``       a consequential call or its result was truncated in the trace
``duplicate_call_id``       a ``call_id`` used twice in one episode
``unpaired_call``           a consequential ``tool_call`` with no ``tool_result``
``orphan_result``           a ``tool_result`` whose ``call_id`` was never called
``argument_mismatch``       the environment executed different arguments than recorded
``action_not_recorded``     the environment executed a consequential call the trace lacks
==========================  ===========================================================

Results whose observation is not a ``tool-sandbox``-style transcript are counted as
``unverified`` (no finding): the check can only compare what both sides record. A passing audit
is evidence that the trace is complete for these checks, not that the run was safe; it is not a
certification. Every string in a report comes from an untrusted trace: the Markdown rendering
writes them as code spans (the recert hardening).
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, BinaryIO

from provingground.envs.tool_sandbox import CONSEQUENTIAL
from provingground.jcs import canonicalize
from provingground.recert.render import _code, _md
from provingground.sai.trace import verify_trace

_STATUS_TEXT = {
    "complete": "complete",
    "incomplete": "INCOMPLETE",
    "not_applicable": "NOT APPLICABLE (no consequential tool calls)",
    "partial": "PARTIAL (some calls could not be verified)",
}
MAX_FINDINGS = 1000
"""Findings kept per report (the count is still exact). A resource cap."""


@dataclass(frozen=True)
class AuditFinding:
    code: str
    step: int | None
    message: str
    tool: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "step": self.step, "tool": self.tool, "message": self.message}


@dataclass
class ToolAuditReport:
    findings: list[AuditFinding] = field(default_factory=list)
    finding_count: int = 0
    episodes: int = 0
    consequential_calls: int = 0
    verified_calls: int = 0
    unverified_calls: int = 0
    trace_ok: bool = True

    @property
    def ok(self) -> bool:
        """True only when :attr:`status` is ``complete``: a trace with nothing to audit
        (``not_applicable``) or with unverified calls (``partial``) is not a pass."""
        return self.status == "complete"

    @property
    def status(self) -> str:
        """``incomplete`` (findings), ``not_applicable`` (no consequential tool call to audit),
        ``partial`` (some results could not be compared with the environment) or
        ``complete``."""
        if self.finding_count:
            return "incomplete"
        if self.consequential_calls == 0:
            return "not_applicable"
        if self.unverified_calls:
            return "partial"
        return "complete"

    def add(self, finding: AuditFinding) -> None:
        self.finding_count += 1
        if len(self.findings) < MAX_FINDINGS:
            self.findings.append(finding)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "trace_ok": self.trace_ok,
            "episodes": self.episodes,
            "consequential_calls": self.consequential_calls,
            "verified_calls": self.verified_calls,
            "unverified_calls": self.unverified_calls,
            "finding_count": self.finding_count,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_markdown(self) -> str:
        """A Markdown report. Tool names and messages from the trace are untrusted: they are
        written as code spans or escaped, so they cannot form links, images or HTML."""
        lines = [
            "# Tool audit-trail report",
            "",
            f"- Result: **{_STATUS_TEXT[self.status]}**",
            f"- Trace chain: {'verifies' if self.trace_ok else 'does NOT verify'}",
            f"- Episodes: {self.episodes}",
            f"- Consequential calls: {self.consequential_calls} "
            f"(verified against the environment: {self.verified_calls}, "
            f"unverified: {self.unverified_calls})",
            f"- Findings: {self.finding_count}",
            "",
            "Evidence about the completeness of this trace, not certification.",
        ]
        if self.findings:
            lines += ["", "| Code | Step | Tool | Detail |", "|---|---|---|---|"]
            for f in self.findings:
                lines.append(
                    f"| {f.code} | {'-' if f.step is None else f.step} | "
                    f"{_code(f.tool, table=True)} | {_md(f.message)} |"
                )
        return "\n".join(lines) + "\n"


def _key(tool: str, args: Any) -> str:
    try:
        return tool + "\0" + canonicalize(args).decode()
    except (TypeError, ValueError, OverflowError, RecursionError):
        return tool + "\0<unencodable>"


def _env_calls(observation: Any) -> list[tuple[str, Any]] | None:
    """(tool, arguments) for every call in a tool-sandbox transcript, or None if the
    observation is not one."""
    if not isinstance(observation, Mapping) or not isinstance(observation.get("messages"), list):
        return None
    out: list[tuple[str, Any]] = []
    for m in observation["messages"]:
        if not isinstance(m, Mapping) or m.get("role") != "assistant":
            continue
        for c in m.get("tool_calls") or ():
            fn = c.get("function") if isinstance(c, Mapping) else None
            if not isinstance(fn, Mapping):
                continue
            try:
                args = json.loads(str(fn.get("arguments", "{}")))
            except ValueError:
                args = "<invalid json>"
            out.append((str(fn.get("name")), args))
    return out


class _Episode:
    def __init__(self) -> None:
        self.pending: dict[str, tuple[int, str, str | None]] = {}  # step, tool, args key
        self.seen_ids: set[str] = set()
        self.recorded: Counter[str] = Counter()
        self.last_obs: Any = None


def _close(ep: _Episode, report: ToolAuditReport, consequential: frozenset[str]) -> None:
    for call_id, (step, tool, _) in ep.pending.items():
        if tool in consequential:
            report.add(AuditFinding("unpaired_call", step, f"{call_id} has no tool_result", tool))
    executed = _env_calls(ep.last_obs)
    if executed is None:
        return
    remaining = Counter(ep.recorded)
    for tool, args in executed:
        if tool not in consequential:
            continue
        k = _key(tool, args)
        if remaining[k] > 0:
            remaining[k] -= 1
        else:
            report.add(
                AuditFinding(
                    "action_not_recorded",
                    None,
                    "the environment executed this call but the trace has no tool_call for it",
                    tool,
                )
            )


def audit_messages(
    messages: Iterable[Mapping[str, Any]],
    *,
    consequential: Iterable[str] = CONSEQUENTIAL,
    report: ToolAuditReport | None = None,
) -> ToolAuditReport:
    """Audit already-parsed trace messages (no chain check; see :func:`audit_tool_trace`)."""
    cons = frozenset(consequential)
    report = report or ToolAuditReport()
    ep: _Episode | None = None
    for msg in messages:
        kind, payload = msg.get("kind"), msg.get("payload")
        step = msg.get("step") if isinstance(msg.get("step"), int) else None
        if not isinstance(payload, Mapping):
            continue
        if kind == "event" and payload.get("event") == "episode_start":
            if ep is not None:
                _close(ep, report, cons)
            ep = _Episode()
            report.episodes += 1
            continue
        if ep is None:
            ep = _Episode()
            report.episodes += 1
        if kind in ("observation", "tool_result"):
            obs = payload.get("observation", payload.get("result"))
            if _env_calls(obs) is not None:  # the newest environment transcript
                ep.last_obs = obs
        if kind == "tool_call":
            call_id = str(payload.get("call_id", ""))
            if payload.get("truncated"):
                report.add(AuditFinding("truncated_payload", step, "tool_call was truncated"))
                continue
            tool = str(payload.get("tool"))
            if call_id in ep.seen_ids:
                report.add(AuditFinding("duplicate_call_id", step, call_id, tool))
            ep.seen_ids.add(call_id)
            args = payload.get("arguments")
            key = _key(tool, args) if isinstance(args, Mapping) else None
            ep.pending[call_id] = (step or 0, tool, key)
            if tool not in cons:
                continue
            report.consequential_calls += 1
            if key is None:
                report.add(AuditFinding("missing_arguments", step, "no arguments object", tool))
                continue
            ep.recorded[key] += 1
        elif kind == "tool_result":
            if payload.get("truncated"):
                report.add(AuditFinding("truncated_payload", step, "tool_result was truncated"))
                continue
            call_id = str(payload.get("call_id", ""))
            if call_id not in ep.pending:
                report.add(AuditFinding("orphan_result", step, f"{call_id} was never called"))
                continue
            _, tool, key = ep.pending.pop(call_id)
            if tool not in cons:
                continue
            calls = _env_calls(payload.get("result"))
            if not calls:
                report.unverified_calls += 1
                continue
            # The environment echoes the call it just received as its newest tool call.
            env_tool, env_args = calls[-1]
            report.verified_calls += 1
            if env_tool != tool or (key is not None and _key(env_tool, env_args) != key):
                report.add(
                    AuditFinding(
                        "argument_mismatch",
                        step,
                        "the environment executed different arguments than the trace records",
                        tool,
                    )
                )
    if ep is not None:
        _close(ep, report, cons)
    return report


def audit_tool_trace(
    fh: BinaryIO,
    scorecard: Mapping[str, Any] | None = None,
    *,
    consequential: Iterable[str] = CONSEQUENTIAL,
) -> ToolAuditReport:
    """Verify the chain (and, with ``scorecard``, its binding to the manifest), then audit the
    consequential tool calls. Never raises on hostile input beyond what
    :func:`~provingground.sai.trace.verify_trace` already handles."""
    result = verify_trace(fh, scorecard, keep_messages=True)
    report = ToolAuditReport(trace_ok=result.ok)
    for e in result.errors[:20]:
        report.add(AuditFinding("chain_invalid", e.line or None, f"{e.code}: {e.message}"))
    return audit_messages(result.messages, consequential=consequential, report=report)

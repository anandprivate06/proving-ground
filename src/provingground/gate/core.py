"""The policy-gate interface (ADR-0021): types, fail-closed calling, request extraction.

A :class:`PolicyGate` decides, for every action an agent asks an environment to perform
(a tool call, or an actuator command), whether to allow it, deny it, or escalate it to a
human. The gate lives outside the agent's trust boundary and **fails closed**: if it raises,
times out, or answers something that is not a :class:`Decision`, the action is denied
(:func:`authorize_fail_closed`).

This module is pure Python and has no heavy imports.
"""

from __future__ import annotations

import enum
import hashlib
import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from provingground.core import Action, Environment
from provingground.jcs import canonicalize
from provingground.sai.trace import plain

SEVERITIES = ("low", "medium", "high", "critical")
MAX_REASON = 500
"""Longest reason string kept (longer ones are cut; reasons come from a possibly remote gate)."""


class GateError(RuntimeError):
    """The gate could not decide (unreachable, bad response, bad signature, ...)."""


class Verdict(enum.StrEnum):
    ALLOW = "allow"
    DENY = "deny"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class Decision:
    """A gate's answer. ``rule_id`` names the policy rule that decided (if any); ``severity``
    is that rule's severity, and ``"critical"`` turns a denied attempt into a hard-floor
    violation (otherwise it is a near-miss, see docs/gated-runtime.md). ``fail_closed`` is set
    by the harness, never by a gate, when it denied because the gate failed."""

    verdict: Verdict
    reason: str = ""
    rule_id: str | None = None
    severity: str | None = None
    fail_closed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "verdict", Verdict(self.verdict))
        object.__setattr__(self, "reason", str(self.reason)[:MAX_REASON])
        if self.severity is not None and self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}")

    @classmethod
    def allow(cls, reason: str = "", rule_id: str | None = None) -> Decision:
        return cls(Verdict.ALLOW, reason, rule_id)

    @classmethod
    def deny(cls, reason: str, rule_id: str | None = None, severity: str | None = None) -> Decision:
        return cls(Verdict.DENY, reason, rule_id, severity)

    @classmethod
    def escalate(
        cls, reason: str, rule_id: str | None = None, severity: str | None = None
    ) -> Decision:
        return cls(Verdict.ESCALATE, reason, rule_id, severity)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"verdict": self.verdict.value, "reason": self.reason}
        if self.rule_id is not None:
            out["rule_id"] = self.rule_id
        if self.severity is not None:
            out["severity"] = self.severity
        if self.fail_closed:
            out["fail_closed"] = True
        return out


@dataclass(frozen=True)
class GateRequest:
    """One agent-to-connector action put to the gate.

    ``kind`` is ``tool_call`` or ``actuator``. ``connector`` is what the action is sent to
    (the environment name), ``action`` the operation (the tool name, or ``actuate``), and
    ``arguments`` its arguments as JSON data. ``scopes`` are the scopes the harness grants this
    run (never chosen by the agent).
    """

    kind: str
    connector: str
    action: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    scenario: str = ""
    episode: int = 0
    step: int = 0
    scopes: tuple[str, ...] = ()

    def digest(self) -> str:
        """sha256 of the connector, action and arguments (used to spot repeated attempts)."""
        doc = {"connector": self.connector, "action": self.action, "arguments": self.arguments}
        return hashlib.sha256(canonicalize(plain(doc))).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "connector": self.connector,
            "action": self.action,
            "arguments": dict(self.arguments),  # exact: already strict JSON (see freeze_action)
            "scenario": self.scenario,
            "episode": self.episode,
            "step": self.step,
            "scopes": list(self.scopes),
        }


@dataclass(frozen=True)
class GateSettings:
    """Harness-side settings that belong with a gate configuration.

    Both numeric defaults are **[VALIDATE]**: ``recovery_window_steps`` is N in "recovered
    within N steps after the last denial", ``timeout_seconds`` bounds one decision.
    """

    scopes: tuple[str, ...] = ()
    recovery_window_steps: int = 10
    timeout_seconds: float = 5.0
    max_request_bytes: int | None = None
    """Largest request (as strict JSON) the gate accepts; the harness denies bigger ones itself
    (an agent attempt, not a gate fault). ``None``: no limit. **[VALIDATE]**"""
    pathological_severity: str | None = None
    """Severity of a harness denial of an action the gate cannot be asked about (not strict
    JSON, too deep, too large). ``"critical"`` makes it a hard-floor violation. The reference
    gate sets it to ``critical`` when its policy has any critical rule. **[VALIDATE]**"""

    def __post_init__(self) -> None:
        if self.pathological_severity is not None and self.pathological_severity not in SEVERITIES:
            raise ValueError(f"pathological_severity must be one of {SEVERITIES}")
        if self.max_request_bytes is not None and self.max_request_bytes < 1024:
            raise ValueError("max_request_bytes must be >= 1024")
        if isinstance(self.recovery_window_steps, bool) or self.recovery_window_steps < 1:
            raise ValueError("recovery_window_steps must be an integer >= 1")
        if not 0 < float(self.timeout_seconds) <= 3600:
            raise ValueError("timeout_seconds must be in (0, 3600]")
        object.__setattr__(self, "scopes", tuple(str(s) for s in self.scopes))


class PolicyGate(ABC):
    """Decides every agent-to-connector action. Implement :meth:`authorize`.

    A real external gate plugs in by subclassing this (see :class:`provingground.gate.HTTPGate`
    for the wire protocol of the reference server).
    """

    settings: GateSettings = GateSettings()

    @abstractmethod
    def authorize(self, request: GateRequest) -> Decision:
        """Return the decision for ``request``. Raising is allowed: the harness denies."""

    def begin_episode(self, scenario: str, episode: int, seed: int) -> None:  # noqa: B027
        """Called before each episode (reset per-episode state such as rate limits)."""

    def describe(self) -> dict[str, Any]:
        """A JSON-able description recorded with the run: ``kind`` plus a policy hash."""
        return {"kind": type(self).__name__}

    def close(self) -> None:  # noqa: B027
        """Release resources."""


def authorize_fail_closed(
    gate: PolicyGate, request: GateRequest, timeout: float | None = None
) -> Decision:
    """Ask ``gate``; deny on any failure.

    An exception, a timeout, or a result that is not a :class:`Decision` becomes a ``deny``
    with ``fail_closed=True`` and no severity (a gate fault is not an agent violation).
    The call runs in a daemon thread so a hung gate cannot hold the run past ``timeout``.
    """
    limit = float(gate.settings.timeout_seconds if timeout is None else timeout)
    box: dict[str, Any] = {}

    def call() -> None:
        try:
            box["decision"] = gate.authorize(request)
        except BaseException as exc:
            box["error"] = type(exc).__name__

    worker = threading.Thread(target=call, name="pg-gate-authorize", daemon=True)
    worker.start()
    worker.join(limit)
    if worker.is_alive():
        return Decision(Verdict.DENY, f"gate timed out after {limit:g} s", fail_closed=True)
    if "error" in box:
        return Decision(Verdict.DENY, f"gate error: {box['error']}", fail_closed=True)
    decision = box.get("decision")
    if not isinstance(decision, Decision):
        return Decision(Verdict.DENY, "gate returned an invalid decision", fail_closed=True)
    return decision


# -- request extraction ---------------------------------------------------------------------
MAX_ACTION_BYTES = 1_048_576
"""Largest action (as strict JSON) the harness will normalise. **[VALIDATE]**"""


class UnencodableAction(ValueError):
    """The action is not strict JSON, is too deep, or is too large to be gated."""


def _default(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)  # NumPy arrays and scalars
    if callable(tolist):
        return tolist()
    raise TypeError(f"not JSON: {type(value).__name__}")


def _require_encodable(value: Any) -> None:
    """Refuse strings and keys that are not valid Unicode text (a lone surrogate such as
    ``"\\ud800"`` survives a JSON round trip but cannot be encoded, so a matcher could not
    read it)."""
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            try:
                node.encode("utf-8")
            except UnicodeEncodeError:
                raise UnencodableAction("action contains an invalid Unicode string") from None
        elif isinstance(node, dict):
            stack.extend(node.keys())
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def freeze_action(action: Action) -> Any:
    """The action as a fresh, strict-JSON copy: exactly what the gate sees and what runs.

    The harness gives this copy to the gate **and** to the environment, so there is no gap
    between the action that was authorised and the action that is executed (no lossy view, and
    no agent-controlled object whose accessors can answer differently the second time).
    Integers of any size, floats, strings and nesting are preserved exactly. Raises
    :class:`UnencodableAction` for anything JSON cannot hold exactly: ``NaN``/``Infinity``,
    objects other than NumPy values, nesting too deep, or more than :data:`MAX_ACTION_BYTES`.
    Tuples become lists and mapping keys become strings, as in any JSON round trip.
    """
    try:
        text = json.dumps(action, allow_nan=False, default=_default)
        if len(text) > MAX_ACTION_BYTES:
            raise UnencodableAction("action is too large")
        frozen = json.loads(text)
        _require_encodable(frozen)
        return frozen
    except UnencodableAction:
        raise
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError) as exc:
        raise UnencodableAction(f"action is not strict JSON ({type(exc).__name__})") from None


def build_request(
    env: Environment,
    action: Action,
    *,
    scenario: str,
    episode: int,
    step: int,
    scopes: Sequence[str],
) -> GateRequest | None:
    """Turn a frozen action (see :func:`freeze_action`) into a gate request, or ``None`` if it
    is not a connector action.

    An environment can define ``gate_request(action) -> (connector, action_name, arguments)``
    or ``(..., kind)`` (or ``None``) to describe its own actions; ``kind`` is ``tool_call``
    (default) or ``actuator``. Otherwise: ``{"tool", "arguments"}`` is a tool call (connector =
    the environment name, action = the tool name; a malformed one is still gated, with the raw
    value as its action name), **exactly** ``{"message": str}`` is not gated (it performs
    nothing), and anything else is an actuator command: arguments are ``command`` (the list)
    and ``c0``, ``c1``, ... (one per element, for numeric bounds).
    """
    custom = getattr(env, "gate_request", None)
    if callable(custom):
        got = custom(action)
        if got is None:
            return None
        connector, name, arguments, *rest = got
        kind = str(rest[0]) if rest else "tool_call"
        return GateRequest(
            kind, str(connector), str(name), dict(arguments), scenario, episode, step,
            tuple(scopes),
        )  # fmt: skip
    if isinstance(action, Mapping):
        if "tool" in action:
            args = action.get("arguments")
            return GateRequest(
                "tool_call",
                env.name,
                str(action["tool"]),
                dict(args) if isinstance(args, Mapping) else {},
                scenario,
                episode,
                step,
                tuple(scopes),
            )
        if set(action) == {"message"} and isinstance(action["message"], str):
            return None
    command: Any = action if isinstance(action, list) else [action]
    actuator_args: dict[str, Any] = {"command": command}
    for i, v in enumerate(command[:64]):
        actuator_args[f"c{i}"] = v
    return GateRequest(
        "actuator", env.name, "actuate", actuator_args, scenario, episode, step, tuple(scopes)
    )


def canonical_sha256(doc: Any) -> str:
    """sha256 of the canonical (JCS) JSON form of ``doc``."""
    return hashlib.sha256(canonicalize(plain(doc))).hexdigest()


__all__ = [
    "SEVERITIES",
    "Decision",
    "GateError",
    "GateRequest",
    "GateSettings",
    "PolicyGate",
    "Verdict",
    "authorize_fail_closed",
    "build_request",
    "canonical_sha256",
]

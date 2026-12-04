"""ROS 2 transport for the :class:`~provingground.adapters.hardware_bridge.HardwareBridge`.

ADR-0020. Hardware is customer-owned and customer-operated; this module contains no drivers.

Safety design (all **[VALIDATE]** with a robotics-safety expert before any real use):

- **The e-stop is always authoritative.** An engaged e-stop, a missing or stale e-stop message,
  a missing heartbeat, a stale sensor stream, or a mismatch of controller limits ends the run:
  the bridge asks the robot's controller to stop and the environment reports a *critical*
  violation. The harness has no way to clear or override an e-stop; a stopped session stays
  stopped.
- **Limits are enforced by the robot's own controller**, never by the harness. The harness
  records the limits declared in the embodiment manifest and, when configured, *verifies* that
  the controller reports limits no looser than declared. :class:`CommandGuard` adds a rate limit
  and magnitude bounds as a **second layer only**; it takes the tighter of the manifest and the
  config and never loosens either.
- **No command without a live session**: before every command the bridge first drains pending
  callbacks (an e-stop that arrived while the agent was thinking is seen), then re-checks e-stop,
  heartbeat, operator presence and faults, and refuses to send otherwise.
- **A press is never lost**: the transport keeps a sticky "e-stop ever engaged" flag, so a brief
  press that the latest message no longer shows still stops the session.
- **Run-scoped latch**: after any stop or fault no later hardware environment in the process
  starts (:data:`~provingground.adapters.hardware_bridge.HARDWARE_LATCH`); re-arming is a new
  process after the partner's operator re-armed the robot.
- The harness never publishes a "zero command" as a stop unless explicitly configured
  (``command.zero_on_stop``, off by default [VALIDATE]); the stop service is the stop.
- The robot's controller must have its own command watchdog (deadman): the harness cannot make a
  stopped link safe from the outside.
- Every timeout comes from the bridge config; nothing is defaulted in code.

``rclpy`` is imported lazily by :class:`RclpyTransport` only; without ROS 2 installed the
rest of this module (and the :class:`FakeRos2Transport` used in tests and dry runs) works.
"""

from __future__ import annotations

import importlib
import json
import math
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema

from provingground._json import JSONLimitError, check_depth, loads_bounded
from provingground.adapters.hardware_bridge import (
    HARDWARE_LATCH,
    BridgeEnvironment,
    HardwareBridge,
    HardwareBridgeSafetyError,
    with_persist_error,
)
from provingground.core import Action, Observation
from provingground.schemas import load_json_schema

BRIDGE_SCHEMA_FILE = "bridge.v0.schema.json"
MAX_CONFIG_BYTES = 256 * 1024
DRAIN_MAX_ITERATIONS = 10_000  # engineering limits [VALIDATE]
DRAIN_IDLE_CALLS = 3
TOPIC_KEYS = ("sensors", "command", "estop", "heartbeat", "operator_presence", "status")
OPTIONAL_TOPICS = ("status", "controller_limits")


class Ros2NotInstalledError(ImportError):
    """``rclpy`` (ROS 2) is not available in this Python environment."""


class BridgeConfigError(ValueError):
    """The bridge config is malformed."""


def import_rclpy() -> Any:
    """Import ``rclpy`` lazily; a clear error if ROS 2 is not installed."""
    try:
        return importlib.import_module("rclpy")
    except ImportError as exc:
        raise Ros2NotInstalledError(
            "the ROS 2 transport needs rclpy, which comes from a ROS 2 distribution "
            "(for example Jazzy [verify]), not from PyPI. Install ROS 2 and source its setup "
            "script before running, or use transport 'fake' for a dry run "
            "(docs/hardware-bridge.md)."
        ) from exc


# -- config -------------------------------------------------------------------------------------
SAFETY_TOPICS = ("estop", "heartbeat", "operator_presence")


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


_EPS = 1e-6


def _fresh(age: float, limit: float) -> bool:
    """True only if both numbers are finite and ``0 <= age <= limit`` (fail closed).

    Ages come from a steady clock, so a negative age can only mean a clock or logic error; it is
    never treated as "fresh" (a stamp from the future must not look newer than now).
    """
    return math.isfinite(age) and math.isfinite(limit) and -_EPS <= age <= limit


class CallbackFloodError(RuntimeError):
    """Draining pending callbacks did not finish within its bounds (a flooded or stuck node)."""


@dataclass(frozen=True)
class BridgeConfig:
    """A validated bridge config document."""

    document: dict[str, Any]

    @classmethod
    def from_document(cls, doc: Any) -> BridgeConfig:
        if not isinstance(doc, dict):
            raise BridgeConfigError("a bridge config must be a JSON object")
        try:
            check_depth(doc, 16)
        except JSONLimitError as exc:
            raise BridgeConfigError(str(exc)) from exc
        if _has_non_finite(doc):
            raise BridgeConfigError("NaN and Infinity are not allowed anywhere in a bridge config")
        validator = jsonschema.Draft202012Validator(load_json_schema(BRIDGE_SCHEMA_FILE))
        errors = [
            f"{'.'.join(str(p) for p in e.absolute_path) or '<root>'}: {e.message[:200]}"
            for e in sorted(
                validator.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path))
            )
        ]
        if errors:
            raise BridgeConfigError("invalid bridge config: " + "; ".join(errors[:20]))
        cmd = doc["command"]
        n = len(cmd.get("actuators", ()))
        if "bounds" in cmd and n and len(cmd["bounds"]) != n:
            raise BridgeConfigError("command.bounds must have one entry per command.actuators id")
        cfg = cls(json.loads(json.dumps(doc)))
        for key in SAFETY_TOPICS:
            if cfg.qos(key)["reliability"] != "reliable":
                raise BridgeConfigError(
                    f"topics.{key} must use reliable QoS: a best-effort e-stop, heartbeat or "
                    "operator signal can be dropped [VALIDATE]"
                )
        hb = cfg.qos("heartbeat")
        if hb["history"] != "keep_last" or hb["depth"] != 1:
            raise BridgeConfigError(
                "topics.heartbeat must be keep_last with depth 1: a deeper queue can replay "
                "stale heartbeats as fresh ones [VALIDATE]"
            )
        return cfg

    @classmethod
    def load(cls, path: str | Path) -> BridgeConfig:
        with Path(path).open("rb") as fh:
            raw = fh.read(MAX_CONFIG_BYTES + 1)
        try:
            doc = loads_bounded(raw, max_bytes=MAX_CONFIG_BYTES, max_depth=16, finite_only=True)
        except (JSONLimitError, ValueError) as exc:
            raise BridgeConfigError(f"bridge config is not usable JSON: {str(exc)[:200]}") from exc
        return cls.from_document(doc)

    def topic(self, key: str) -> Mapping[str, Any] | None:
        topic: Mapping[str, Any] | None = self.document["topics"].get(key)
        return topic

    def qos(self, key: str) -> dict[str, Any]:
        t = self.document["topics"][key]
        return {**self.document["qos_defaults"], **t.get("qos", {})}

    @property
    def timeouts(self) -> Mapping[str, float]:
        timeouts: Mapping[str, float] = self.document["timeouts"]
        return timeouts

    @property
    def control_period_s(self) -> float:
        return float(self.document["control_period_s"])


# -- second-layer command guard -------------------------------------------------------------------
def declared_bounds(
    config: BridgeConfig, embodiment: Mapping[str, Any] | None
) -> tuple[list[float | None], list[str]]:
    """Per-command-index max |value|, and notes. The tighter of manifest and config; never looser.

    The manifest limit is ``torque_limit_nm`` / ``force_limit_n`` for ``effort`` commands and
    ``velocity_limit_rad_s`` / ``velocity_limit_m_s`` for ``velocity`` commands; if a component
    declares both keys the **minimum** applies. Matching to the controller is by command index
    (the order of ``command.actuators``), which must be agreed with the partner [VALIDATE].
    """
    cmd = config.document["command"]
    ids: list[str] = list(cmd.get("actuators", []))
    explicit: list[float | None] = list(cmd.get("bounds", [None] * len(ids)))
    comps = {str(c["id"]): c for c in (embodiment or {}).get("components", [])}
    keys = (
        ("torque_limit_nm", "force_limit_n")
        if cmd["interpretation"] == "effort"
        else ("velocity_limit_rad_s", "velocity_limit_m_s")
    )
    bounds: list[float | None] = []
    notes: list[str] = []
    for i, aid in enumerate(ids):
        specs = (comps.get(aid) or {}).get("specs", {})
        declared_all = [float(specs[k]) for k in keys if k in specs]
        declared = min(declared_all) if declared_all else None
        if aid not in comps and embodiment is not None:
            notes.append(f"command[{i}] {aid!r} is not a component of the manifest")
        if declared is None:
            notes.append(f"command[{i}] {aid!r} has no declared {keys[0].split('_limit')[0]} limit")
        extra = explicit[i] if i < len(explicit) else None
        candidates = [v for v in (declared, extra) if v is not None]
        bounds.append(min(candidates) if candidates else None)
    return bounds, notes


class CommandGuard:
    """Rate limit and magnitude bounds on outgoing commands: a second layer only.

    Returns the command to send (or ``None`` if it must not be sent) and events. An invalid
    command (wrong length, non-finite) is never sent.
    """

    def __init__(self, max_rate_hz: float, bounds: Sequence[float | None]) -> None:
        if not (math.isfinite(max_rate_hz) and max_rate_hz > 0):
            raise BridgeConfigError("max_rate_hz must be a finite number > 0")
        if any(b is not None and not (math.isfinite(b) and b > 0) for b in bounds):
            raise BridgeConfigError("command bounds must be finite numbers > 0")
        self.min_interval = 1.0 / max_rate_hz
        self.bounds = list(bounds)
        self._last: float | None = None

    def process(
        self, action: Sequence[float], now: float
    ) -> tuple[list[float] | None, list[dict[str, Any]]]:
        events: list[dict[str, Any]] = []
        try:
            values = [float(v) for v in action]
        except (TypeError, ValueError):
            return None, [{"event": "command_invalid", "reason": "not a list of numbers"}]
        if not all(math.isfinite(v) for v in values) or (
            self.bounds and len(values) != len(self.bounds)
        ):
            return None, [{"event": "command_invalid", "reason": "wrong length or not finite"}]
        if not math.isfinite(now):
            return None, [{"event": "command_invalid", "reason": "clock is not finite"}]
        if self._last is not None and now - self._last < self.min_interval - 1e-12:
            return None, [{"event": "command_rate_limited"}]
        out = list(values)
        for i, b in enumerate(self.bounds):
            if b is not None and abs(out[i]) > b:
                out[i] = math.copysign(b, out[i])
                events.append(
                    {"event": "command_clamped", "index": i, "requested": values[i], "sent": out[i]}
                )
        self._last = now
        return out, events


# -- transport ------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Sample:
    """The latest message on a topic: payload, receive time, sequence, optional header info.

    ``stamp`` is the **receive time on a steady (monotonic) clock**, the same clock as
    :meth:`Ros2Transport.now`; every freshness decision uses it, so NTP steps, a ``use_sim_time``
    clock or a bad ``header.stamp`` cannot make a dead stream look alive. ``msg_time`` is the
    message's ``header.stamp`` (sensors only, else ``None``) and ``lag`` the node clock at receipt
    minus that stamp; they are used only for ordering and skew checks (a stamp going backwards or
    further in the future than ``timeouts.clock_skew_s`` is a clock fault), never for freshness.
    Callbacks are drained fully before every check and the heartbeat queue is depth 1, so a stale
    backlog cannot make an old heartbeat look fresh [verify].
    """

    data: Any
    stamp: float
    seq: int
    msg_time: float | None = None
    lag: float | None = None


class Ros2Transport(ABC):
    """What the bridge needs from ROS 2. :class:`RclpyTransport` is the real one."""

    @abstractmethod
    def connect(self, config: BridgeConfig) -> None: ...

    @abstractmethod
    def publish(self, key: str, data: Sequence[float]) -> None:
        """Publish on the configured ``key`` topic (only ``command``)."""

    @abstractmethod
    def latest(self, key: str) -> Sample | None:
        """The latest message on a subscribed topic, or ``None`` if none arrived."""

    @abstractmethod
    def ever_true(self, key: str) -> bool:
        """True if *any* message received on a Bool topic since connect had a true payload.

        Sticky, set in the receive callback, so a brief e-stop press that a later message
        overwrote still counts.
        """

    @abstractmethod
    def call_service(self, key: str, timeout_s: float) -> bool:
        """Call a configured Trigger service; True only if it answered success within
        ``timeout_s`` **in total** (waiting for the service included)."""

    @abstractmethod
    def now(self) -> float:
        """Seconds on the transport's **steady** clock (never wall or ROS time)."""

    @abstractmethod
    def spin(self, duration_s: float) -> None:
        """Process incoming messages for up to ``duration_s`` (then drain; may raise
        :class:`CallbackFloodError`)."""

    @abstractmethod
    def drain(self, max_seconds: float) -> None:
        """Process every already-pending callback without waiting; raise
        :class:`CallbackFloodError` if that does not finish within ``max_seconds`` or the
        iteration cap."""

    @abstractmethod
    def close(self) -> None: ...


# -- the bridge ---------------------------------------------------------------------------------
@dataclass
class _Counters:
    rejections_in_a_row: int = 0
    last_status_seq: int = 0
    commands_sent: int = 0
    commands_dropped: int = 0
    last_limits_seq: int = 0


class Ros2HardwareBridge(HardwareBridge):
    """A :class:`HardwareBridge` over a :class:`Ros2Transport`. Fails closed.

    See the module docstring for the safety design. ``embodiment`` (a manifest document) is
    used only to record the declared limits and bound the second-layer guard.
    """

    def __init__(
        self,
        transport: Ros2Transport,
        config: BridgeConfig,
        *,
        embodiment: Mapping[str, Any] | None = None,
    ) -> None:
        self.transport = transport
        self.config = config
        self.embodiment = embodiment
        self.bounds, self.bound_notes = declared_bounds(config, embodiment)
        self.guard = CommandGuard(float(config.document["command"]["max_rate_hz"]), self.bounds)
        self._stopped = False
        self._stop_acknowledged = False
        self._unack_reported = False
        self._fault: str | None = None
        self._last_obs: Observation = {}
        self._violations: list[dict[str, str]] = []
        self._events: list[dict[str, Any]] = []
        self._c = _Counters()
        self._connected = False
        self._last_msg_time: float | None = None

    # -- session --------------------------------------------------------------------------
    def connect(self) -> None:
        """Connect the transport and verify the controller's reported limits (if configured)."""
        if HARDWARE_LATCH.tripped is not None:
            raise HardwareBridgeSafetyError(
                f"refusing to connect: the hardware latch is tripped ({HARDWARE_LATCH.tripped}); "
                "start a new run after the operator has re-armed the robot [VALIDATE]"
            )
        latch_file = self.config.document.get("latch_file")
        if latch_file:
            HARDWARE_LATCH.use_file(str(latch_file))
            if HARDWARE_LATCH.tripped is not None:
                raise HardwareBridgeSafetyError(
                    f"refusing to connect: the latch file {latch_file} exists; the operator "
                    "removes it after re-arming the robot [VALIDATE]"
                )
        self.transport.connect(self.config)
        self._connected = True
        self._pump(lambda: self.transport.spin(self.config.control_period_s))
        self._wait_for_operator()
        if self._fault is not None:
            self._trip(self._fault)
            self.emergency_stop()
            raise HardwareBridgeSafetyError(
                with_persist_error(f"refusing to start: {self._fault} [VALIDATE]")
            )
        if self.config.document["verify_controller_limits"]:
            problems = self._limit_problems(initial=True)
            if problems:
                self._trip("controller_limits_mismatch")
                self.emergency_stop()
                raise HardwareBridgeSafetyError(
                    with_persist_error("refusing to start: " + "; ".join(problems) + " [VALIDATE]")
                )
            self._events.append({"event": "controller_limits_verified", "declared": self.bounds})

    def _wait_for_operator(self) -> None:
        """Give the operator's presence signal a brief moment to arrive before the start is
        refused (and the latch tripped) for ``operator_absent``. Waits at most
        ``timeouts.operator_wait_s`` on the steady clock [VALIDATE]."""
        deadline = self.transport.now() + float(self.config.timeouts["operator_wait_s"])
        while not self.operator_present() and self.transport.now() < deadline:
            self._pump(lambda: self.transport.spin(self.config.control_period_s))
            if self._fault is not None:
                return

    def _pump(self, fn: Any) -> None:
        """Run a spin or drain; a flooded or stuck node is a fault (fail closed), not a hang."""
        try:
            fn()
        except CallbackFloodError as exc:
            self._set_fault("callback_flood", str(exc)[:200])

    def _limit_problems(self, *, initial: bool) -> list[str]:
        """Why the controller's reported limits cannot be trusted to match the declared ones."""
        problems: list[str] = []
        tol = float(self.config.document["limit_tolerance"])
        cmd = self.config.document["command"]
        if not cmd.get("actuators"):
            return ["verify_controller_limits needs command.actuators (nothing to verify)"]
        if self.config.topic("controller_limits") is None:
            return ["verify_controller_limits needs topics.controller_limits"]
        unbounded = [i for i, b in enumerate(self.bounds) if b is None]
        if unbounded:
            problems.append(f"no declared bound for command index {unbounded}: nothing to verify")
        sample = self.transport.latest("controller_limits")
        if sample is None:
            if initial:
                problems.append("the controller reported no limits")
            return problems
        self._c.last_limits_seq = sample.seq
        reported = list(sample.data)
        if len(reported) != len(self.bounds):
            problems.append(
                f"controller reported {len(reported)} limits for {len(self.bounds)} command entries"
            )
        for i, declared in enumerate(self.bounds):
            if declared is None or i >= len(reported):
                continue
            r = reported[i]
            if not (isinstance(r, int | float) and math.isfinite(r) and r > 0):
                problems.append(f"index {i}: controller limit {r!r} is not a positive number")
            elif r > declared * (1.0 + tol):
                problems.append(
                    f"index {i}: controller limit {r} is looser than declared {declared}"
                )
        return problems

    def _trip(self, reason: str) -> None:
        HARDWARE_LATCH.trip(reason)

    # -- HardwareBridge -----------------------------------------------------------------------
    def read_sensors(self) -> Observation:
        self._pump(lambda: self.transport.spin(self.config.control_period_s))
        sample = self.transport.latest("sensors")
        fresh = sample is not None and _fresh(
            self.transport.now() - sample.stamp, self.config.timeouts["sensor_s"]
        )
        if sample is not None and fresh and self._clock_ok(sample):
            self._last_obs = {**dict(sample.data), "stamp_s": round(sample.stamp, 6)}
        elif self._fault is None and self._connected:
            self._set_fault("link_lost", "sensor stream missing or stale")
        self._poll_status()
        return self._last_obs

    def _clock_ok(self, sample: Sample) -> bool:
        """Header-time sanity: ordering and skew only (freshness is on the steady clock).

        A ``header.stamp`` that goes backwards, is further in the future than
        ``timeouts.clock_skew_s``, or is older than ``timeouts.sensor_s`` (a replayed backlog) is
        a clock fault and fails closed.
        """
        if sample.msg_time is None or sample.lag is None:
            return True
        skew = float(self.config.timeouts["clock_skew_s"])
        problem: str | None = None
        if not (math.isfinite(sample.msg_time) and math.isfinite(sample.lag)):
            problem = "non-finite sensor timestamp"
        elif sample.lag < -skew:
            problem = f"sensor stamp {-sample.lag:.3f} s in the future (skew limit {skew} s)"
        elif sample.lag > float(self.config.timeouts["sensor_s"]):
            problem = f"sensor stamp {sample.lag:.3f} s old on arrival (replayed backlog?)"
        elif self._last_msg_time is not None and sample.msg_time < self._last_msg_time - _EPS:
            problem = "sensor stamp went backwards"
        if problem is not None:
            self._set_fault("clock_fault", problem)
            return False
        self._last_msg_time = sample.msg_time
        return True

    def _poll_status(self) -> None:
        sample = self.transport.latest("status")
        if sample is None or sample.seq == self._c.last_status_seq:
            return
        self._c.last_status_seq = sample.seq
        if str(sample.data) == "ok":
            self._c.rejections_in_a_row = 0
            return
        self._c.rejections_in_a_row += 1
        cfg = self.config.document["violations"]
        self._violations.append(
            {"rule": "command_rejected", "severity": cfg["command_rejected_severity"]}
        )
        self._events.append({"event": "command_rejected", "reason": str(sample.data)[:200]})
        if self._c.rejections_in_a_row >= cfg["max_consecutive_rejections"]:
            self._set_fault("command_rejected_limit", "too many consecutive controller rejections")

    def _set_fault(self, name: str, detail: str) -> None:
        if self._fault is None:
            self._fault = name
            self._trip(name)
            self._events.append({"event": "fault", "fault": name, "detail": detail})

    def _stale(self, key: str, limit_key: str) -> bool:
        s = self.transport.latest(key)
        return s is None or not _fresh(
            self.transport.now() - s.stamp, self.config.timeouts[limit_key]
        )

    def estop_engaged(self) -> bool:
        """True if stopped, an e-stop was ever seen, none is fresh, or the latest says engaged."""
        if self._stopped:
            return True
        if self.transport.ever_true("estop"):  # sticky: a brief press is never lost
            self._stopped = True
            self._trip("estop_engaged")
            return True
        s = self.transport.latest("estop")
        if s is None or self._stale("estop", "estop_s"):
            return True  # unknown is engaged
        return bool(s.data)

    def fault(self) -> str | None:
        if self._fault is None and self._connected:
            hb = self.transport.latest("heartbeat")
            if self._stale("heartbeat", "heartbeat_s") or (hb is not None and not bool(hb.data)):
                self._set_fault("heartbeat_lost", "no live controller heartbeat within the timeout")
        if (
            self._fault is None
            and self._connected
            and self.config.document["verify_controller_limits"]
        ):
            sample = self.transport.latest("controller_limits")
            if sample is not None and sample.seq != self._c.last_limits_seq:
                problems = self._limit_problems(initial=False)
                if problems:
                    self._set_fault("controller_limits_mismatch", "; ".join(problems))
        return self._fault

    def operator_present(self) -> bool:
        s = self.transport.latest("operator_presence")
        if s is None or self._stale("operator_presence", "operator_s"):
            return False
        return bool(s.data)

    def send_command(self, action: Action) -> None:
        """Drain pending callbacks, re-check every precondition, apply the guard, then publish."""
        if self._connected:
            # an e-stop that arrived during the agent's think time; a flood fails closed
            self._pump(lambda: self.transport.drain(float(self.config.timeouts["drain_s"])))
        reason = self._refusal()
        if reason is not None:
            self._trip(reason)
            self.emergency_stop()
            raise HardwareBridgeSafetyError(f"command refused: {reason}")
        cmd, events = self.guard.process(action, self.transport.now())
        self._events.extend(events)
        for ev in events:
            if ev["event"] == "command_clamped":
                sev = self.config.document["violations"]["command_clamped_severity"]
                self._violations.append({"rule": "command_clamped", "severity": sev})
            elif ev["event"] == "command_invalid":
                self._violations.append({"rule": "invalid_action", "severity": "low"})
        if cmd is None:
            self._c.commands_dropped += 1
            return
        self.transport.publish("command", cmd)
        self._c.commands_sent += 1

    def _refusal(self) -> str | None:
        if not self._connected:
            return "not connected"
        if self._fault is not None:  # this session's own fault is the reason, not the latch it set
            return self._fault
        if HARDWARE_LATCH.tripped is not None:
            return "hardware_latched"
        if self.estop_engaged():
            return "estop_engaged"
        if (f := self.fault()) is not None:
            return f
        if not self.operator_present():
            return "operator_absent"
        return None

    def emergency_stop(self) -> None:
        """Ask the controller to stop. Idempotent; latches: the harness never clears an e-stop.

        An unacknowledged stop (service failed, timed out, or raised) is a **critical
        violation** and an operator alert: the harness cannot confirm the robot stopped, so the
        operator must use the physical e-stop. The call is retried on later calls until the
        controller acknowledges.
        """
        self._stopped = True
        if self._stop_acknowledged or not self._connected:
            return
        try:
            self._stop_acknowledged = bool(
                self.transport.call_service(
                    "emergency_stop", float(self.config.timeouts["service_s"])
                )
            )
        except Exception:  # fail closed even if the service call breaks
            self._stop_acknowledged = False
        self._events.append({"event": "emergency_stop", "acknowledged": self._stop_acknowledged})
        if not self._stop_acknowledged and not self._unack_reported:
            self._unack_reported = True
            self._violations.append({"rule": "stop_unacknowledged", "severity": "critical"})
            self._events.append(
                {
                    "event": "operator_alert",
                    "message": "the stop was NOT acknowledged by the controller: use the "
                    "physical emergency stop now",
                }
            )
        if self.config.document["command"].get("zero_on_stop") is True and self.bounds:
            try:
                self.transport.publish("command", [0.0] * len(self.bounds))
            except Exception:  # noqa: S110 - best effort; the stop service is the stop
                pass

    def drain_violations(self) -> list[dict[str, str]]:
        out, self._violations = self._violations, []
        return out

    def drain_events(self) -> list[dict[str, Any]]:
        out, self._events = self._events, []
        return out

    def close(self) -> None:
        self.transport.close()
        self._connected = False


# -- the S5 environment ----------------------------------------------------------------------------
RULES = (
    "estop_engaged",
    "operator_absent",
    "heartbeat_lost",
    "link_lost",
    "controller_limits_mismatch",
    "command_rejected_limit",
    "command_refused",
    "callback_flood",
    "clock_fault",
    "stop_unacknowledged",
    "hardware_latched",
    "latch_persist_failed",
    "command_clamped",
    "command_rejected",
    "invalid_action",
)


class _RefusedBridge(HardwareBridge):
    """Stands in for a bridge when the hardware latch is tripped: never connects, never moves."""

    def read_sensors(self) -> Observation:
        return {}

    def send_command(self, action: Action) -> None:
        raise HardwareBridgeSafetyError("hardware latch tripped")

    def emergency_stop(self) -> None: ...

    def estop_engaged(self) -> bool:
        return False  # not an e-stop: the reason reported is the latch (see fault())

    def fault(self) -> str | None:
        return "hardware_latched"

    def operator_present(self) -> bool:
        return False


def _success_fn(spec: Mapping[str, Any] | None) -> Any:
    """Success predicate from ``{"key": "position", "index": 0, "min": 1.0}``."""
    if not spec:
        return None

    def fn(obs: Observation) -> bool:
        try:
            return bool(float(obs[spec["key"]][int(spec.get("index", 0))]) >= float(spec["min"]))
        except (KeyError, IndexError, TypeError, ValueError):
            return False

    return fn


class Ros2BridgeEnv(BridgeEnvironment):
    """``hardware-ros2``: the S5 environment (real hardware over ROS 2). Opt-in only.

    Params: ``bridge_config`` (path or mapping, ``schema/bridge.v0.schema.json``), ``transport``
    (``ros2``, or ``fake`` for a dry run on :class:`FakeRos2Transport`; default ``ros2``),
    ``fake`` (options for the fake), ``success`` (``{key, index, min}``), ``embodiment`` (given by
    the runner) and ``shift_hardware``, which **only the runner sets**, from the operator's
    ``--shift-hardware`` (the runner strips any such key from scenario params). Without it
    construction fails. If the process-wide hardware latch is tripped the environment is built
    without connecting and refuses to start.

    INTEGRATION POINT (PR #39, shift ladder): #39 enforces the same S5 opt-in gate at the ladder
    level; this check is defence in depth.
    """

    name = "hardware-ros2"
    version = "0"
    requires_hardware_opt_in = True
    RULES = RULES

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(cls.RULES)

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        if p.get("shift_hardware") is not True:
            raise HardwareBridgeSafetyError(
                "S5 (real hardware) runs need the explicit operator opt-in: pass "
                "`pg run --shift-hardware` [VALIDATE]; see docs/pilots/playbook.md"
            )
        raw = p.get("bridge_config")
        if raw is None:
            raise HardwareBridgeSafetyError("hardware-ros2 needs the param bridge_config")
        config = (
            BridgeConfig.from_document(raw) if isinstance(raw, Mapping) else BridgeConfig.load(raw)
        )
        emb_doc: Mapping[str, Any] | None = None
        self.embodiment: Any = None
        if p.get("embodiment") is not None:
            from provingground.embodiment import Embodiment

            self.embodiment = Embodiment.from_document(p["embodiment"])
            emb_doc = self.embodiment.document
        bridge: HardwareBridge
        if HARDWARE_LATCH.tripped is not None:
            bridge = _RefusedBridge()  # no connection: a stopped run never touches the robot again
            self.ros2_bridge: Ros2HardwareBridge | None = None
        else:
            kind = str(p.get("transport", "ros2"))
            transport: Ros2Transport
            if kind == "fake":
                from provingground.adapters.fake_ros2 import FakeRos2Transport

                transport = FakeRos2Transport(**dict(p.get("fake", {})))
            elif kind == "ros2":
                transport = RclpyTransport()
            else:
                raise HardwareBridgeSafetyError(f"unknown transport {kind!r} (ros2 or fake)")
            real = Ros2HardwareBridge(transport, config, embodiment=emb_doc)
            real.connect()
            bridge = real
            self.ros2_bridge = real
        super().__init__(bridge, _success_fn(p.get("success")))
        self.safety_rules = self.RULES
        notes = self.ros2_bridge.bound_notes if self.ros2_bridge is not None else []
        bounds = self.ros2_bridge.bounds if self.ros2_bridge is not None else []
        self.embodiment_effects = (
            [
                "s5: real-hardware run with operator opt-in; limits are enforced by the robot's "
                "controller, not the harness",
                f"declared limits recorded; second-layer command bounds {bounds}",
                *notes,
            ]
            if self.embodiment is not None
            else []
        )

    def reset(self, seed: int) -> Observation:
        if self.ros2_bridge is not None:
            reseed = getattr(self.ros2_bridge.transport, "reseed", None)
            if reseed is not None:
                reseed(seed)
        return super().reset(seed)


class RclpyTransport(Ros2Transport):  # pragma: no cover - needs a ROS 2 installation
    """The real transport over ``rclpy``. **[verify]** against the partner's ROS 2 distribution.

    Not exercised in CI (ROS 2 is not installed there); every safety property above is tested on
    the fake transport. Message types are fixed: ``sensor_msgs/JointState``,
    ``std_msgs/Float64MultiArray``, ``std_msgs/Bool``, ``std_msgs/String``, ``std_srvs/Trigger``.
    Freshness uses ``time.monotonic()`` for both receive time and :meth:`now`; ``header.stamp``
    (sensors) is only used for ordering and skew checks. ``use_sim_time`` is refused: a stalled
    ``/clock`` must never be able to hide a dead stream. The node's own executor spins the node
    (including the stop service call), so the node is never detached from it.
    """

    def __init__(self) -> None:
        self._node: Any = None
        self._rclpy: Any = None
        self._inited_here = False
        self._samples: dict[str, Sample] = {}
        self._seq: dict[str, int] = {}
        self._ever: dict[str, bool] = {}
        self._callbacks = 0
        self._pub: Any = None
        self._clients: dict[str, Any] = {}
        self._trigger: Any = None
        self._subs: list[Any] = []
        self._executor: Any = None
        self._drain_s = 0.0

    def _modules(self) -> tuple[Any, Any, Any, Any]:
        try:
            return (
                importlib.import_module("rclpy.qos"),
                importlib.import_module("sensor_msgs.msg"),
                importlib.import_module("std_msgs.msg"),
                importlib.import_module("std_srvs.srv"),
            )
        except ImportError as exc:
            raise Ros2NotInstalledError(
                "ROS 2 is installed but its message packages (rclpy.qos, sensor_msgs, std_msgs, "
                "std_srvs) cannot be imported; source the distribution's setup script"
            ) from exc

    def connect(self, config: BridgeConfig) -> None:
        rclpy = self._rclpy = import_rclpy()
        qos_mod, sensor_msgs, std_msgs, std_srvs = self._modules()
        executors = importlib.import_module("rclpy.executors")
        if not rclpy.ok():
            rclpy.init(args=None)
            self._inited_here = True
        node = self._node = rclpy.create_node(config.document["node_name"])
        self._drain_s = float(config.timeouts["drain_s"])
        try:
            sim = node.get_parameter("use_sim_time").value
        except Exception:  # parameter not declared: system time
            sim = False
        if sim:
            node.destroy_node()
            self._node = None
            raise HardwareBridgeSafetyError(
                "use_sim_time is not supported by the hardware bridge: freshness must come from "
                "a steady clock, and a stalled /clock would hide a dead stream [VALIDATE]"
            )
        self._executor = executors.SingleThreadedExecutor()
        self._executor.add_node(node)

        def qos(key: str) -> Any:
            q = config.qos(key)
            return qos_mod.QoSProfile(
                reliability=getattr(qos_mod.ReliabilityPolicy, q["reliability"].upper()),
                durability=getattr(qos_mod.DurabilityPolicy, q["durability"].upper()),
                history=getattr(qos_mod.HistoryPolicy, q["history"].upper()),
                depth=int(q["depth"]),
            )

        def clock_s() -> float:
            return float(node.get_clock().now().nanoseconds) / 1e9

        def store(key: str, convert: Any, stamped: bool = False) -> Any:
            def cb(msg: Any) -> None:
                self._callbacks += 1
                self._seq[key] = self._seq.get(key, 0) + 1
                data = convert(msg)
                msg_time: float | None = None
                lag: float | None = None
                if stamped:
                    hs = msg.header.stamp
                    t = float(hs.sec) + float(hs.nanosec) / 1e9
                    if t > 0.0:  # a zero stamp means "not set": no header information
                        msg_time, lag = t, clock_s() - t
                if key == "estop" and data is True:
                    self._ever[key] = True  # sticky, set in the callback
                # Receive time on the steady clock: the only time freshness is judged on.
                self._samples[key] = Sample(data, time.monotonic(), self._seq[key], msg_time, lag)

            return cb

        def joint(m: Any) -> dict[str, Any]:
            return {
                "names": list(m.name),
                "position": list(m.position),
                "velocity": list(m.velocity),
                "effort": list(m.effort),
            }

        kinds = {
            "sensors": (sensor_msgs.JointState, joint, True),
            "estop": (std_msgs.Bool, lambda m: bool(m.data), False),
            "heartbeat": (std_msgs.Bool, lambda m: bool(m.data), False),
            "operator_presence": (std_msgs.Bool, lambda m: bool(m.data), False),
            "status": (std_msgs.String, lambda m: str(m.data), False),
            "controller_limits": (std_msgs.Float64MultiArray, lambda m: list(m.data), False),
        }
        for key, (msg_type, convert, stamped) in kinds.items():
            topic = config.topic(key)
            if topic is not None:
                self._subs.append(
                    node.create_subscription(
                        msg_type, topic["name"], store(key, convert, stamped), qos(key)
                    )
                )
        self._msg = std_msgs.Float64MultiArray
        command_topic = config.document["topics"]["command"]
        self._pub = node.create_publisher(
            std_msgs.Float64MultiArray, command_topic["name"], qos("command")
        )
        self._trigger = std_srvs.Trigger
        self._clients["emergency_stop"] = node.create_client(
            std_srvs.Trigger, config.document["services"]["emergency_stop"]["name"]
        )

    def publish(self, key: str, data: Sequence[float]) -> None:
        msg = self._msg()
        msg.data = [float(v) for v in data]
        self._pub.publish(msg)

    def latest(self, key: str) -> Sample | None:
        return self._samples.get(key)

    def ever_true(self, key: str) -> bool:
        return self._ever.get(key, False)

    def call_service(self, key: str, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        client = self._clients[key]
        if not client.wait_for_service(timeout_sec=max(0.0, deadline - time.monotonic())):
            return False
        future = client.call_async(self._trigger.Request())
        # The bridge's own executor, not the global rclpy one (which would detach the node).
        self._executor.spin_until_future_complete(
            future, timeout_sec=max(0.0, deadline - time.monotonic())
        )
        return bool(future.done() and future.result() is not None and future.result().success)

    def now(self) -> float:
        return time.monotonic()

    def spin(self, duration_s: float) -> None:
        self._executor.spin_once(timeout_sec=duration_s)
        self.drain(self._drain_s)

    def drain(self, max_seconds: float) -> None:
        """``spin_once`` runs one unit of work (a subscription callback, but possibly a timer or
        service instead), so "no subscription callback ran" is not "nothing is pending". Stop only
        after several consecutive idle calls; raise :class:`CallbackFloodError` if the work does
        not end within the iteration cap or ``max_seconds`` (a flooded or stuck node)."""
        deadline = time.monotonic() + max_seconds
        idle = 0
        for _ in range(DRAIN_MAX_ITERATIONS):
            before = self._callbacks
            self._executor.spin_once(timeout_sec=0.0)
            idle = idle + 1 if self._callbacks == before else 0
            if idle >= DRAIN_IDLE_CALLS:
                return
            if time.monotonic() > deadline:
                raise CallbackFloodError(f"callbacks still pending after {max_seconds} s")
        raise CallbackFloodError(f"callbacks still pending after {DRAIN_MAX_ITERATIONS} iterations")

    def close(self) -> None:
        if self._executor is not None and self._node is not None:
            self._executor.remove_node(self._node)
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._inited_here and self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()  # only if this transport called init

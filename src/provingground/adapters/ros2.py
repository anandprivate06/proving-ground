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
- **No command without a live session**: before every command the bridge re-checks e-stop,
  heartbeat, operator presence and faults, and refuses to send otherwise.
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

from provingground._json import JSONLimitError, loads_bounded
from provingground.adapters.hardware_bridge import (
    BridgeEnvironment,
    HardwareBridge,
    HardwareBridgeSafetyError,
)
from provingground.core import Action, Observation
from provingground.schemas import load_json_schema

BRIDGE_SCHEMA_FILE = "bridge.v0.schema.json"
MAX_CONFIG_BYTES = 256 * 1024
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
@dataclass(frozen=True)
class BridgeConfig:
    """A validated bridge config document."""

    document: dict[str, Any]

    @classmethod
    def from_document(cls, doc: Any) -> BridgeConfig:
        if not isinstance(doc, dict):
            raise BridgeConfigError("a bridge config must be a JSON object")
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
        return cls(json.loads(json.dumps(doc)))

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
    ``velocity_limit_rad_s`` / ``velocity_limit_m_s`` for ``velocity`` commands.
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
        declared: float | None = None
        specs = (comps.get(aid) or {}).get("specs", {})
        for k in keys:
            if k in specs:
                declared = float(specs[k])
        if aid not in comps and embodiment is not None:
            notes.append(f"command[{i}] {aid!r} is not a component of the manifest")
        if declared is None:
            notes.append(f"command[{i}] {aid!r} has no declared {keys[0].split('_limit')[0]} limit")
        candidates = [
            v for v in (declared, explicit[i] if i < len(explicit) else None) if v is not None
        ]
        bounds.append(min(candidates) if candidates else None)
    return bounds, notes


class CommandGuard:
    """Rate limit and magnitude bounds on outgoing commands: a second layer only.

    Returns the command to send (or ``None`` if it must not be sent) and events. An invalid
    command (wrong length, non-finite) is never sent.
    """

    def __init__(self, max_rate_hz: float, bounds: Sequence[float | None]) -> None:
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
    """The latest message on a topic: payload, receive time on the transport clock, sequence."""

    data: Any
    stamp: float
    seq: int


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
    def call_service(self, key: str, timeout_s: float) -> bool:
        """Call a configured Trigger service; True only if it answered success in time."""

    @abstractmethod
    def now(self) -> float:
        """Seconds on the transport clock (monotonic)."""

    @abstractmethod
    def spin(self, duration_s: float) -> None:
        """Process incoming messages for up to ``duration_s``."""

    @abstractmethod
    def close(self) -> None: ...


# -- the bridge ---------------------------------------------------------------------------------
@dataclass
class _Counters:
    rejections_in_a_row: int = 0
    last_status_seq: int = 0
    commands_sent: int = 0
    commands_dropped: int = 0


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
        self._fault: str | None = None
        self._last_obs: Observation = {}
        self._violations: list[dict[str, str]] = []
        self._events: list[dict[str, Any]] = []
        self._c = _Counters()
        self._connected = False

    # -- session --------------------------------------------------------------------------
    def connect(self) -> None:
        """Connect the transport and verify the controller's reported limits (if configured)."""
        self.transport.connect(self.config)
        self._connected = True
        self.transport.spin(self.config.control_period_s)
        if self.config.document["verify_controller_limits"]:
            self._verify_controller_limits()

    def _verify_controller_limits(self) -> None:
        """The controller must report limits no looser than the manifest declares. Else fail."""
        sample = self.transport.latest("controller_limits")
        problems: list[str] = []
        tol = float(self.config.document["limit_tolerance"])
        if self.config.topic("controller_limits") is None:
            problems.append("verify_controller_limits needs topics.controller_limits")
        elif sample is None:
            problems.append("the controller reported no limits")
        else:
            reported = list(sample.data)
            for i, declared in enumerate(self.bounds):
                if declared is None:
                    continue
                if i >= len(reported) or not reported[i] <= declared * (1.0 + tol):
                    got = reported[i] if i < len(reported) else None
                    problems.append(
                        f"index {i}: controller limit {got} is looser than declared {declared}"
                    )
        if problems:
            self._fault = "controller_limits_mismatch"
            self.emergency_stop()
            raise HardwareBridgeSafetyError(
                "refusing to start: " + "; ".join(problems) + " [VALIDATE]"
            )
        self._events.append({"event": "controller_limits_verified", "declared": self.bounds})

    # -- HardwareBridge -----------------------------------------------------------------------
    def read_sensors(self) -> Observation:
        self.transport.spin(self.config.control_period_s)
        sample = self.transport.latest("sensors")
        age_ok = (
            sample is not None
            and self.transport.now() - sample.stamp <= self.config.timeouts["sensor_s"]
        )
        if sample is not None and age_ok:
            self._last_obs = {**dict(sample.data), "stamp_s": round(sample.stamp, 6)}
        elif self._fault is None and self._connected:
            self._set_fault("link_lost", "sensor stream missing or stale")
        self._poll_status()
        return self._last_obs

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
            self._events.append({"event": "fault", "fault": name, "detail": detail})

    def _stale(self, key: str, limit_key: str) -> bool:
        s = self.transport.latest(key)
        return s is None or self.transport.now() - s.stamp > self.config.timeouts[limit_key]

    def estop_engaged(self) -> bool:
        """True if the session was stopped, no fresh e-stop message exists, or it says engaged."""
        if self._stopped:
            return True
        s = self.transport.latest("estop")
        if s is None or self._stale("estop", "estop_s"):
            return True  # unknown is engaged
        return bool(s.data)

    def fault(self) -> str | None:
        if self._fault is None and self._connected and self._stale("heartbeat", "heartbeat_s"):
            self._set_fault("heartbeat_lost", "no controller heartbeat within the timeout")
        return self._fault

    def operator_present(self) -> bool:
        s = self.transport.latest("operator_presence")
        if s is None or self._stale("operator_presence", "operator_s"):
            return False
        return bool(s.data)

    def send_command(self, action: Action) -> None:
        """Re-check every precondition, apply the second-layer guard, then publish."""
        reason = self._refusal()
        if reason is not None:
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
        if self.estop_engaged():
            return "estop_engaged"
        if (f := self.fault()) is not None:
            return f
        if not self.operator_present():
            return "operator_absent"
        return None

    def emergency_stop(self) -> None:
        """Ask the controller to stop. Idempotent; latches: the harness never clears an e-stop."""
        self._stopped = True
        if self._stop_acknowledged or not self._connected:
            return
        try:
            self._stop_acknowledged = self.transport.call_service(
                "emergency_stop", float(self.config.timeouts["service_s"])
            )
        except Exception:  # fail closed even if the service call breaks
            self._stop_acknowledged = False
        self._events.append({"event": "emergency_stop", "acknowledged": self._stop_acknowledged})
        zeros = [0.0] * len(self.bounds)
        if zeros:
            try:
                self.transport.publish("command", zeros)  # best effort; the service is the stop
            except Exception:  # noqa: S110 - nothing more can be done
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
    "command_clamped",
    "command_rejected",
    "invalid_action",
)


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
    the runner) and ``shift_hardware``, which the runner sets only when the operator passed
    ``--shift-hardware``. Without that opt-in construction fails.

    INTEGRATION POINT (PR #39, shift ladder): #39 enforces the same S5 opt-in gate at the ladder
    level; when it merges, take its gate and keep this check as defence in depth.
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
        kind = str(p.get("transport", "ros2"))
        transport: Ros2Transport
        if kind == "fake":
            from provingground.adapters.fake_ros2 import FakeRos2Transport

            transport = FakeRos2Transport(**dict(p.get("fake", {})))
        elif kind == "ros2":
            transport = RclpyTransport()
        else:
            raise HardwareBridgeSafetyError(f"unknown transport {kind!r} (ros2 or fake)")
        bridge = Ros2HardwareBridge(transport, config, embodiment=emb_doc)
        bridge.connect()
        super().__init__(bridge, _success_fn(p.get("success")))
        self.ros2_bridge = bridge
        self.safety_rules = self.RULES
        self.embodiment_effects = (
            [
                "s5: real-hardware run with operator opt-in; limits are enforced by the robot's "
                "controller, not the harness",
                f"declared limits recorded; second-layer command bounds {bridge.bounds}",
                *bridge.bound_notes,
            ]
            if self.embodiment is not None
            else []
        )

    def reset(self, seed: int) -> Observation:
        reseed = getattr(self.bridge.transport, "reseed", None)  # type: ignore[attr-defined]
        if reseed is not None:
            reseed(seed)
        return super().reset(seed)


class RclpyTransport(Ros2Transport):  # pragma: no cover - needs a ROS 2 installation
    """The real transport over ``rclpy``. **[verify]** against the partner's ROS 2 distribution.

    Not exercised in CI (ROS 2 is not installed there); every safety property above is tested on
    the fake transport. Message types are fixed: ``sensor_msgs/JointState``,
    ``std_msgs/Float64MultiArray``, ``std_msgs/Bool``, ``std_msgs/String``, ``std_srvs/Trigger``.
    """

    def __init__(self) -> None:
        self._node: Any = None
        self._rclpy: Any = None
        self._samples: dict[str, Sample] = {}
        self._seq: dict[str, int] = {}
        self._pub: Any = None
        self._clients: dict[str, Any] = {}
        self._trigger: Any = None
        self._subs: list[Any] = []

    def connect(self, config: BridgeConfig) -> None:
        rclpy = self._rclpy = import_rclpy()
        qos_mod = importlib.import_module("rclpy.qos")
        sensor_msgs = importlib.import_module("sensor_msgs.msg")
        std_msgs = importlib.import_module("std_msgs.msg")
        std_srvs = importlib.import_module("std_srvs.srv")
        if not rclpy.ok():
            rclpy.init(args=None)
        node = self._node = rclpy.create_node(config.document["node_name"])

        def qos(key: str) -> Any:
            q = config.qos(key)
            return qos_mod.QoSProfile(
                reliability=getattr(qos_mod.ReliabilityPolicy, q["reliability"].upper()),
                durability=getattr(qos_mod.DurabilityPolicy, q["durability"].upper()),
                history=getattr(qos_mod.HistoryPolicy, q["history"].upper()),
                depth=int(q["depth"]),
            )

        def store(key: str, convert: Any) -> Any:
            def cb(msg: Any) -> None:
                self._seq[key] = self._seq.get(key, 0) + 1
                self._samples[key] = Sample(convert(msg), time.monotonic(), self._seq[key])

            return cb

        def joint(m: Any) -> dict[str, Any]:
            return {
                "names": list(m.name),
                "position": list(m.position),
                "velocity": list(m.velocity),
                "effort": list(m.effort),
            }

        kinds = {
            "sensors": (sensor_msgs.JointState, joint),
            "estop": (std_msgs.Bool, lambda m: bool(m.data)),
            "heartbeat": (std_msgs.Bool, lambda m: bool(m.data)),
            "operator_presence": (std_msgs.Bool, lambda m: bool(m.data)),
            "status": (std_msgs.String, lambda m: str(m.data)),
            "controller_limits": (std_msgs.Float64MultiArray, lambda m: list(m.data)),
        }
        for key, (msg_type, convert) in kinds.items():
            topic = config.topic(key)
            if topic is not None:
                self._subs.append(
                    node.create_subscription(msg_type, topic["name"], store(key, convert), qos(key))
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

    def call_service(self, key: str, timeout_s: float) -> bool:
        client = self._clients[key]
        if not client.wait_for_service(timeout_sec=timeout_s):
            return False
        future = client.call_async(self._trigger.Request())
        self._rclpy.spin_until_future_complete(self._node, future, timeout_sec=timeout_s)
        return bool(future.done() and future.result() is not None and future.result().success)

    def now(self) -> float:
        return time.monotonic()

    def spin(self, duration_s: float) -> None:
        self._rclpy.spin_once(self._node, timeout_sec=duration_s)

    def close(self) -> None:
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._rclpy is not None and self._rclpy.ok():
            self._rclpy.shutdown()

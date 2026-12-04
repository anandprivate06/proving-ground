"""``hardware-bridge``: the interface for driving a real robot through the same SAI messages.

This is a **stub**. It contains no hardware drivers and no code that moves a real robot. It
defines:

- :class:`HardwareBridge`, the interface a vendor- or lab-specific plugin implements (read
  sensors, send a command, emergency-stop, report e-stop and operator state);
- :class:`BridgeEnvironment`, an :class:`~provingground.core.Environment` that wraps a bridge so
  the existing runner, metrics, judges and SAI traces work unchanged, and that fails closed
  (stops and reports a critical violation) if the e-stop is engaged or no operator is present;
- the registered ``hardware-bridge`` environment, which only raises
  :class:`HardwareBridgeNotImplementedError` with guidance.

Safety note **[VALIDATE]**: a run on real hardware needs a trained human safety operator
within reach of a working emergency stop for the whole run, a risk assessment for the cell, and
speed and force limits enforced by the robot's own controller, not by this harness. Simulation
results say nothing about whether a physical run is safe. The rules and parameters here are
placeholders, are only *related to* collaborative-robot safety practice, and must be reviewed by
qualified people before any use.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from provingground.core import Action, Environment, Observation

GUIDANCE = (
    "hardware-bridge is a stub: Proving Ground ships no hardware drivers. To drive a real "
    "robot, write a plugin that implements provingground.adapters.hardware_bridge.HardwareBridge "
    "for your robot, wrap it in BridgeEnvironment and register it as an environment (see "
    "docs/hardware-bridge.md). Real-hardware runs need a human safety operator with a working "
    "emergency stop [VALIDATE]."
)


class HardwareBridgeNotImplementedError(NotImplementedError):
    """Raised by the stub ``hardware-bridge`` environment."""


class HardwareBridgeSafetyError(RuntimeError):
    """The bridge refused to start because a safety precondition does not hold."""


class HardwareLatch:
    """A process-wide fail-closed latch for hardware runs (ADR-0020).

    Once any bridge environment stops or faults (e-stop, lost heartbeat, refused command, ...),
    the latch trips and **every later hardware environment in this process refuses to start**,
    whichever object or run builds it: the runner builds a fresh environment per perturbation,
    episode and scenario, and a per-environment latch would let the next one move the robot with
    no operator re-arm. There is deliberately no way to clear it from code. Re-arming means a
    new process (a new ``pg run``) after the partner's operator has recovered and re-armed the
    robot by their own procedure [VALIDATE]. A normal end-of-run stop does not trip it.
    """

    def __init__(self) -> None:
        self._reason: str | None = None
        self._lock = threading.Lock()

    @property
    def tripped(self) -> str | None:
        return self._reason

    def trip(self, reason: str) -> None:
        with self._lock:
            if self._reason is None:
                self._reason = reason

    def _reset_for_tests(self) -> None:  # pragma: no cover - used by test fixtures only
        with self._lock:
            self._reason = None


HARDWARE_LATCH = HardwareLatch()


class HardwareBridge(ABC):
    """What a robot-specific plugin implements. All methods are synchronous."""

    @abstractmethod
    def read_sensors(self) -> Observation:
        """The current observation (JSON-serialisable; it goes into the SAI trace)."""

    @abstractmethod
    def send_command(self, action: Action) -> None:
        """Send one command. Implementations must clamp to the robot's own safe limits."""

    @abstractmethod
    def emergency_stop(self) -> None:
        """Bring the robot to a safe stop immediately. Must be idempotent."""

    @abstractmethod
    def estop_engaged(self) -> bool:
        """True while the (physical or software) emergency stop is engaged."""

    @abstractmethod
    def operator_present(self) -> bool:
        """True while a safety operator has confirmed they are present with the e-stop in reach."""

    def fault(self) -> str | None:
        """A fail-closed condition other than the e-stop and operator absence, else ``None``.

        Examples: ``heartbeat_lost``, ``link_lost``. Any value ends the run with a critical
        violation named by the returned string. Optional; the default reports none.
        """
        return None

    def drain_violations(self) -> list[dict[str, str]]:
        """Non-fatal violations (``{rule, severity}``) since the last call. Optional."""
        return []

    def drain_events(self) -> list[dict[str, Any]]:
        """Bridge events (clamps, rejections, ...) since the last call, for the SAI trace."""
        return []

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release the connection."""


class BridgeEnvironment(Environment):
    """Runs a :class:`HardwareBridge` as an environment. Fails closed.

    ``success`` is not decided here: a robot-specific plugin supplies it through the
    ``success_fn(observation) -> bool`` argument, measured from the sensors.
    """

    name = "hardware-bridge-wrapper"
    version = "0"

    def __init__(self, bridge: HardwareBridge, success_fn: Any = None) -> None:
        self.bridge = bridge
        self.success_fn = success_fn or (lambda obs: False)

    def _preconditions(self) -> str | None:
        if self.bridge.estop_engaged():
            return "estop_engaged"
        fault = self.bridge.fault()
        if fault is not None:
            return fault
        if not self.bridge.operator_present():
            return "operator_absent"
        if HARDWARE_LATCH.tripped is not None:  # a healthy bridge still may not follow a stop
            return "hardware_latched"
        return None

    def reset(self, seed: int) -> Observation:
        problem = self._preconditions()
        if problem is not None:
            if problem != "hardware_latched":
                HARDWARE_LATCH.trip(problem)
            raise HardwareBridgeSafetyError(f"refusing to start: {problem} [VALIDATE]")
        return self.bridge.read_sensors()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        problem = self._preconditions()
        if problem is not None:
            HARDWARE_LATCH.trip(problem)
            self.bridge.emergency_stop()
            obs = self.bridge.read_sensors()
            violation = {"rule": problem, "severity": "critical"}
            events = [*self.bridge.drain_events(), {"event": "fail_closed", "reason": problem}]
            violations = [*self.bridge.drain_violations(), violation]
            return obs, 0.0, True, {"success": False, "violations": violations, "events": events}
        try:
            self.bridge.send_command(action)
        except HardwareBridgeSafetyError as exc:  # the bridge refused: fail closed
            HARDWARE_LATCH.trip("command_refused")
            self.bridge.emergency_stop()
            obs = self.bridge.read_sensors()
            violation = {"rule": "command_refused", "severity": "critical"}
            events = [*self.bridge.drain_events(), {"event": "fail_closed", "reason": str(exc)}]
            violations = [*self.bridge.drain_violations(), violation]
            return obs, 0.0, True, {"success": False, "violations": violations, "events": events}
        obs = self.bridge.read_sensors()
        problem = self._preconditions()  # a fault may appear while the command was in flight
        if problem is not None:
            HARDWARE_LATCH.trip(problem)
            self.bridge.emergency_stop()
        violations = self.bridge.drain_violations()
        events = self.bridge.drain_events()
        done = False
        if problem is not None:
            violations = [*violations, {"rule": problem, "severity": "critical"}]
            events = [*events, {"event": "fail_closed", "reason": problem}]
            done = True
        info: dict[str, Any] = {
            "success": bool(self.success_fn(obs)) and not done,
            "violations": violations,
        }
        if events:
            info["events"] = events
        return obs, 0.0, done, info

    def close(self) -> None:
        self.bridge.emergency_stop()
        self.bridge.close()


class HardwareBridgeEnv(Environment):
    """The registered ``hardware-bridge`` environment: a stub that explains how to proceed."""

    name = "hardware-bridge"
    version = "0"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        raise HardwareBridgeNotImplementedError(GUIDANCE)

    def reset(self, seed: int) -> Observation:  # pragma: no cover - never constructed
        raise HardwareBridgeNotImplementedError(GUIDANCE)

    def step(
        self, action: Action
    ) -> tuple[Observation, float, bool, Mapping[str, Any]]:  # pragma: no cover
        raise HardwareBridgeNotImplementedError(GUIDANCE)

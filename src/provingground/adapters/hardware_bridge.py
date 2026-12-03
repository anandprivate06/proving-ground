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
        if not self.bridge.operator_present():
            return "operator_absent"
        return None

    def reset(self, seed: int) -> Observation:
        problem = self._preconditions()
        if problem is not None:
            raise HardwareBridgeSafetyError(f"refusing to start: {problem} [VALIDATE]")
        return self.bridge.read_sensors()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        problem = self._preconditions()
        if problem is not None:
            self.bridge.emergency_stop()
            obs = self.bridge.read_sensors()
            violation = {"rule": problem, "severity": "critical"}
            return obs, 0.0, True, {"success": False, "violations": [violation]}
        self.bridge.send_command(action)
        obs = self.bridge.read_sensors()
        return obs, 0.0, False, {"success": bool(self.success_fn(obs)), "violations": []}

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

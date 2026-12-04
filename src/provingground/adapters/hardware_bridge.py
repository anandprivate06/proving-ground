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

import json
import os
import secrets
import stat
import sys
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


def _euid() -> int:
    return os.geteuid() if hasattr(os, "geteuid") else -1


# O_NOFOLLOW does not exist on Windows; there latch_file is refused (see use_file).
_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)


class HardwareLatch:
    """A process-wide fail-closed latch for hardware runs (ADR-0020).

    Once any bridge environment stops or faults (e-stop, heartbeat loss, refused command, ...),
    the latch trips and **every later hardware environment in this process refuses to start**,
    whichever object or run builds it: the runner builds a fresh environment per perturbation,
    episode and scenario, and a per-environment latch would let the next one move the robot with
    no operator re-arm. There is deliberately no way to clear it from code. Re-arming means a
    new process (a new ``pg run``) after the partner's operator has recovered and re-armed the
    robot by their own procedure [VALIDATE]. A normal end-of-run stop does not trip it.

    Optionally (:meth:`use_file`, bridge config ``latch_file`` **[VALIDATE]**) the latch is also
    an on-disk file: tripping creates it, and while it exists the latch stays tripped in any new
    process, so only the operator, by removing the file, re-arms; a loop of ``pg run`` cannot.
    """

    def __init__(self) -> None:
        self._reason: str | None = None
        self._file: str | None = None
        self._persist_error: str | None = None
        self._lock = threading.Lock()

    def use_file(self, path: str) -> None:
        """Back the latch with ``path``. Any existing entry (a file, a directory, even a dangling
        symlink) means the latch is already tripped. The parent directory must exist and be
        writable (probed by creating and removing a temporary name); otherwise this raises
        :class:`HardwareBridgeSafetyError` and the run does not start."""
        if not _NOFOLLOW:
            raise HardwareBridgeSafetyError(
                "latch_file is not supported on this platform (no O_NOFOLLOW); "
                "remove latch_file from the bridge config [VALIDATE]"
            )
        parent = os.path.dirname(os.path.abspath(path))
        probe = os.path.join(
            parent, f".pg-latch-probe-{os.getpid()}-{threading.get_ident()}-{secrets.token_hex(8)}"
        )
        try:
            dst = os.stat(parent)
            # No sticky-bit exception: in a shared sticky directory (/tmp) another user could
            # pre-create the latch path and later delete it, silently re-arming.
            if dst.st_mode & (stat.S_IWGRP | stat.S_IWOTH) or dst.st_uid not in (
                _euid(),
                0,
            ):
                raise HardwareBridgeSafetyError(
                    f"latch_file {path!r} cannot be used: its directory must be owned by the "
                    "operator (or root) and not group- or world-writable [VALIDATE]"
                )
            fd = os.open(probe, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600)
            os.close(fd)
            os.unlink(probe)
        except OSError as exc:
            raise HardwareBridgeSafetyError(
                f"latch_file {path!r} cannot be used: its directory is missing or not writable "
                f"({exc.strerror or exc}); the latch could not be persisted [VALIDATE]"
            ) from exc
        with self._lock:
            self._file = path
        if os.path.lexists(path):  # lexists: a dangling symlink is an entry too
            self.trip("latch_file_present")

    @property
    def tripped(self) -> str | None:
        return self._reason

    @property
    def persist_error(self) -> str | None:
        """Why the latch file could not be written, if that failed (the in-process latch holds)."""
        return self._persist_error

    def trip(self, reason: str) -> None:
        """Trip the latch (in memory first, so a persistence failure cannot undo it), then
        persist it. A persistence failure is never swallowed: it is kept in
        :attr:`persist_error`, and the bridge environment reports it as a critical violation and
        an operator alert. It does not raise, because callers trip the latch on the way to the
        emergency stop, which must still happen."""
        with self._lock:
            if self._reason is None:
                self._reason = reason
            path = self._file
        if path is None:
            return
        try:
            # Created with its final mode, no symlink following, never overwritten.
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NOFOLLOW, 0o600)
        except FileExistsError:
            # Accept only our own regular file; anything else (another user's file, a link, a
            # directory) could be removed by someone else, so it is not a persisted latch.
            try:
                st = os.lstat(path)
            except OSError as exc:
                self._persist_error = f"{exc.strerror or exc}"
                return
            if not stat.S_ISREG(st.st_mode) or st.st_uid != _euid():
                self._persist_error = (
                    "the latch path exists but is not a regular file owned by this user"
                )
            return
        except OSError as exc:
            self._persist_error = f"{exc.strerror or exc}"
            return
        try:
            os.write(fd, (json.dumps({"tripped": reason}) + "\n").encode())
            os.fsync(fd)
        except OSError as exc:
            self._persist_error = f"{exc.strerror or exc}"
        finally:
            os.close(fd)
        try:
            dfd = os.open(os.path.dirname(os.path.abspath(path)), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError as exc:
            self._persist_error = f"{exc.strerror or exc}"


def with_persist_error(message: str) -> str:
    """Append a latch persistence failure, if any, to a safety message (never silent)."""
    err = HARDWARE_LATCH.persist_error
    if err is None:
        return message
    return (
        f"{message}; ALSO the latch file could not be written ({err}): "
        "a new run would NOT be blocked by it [VALIDATE]"
    )


_LATCH_ATTR = "_provingground_hardware_latch"


def hardware_latch() -> HardwareLatch:
    """The one latch of this process. Kept on ``sys`` so that a second import of this module
    (a reload, or a second copy on the path) shares it instead of getting a fresh, clear one."""
    existing = getattr(sys, _LATCH_ATTR, None)
    if existing is None:
        existing = HardwareLatch()
        setattr(sys, _LATCH_ATTR, existing)
    return existing


class _LatchProxy:
    """``HARDWARE_LATCH``: always the process's current latch (see :func:`hardware_latch`)."""

    @property
    def tripped(self) -> str | None:
        return hardware_latch().tripped

    def trip(self, reason: str) -> None:
        hardware_latch().trip(reason)

    @property
    def persist_error(self) -> str | None:
        return hardware_latch().persist_error

    def use_file(self, path: str) -> None:
        hardware_latch().use_file(path)


HARDWARE_LATCH = _LatchProxy()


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
        self._persist_reported = False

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
            raise HardwareBridgeSafetyError(
                with_persist_error(f"refusing to start: {problem} [VALIDATE]")
            )
        return self.bridge.read_sensors()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        obs, reward, done, info = self._step(action)
        err = HARDWARE_LATCH.persist_error
        if err is not None and not self._persist_reported:
            # The latch file could not be written: the cross-process guarantee is gone. Say so.
            self._persist_reported = True
            info = {**info}
            info["violations"] = [
                *info.get("violations", ()),
                {"rule": "latch_persist_failed", "severity": "critical"},
            ]
            info["events"] = [
                *info.get("events", ()),
                {
                    "event": "operator_alert",
                    "message": f"the hardware latch file could not be written ({err}): a new run "
                    "would NOT be blocked by it; do not restart until the operator has re-armed",
                },
            ]
            done = True
        return obs, reward, done, info

    def _step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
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

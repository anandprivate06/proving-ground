"""A deterministic simulated robot behind the :class:`Ros2Transport` interface.

For tests, CI and dry runs of the S5 path: no ROS 2, no hardware, a virtual clock, and seeded
noise, so a run is reproducible. It behaves like a robot with its own controller: it enforces its
own limit on commands (rejecting those over it, reporting a status), publishes a heartbeat and
an e-stop state, and honours the e-stop service. Faults can be injected immediately or at a tick:
e-stop, heartbeat loss, sensor loss, operator leaving, command latency and command rejection.

It is a model for exercising the bridge's fail-closed behaviour, not a model of any robot.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Mapping, Sequence
from typing import Any

from provingground.adapters.ros2 import BridgeConfig, CallbackFloodError, Ros2Transport, Sample

INJECTIONS = (
    "estop",
    "heartbeat_loss",
    "heartbeat_false",
    "sensor_loss",
    "operator_leaves",
    "reject_commands",
    "service_fails",
)


class FakeRos2Transport(Ros2Transport):
    """Deterministic simulated robot. ``inject_at`` maps an injection name to the tick (``spin``
    call, counted from 1) at which it starts; ``latency_ticks`` delays commands.

    ``limits`` is the per-command-index limit *the robot's controller enforces* and reports on
    ``controller_limits`` (``None``: no limit and nothing reported).
    """

    def __init__(
        self,
        *,
        seed: int = 0,
        n_joints: int = 2,
        interpretation: str = "velocity",
        limits: Sequence[float] | None = None,
        noise_std: float = 0.0,
        latency_ticks: int = 0,
        inject_at: Mapping[str, int] | None = None,
        reported_limits: Sequence[float] | None = None,
        pulse_at: Mapping[str, int] | None = None,
        header_lag_s: float = 0.0,
        stop_engages_estop: bool = False,
        operator_arrives_at: int = 0,
    ) -> None:
        for k in [*(inject_at or {}), *(pulse_at or {})]:
            if k not in INJECTIONS:
                raise ValueError(f"unknown injection {k!r} (one of {', '.join(INJECTIONS)})")
        self.n = n_joints
        self.interpretation = interpretation
        self.limits = None if limits is None else [float(v) for v in limits]
        self.reported_limits = (
            self.limits if reported_limits is None else [float(v) for v in reported_limits]
        )
        self.noise_std = noise_std
        self.latency_ticks = latency_ticks
        self.inject_at = dict(inject_at or {})
        self.pulse_at = dict(pulse_at or {})  # injection active for exactly one tick
        self._async: list[str] = []
        self.header_lag_s = header_lag_s  # node clock minus header.stamp; negative = future stamp
        self.stop_engages_estop = stop_engages_estop
        self.operator_arrives_at = operator_arrives_at  # tick; 0 = present from the start
        self.flood = False  # the next drain() overruns its bounds
        self._msg_time_offset = 0.0
        self._ever: dict[str, bool] = {}
        self.seed = seed
        self._rng = random.Random(seed)
        self._t = 0.0
        self._tick = 0
        self._seq: dict[str, int] = {}
        self._samples: dict[str, Sample] = {}
        self._connected = False
        self._config: BridgeConfig | None = None
        self.pos = [0.0] * n_joints
        self.vel = [0.0] * n_joints
        self._pending: deque[tuple[int, list[float]]] = deque()
        self.flags = dict.fromkeys(INJECTIONS, False)
        self.stopped = False
        self.service_calls = 0
        self.received: list[list[float]] = []  # commands the "robot" received (after publish)
        self.applied: list[list[float]] = []
        self._status = "ok"

    # -- test controls -------------------------------------------------------------------------
    def inject(self, name: str, on: bool = True) -> None:
        """Start (or stop) an injection immediately."""
        if name not in INJECTIONS:
            raise ValueError(f"unknown injection {name!r}")
        self.flags[name] = on

    def report_limits(self, limits: Sequence[float]) -> None:
        """The controller publishes a new limits message now (for periodic re-check tests)."""
        self._put("controller_limits", list(limits))

    def jump_clock(self, delta_s: float) -> None:
        """Move the transport clock (a non-steady clock being stepped, e.g. an NTP step)."""
        self._t += delta_s

    def set_header_lag(self, lag_s: float) -> None:
        self.header_lag_s = lag_s

    def step_header_time_back(self, by_s: float) -> None:
        """From now on sensor header stamps are ``by_s`` earlier than before (stamp goes back)."""
        self._msg_time_offset -= by_s

    def inject_async(self, name: str) -> None:
        """Queue an injection that arrives *between* control ticks: it is delivered when the
        bridge next drains callbacks (or spins), like a message arriving during agent think time."""
        if name not in INJECTIONS:
            raise ValueError(f"unknown injection {name!r}")
        self._async.append(name)

    def reseed(self, seed: int) -> None:
        """Reset the simulated robot's state and noise for a new episode (e-stop state kept)."""
        self._rng = random.Random(seed)
        self.pos = [0.0] * self.n
        self.vel = [0.0] * self.n
        self._pending.clear()

    # -- Ros2Transport ---------------------------------------------------------------------------
    def connect(self, config: BridgeConfig) -> None:
        self._config = config
        self.interpretation = config.document["command"]["interpretation"]
        self._connected = True
        self._publish_all()
        if self.reported_limits is not None:
            self._put("controller_limits", list(self.reported_limits))

    def publish(self, key: str, data: Sequence[float]) -> None:
        if key != "command":
            raise ValueError("only the command topic is published")
        if not self._connected:
            raise RuntimeError("fake transport is not connected")
        cmd = [float(v) for v in data]
        self.received.append(cmd)
        # Applied on the spin that is ``latency_ticks`` later than the first spin after publishing.
        self._pending.append((self._tick + 1 + self.latency_ticks, cmd))

    def latest(self, key: str) -> Sample | None:
        return self._samples.get(key)

    def call_service(self, key: str, timeout_s: float) -> bool:
        if key != "emergency_stop":
            raise ValueError(key)
        self.service_calls += 1
        if self.flags["service_fails"]:
            return False
        if self.stop_engages_estop:
            self.flags["estop"] = True  # this robot's stop service engages its e-stop
            self._put("estop", True)
        self.stopped = True
        self._pending.clear()
        self.vel = [0.0] * self.n
        return True

    def now(self) -> float:
        return self._t

    def drain(self, max_seconds: float) -> None:
        """Deliver queued asynchronous injections now, without advancing the clock."""
        if self.flood:
            raise CallbackFloodError("fake callback flood")
        if not self._async:
            return
        for name in self._async:
            self.flags[name] = True
        self._async.clear()
        if self.flags["estop"]:
            self.stopped = True
            self._pending.clear()
            self.vel = [0.0] * self.n
        self._put("estop", bool(self.flags["estop"]))
        if self.flags["operator_leaves"]:
            self._put("operator_presence", False)

    def ever_true(self, key: str) -> bool:
        return self._ever.get(key, False)

    def spin(self, duration_s: float) -> None:
        self.drain(1.0)
        self._tick += 1
        self._t += duration_s
        for name, at in self.pulse_at.items():
            self.flags[name] = self._tick == at  # on for one tick only
        for name, at in self.inject_at.items():
            if self._tick == at:
                self.flags[name] = True
        self._step_robot(duration_s)
        self._publish_all()

    def close(self) -> None:
        self._connected = False

    # -- the simulated robot ---------------------------------------------------------------------
    def _step_robot(self, dt: float) -> None:
        self._status = "ok"
        if self.flags["estop"]:
            self.stopped = True
        if self.stopped:
            self.vel = [0.0] * self.n
            self._pending.clear()
            return
        while self._pending and self._pending[0][0] <= self._tick:
            _, cmd = self._pending.popleft()
            over = self.limits is not None and any(
                abs(v) > lim for v, lim in zip(cmd, self.limits, strict=False)
            )
            if self.flags["reject_commands"] or over or len(cmd) != self.n:
                self._status = "command_rejected: " + (
                    "injected" if self.flags["reject_commands"] else "over limit or wrong size"
                )
                continue
            self.applied.append(cmd)
            if self.interpretation == "velocity":
                self.vel = list(cmd)
            else:
                self.vel = [v + c * dt for v, c in zip(self.vel, cmd, strict=True)]
        self.pos = [p + v * dt for p, v in zip(self.pos, self.vel, strict=True)]

    def _put(self, key: str, data: Any, *, header: bool = False) -> None:
        if key == "estop" and data is True:
            self._ever[key] = True
        self._seq[key] = self._seq.get(key, 0) + 1
        msg_time = lag = None
        if header:  # sensors carry a header.stamp: node clock minus stamp is the lag
            msg_time = self._t - self.header_lag_s + self._msg_time_offset
            lag = self._t - msg_time
        self._samples[key] = Sample(data, self._t, self._seq[key], msg_time, lag)

    def _publish_all(self) -> None:
        noisy = [
            p + (self._rng.gauss(0.0, self.noise_std) if self.noise_std else 0.0) for p in self.pos
        ]
        if not self.flags["sensor_loss"]:
            self._put(
                "sensors",
                {
                    "names": [f"joint{i}" for i in range(self.n)],
                    "position": noisy,
                    "velocity": list(self.vel),
                    "effort": [0.0] * self.n,
                },
                header=True,
            )
        if not self.flags["heartbeat_loss"]:
            self._put("heartbeat", not self.flags["heartbeat_false"])
        self._put("estop", bool(self.flags["estop"]))
        late = self._tick < self.operator_arrives_at
        self._put("operator_presence", not (self.flags["operator_leaves"] or late))
        if self._config is not None and self._config.topic("status") is not None:
            self._put("status", self._status)

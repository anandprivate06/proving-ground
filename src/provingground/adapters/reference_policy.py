"""Reference policies wrapped as SAI agents (ADR-0025).

A *reference policy* is a fixed-shape policy that a suite can run as a known baseline
(a mock floor always ships; see below for the real one): it takes
an observation of a declared length and returns an action of a declared length at a declared
control rate. :class:`ReferencePolicyAgent` wraps any such policy so the runner can drive it
like any other agent and records its SAI v0.2 ``escalation_flag``.

:class:`MockReferencePolicy` is a hand-written PD posture hold, not a trained policy: it has no
learned weights and its scores say nothing about any real robot. It is the floor that always
ships, so the interface, the wiring and the suites can be tested without any weights. One real,
simulation-only policy, ``open-biped-ref-a``, lives in
:mod:`provingground.adapters.open_biped_ref_a` (optional extra ``reference``; ADR-0026
amendment 3). It uses the optional :class:`ObservationBuilder` hook below.

Every gain below is a demo value [VALIDATE].
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from provingground.adapters.base import AgentError

_SHA256 = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ReferencePolicySpec:
    """What a reference policy is: its shape, rate and provenance.

    ``mock`` is True for a stand-in with no trained weights. A real policy (``mock`` False) must
    name its pinned ``source`` URL, the ``sha256`` of the weights fetched from it and the SPDX
    ``licence`` of those weights, so a Scorecard can be traced back to an exact artefact.
    """

    name: str
    obs_len: int
    action_len: int
    control_hz: float
    mock: bool
    licence: str | None = None
    source: str | None = None
    sha256: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("reference policy name must not be empty")
        for key in ("obs_len", "action_len"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"reference policy {key} must be a positive integer")
        hz = self.control_hz
        if isinstance(hz, bool) or not isinstance(hz, int | float) or not math.isfinite(hz):
            raise ValueError("reference policy control_hz must be a finite number")
        if hz <= 0:
            raise ValueError("reference policy control_hz must be positive")
        if self.sha256 is not None and not _SHA256.match(self.sha256):
            raise ValueError("reference policy sha256 must be 64 lowercase hex characters")
        if not self.mock:
            if not (self.source and self.licence):
                raise ValueError("a real reference policy needs a pinned source and a licence")
            if not (self.sha256 and _SHA256.match(self.sha256)):
                raise ValueError("a real reference policy needs the sha256 of its weights")


class ReferencePolicy(Protocol):
    """The interface a reference policy implements (a mock or a real one)."""

    @property
    def spec(self) -> ReferencePolicySpec: ...

    def reset(self, seed: int) -> None: ...

    def __call__(self, observation: Sequence[float]) -> Sequence[float]: ...


class ObservationBuilder(Protocol):
    """Optional hook between an environment's observation and the policy's input (ADR-0026).

    Some policies need inputs the environment does not (and should not) provide, for example a
    gait clock or the last action. A builder keeps that policy-side state: :meth:`build` maps an
    environment observation of ``input_len`` entries to a policy observation of ``output_len``
    entries (which must equal the spec's ``obs_len``), and :meth:`record_action` is told the
    action the agent actually returned for that step (the zero action on a fallback step).
    """

    @property
    def input_len(self) -> int: ...

    @property
    def output_len(self) -> int: ...

    def reset(self, seed: int) -> None: ...

    def build(self, observation: Sequence[float]) -> Sequence[float]: ...

    def record_action(self, action: Sequence[float]) -> None: ...


@dataclass(frozen=True)
class JointLayout:
    """Where the joint positions and velocities sit in an observation (half-open ranges)."""

    q: tuple[int, int]
    qd: tuple[int, int]


class MockReferencePolicy:
    """MOCK reference policy: a PD hold of the zero joint pose, ``a = clip(-kp*q - kd*qd)``.

    Deterministic, CPU-only and stateless. It is not trained and is not a model of any robot.
    """

    def __init__(
        self,
        spec: ReferencePolicySpec,
        layout: JointLayout,
        *,
        kp: float,
        kd: float,
        clip: float,
    ) -> None:
        if not spec.mock:
            raise ValueError("MockReferencePolicy needs a spec with mock=True")
        n_q = layout.q[1] - layout.q[0]
        if n_q != spec.action_len or layout.qd[1] - layout.qd[0] != spec.action_len:
            raise ValueError("joint layout must cover exactly action_len joints")
        if min(layout.q[0], layout.qd[0]) < 0 or max(layout.q[1], layout.qd[1]) > spec.obs_len:
            raise ValueError("joint layout must lie inside the observation")
        for key, value in (("kp", kp), ("kd", kd), ("clip", clip)):
            if not _finite(value):
                raise ValueError(f"mock reference policy {key} must be a finite number")
        if clip <= 0:
            raise ValueError("mock reference policy clip must be positive")
        self._spec, self._layout = spec, layout
        self.kp, self.kd, self.clip = float(kp), float(kd), float(clip)

    @property
    def spec(self) -> ReferencePolicySpec:
        return self._spec

    def reset(self, seed: int) -> None:
        """Nothing to reset: the mock is stateless."""

    def __call__(self, observation: Sequence[float]) -> list[float]:
        q = observation[self._layout.q[0] : self._layout.q[1]]
        qd = observation[self._layout.qd[0] : self._layout.qd[1]]
        c = self.clip
        return [max(-c, min(c, -self.kp * a - self.kd * b)) for a, b in zip(q, qd, strict=True)]


def mock_humanoid_v5() -> MockReferencePolicy:
    """Mock for Gymnasium ``Humanoid-v5`` with the 45-entry observation (position and velocity
    only) used by the ``humanoid-adaptation`` suite: 17 joints, a 0.015 s control step."""
    spec = ReferencePolicySpec(
        name="mock-reference-humanoid-v5",
        obs_len=45,
        action_len=17,
        control_hz=1 / 0.015,
        mock=True,
    )
    return MockReferencePolicy(spec, JointLayout(q=(5, 22), qd=(28, 45)), kp=4.0, kd=0.05, clip=0.4)


def mock_ant_v5() -> MockReferencePolicy:
    """Mock for Gymnasium ``Ant-v5`` with its default 105-entry observation, used by the
    ``locomotion-robustness`` suite: 8 joints, a 0.05 s control step. A posture hold does not
    walk, so it is expected to fail that suite's distance task (a floor, not a baseline)."""
    spec = ReferencePolicySpec(
        name="mock-reference-ant-v5",
        obs_len=105,
        action_len=8,
        control_hz=1 / 0.05,
        mock=True,
    )
    return MockReferencePolicy(spec, JointLayout(q=(5, 13), qd=(19, 27)), kp=1.0, kd=0.1, clip=1.0)


MOCKS_BY_OBS_LEN = {45: mock_humanoid_v5, 105: mock_ant_v5}
"""Mock factories keyed by observation length (the example agent picks one on its first step)."""


class ReferencePolicyAgent:
    """Runs a reference policy as an agent and reports the SAI v0.2 ``escalation_flag``.

    The observation length is checked against the spec: a mismatch means the policy was run on
    the wrong suite, which is an :class:`AgentError`. A non-finite observation, or a policy output
    of the wrong length or with non-finite values, is not passed on. The agent returns a zero
    action instead and sets ``escalation_flag`` for that step (it hands over to a fallback).

    A reference policy is model-free, so no ``world_model`` block is reported, and its traces do
    not meet SAI-WM (docs/sai/world-model-extension.md). No ``confidence`` is reported either.

    ``escalations`` is a lifetime count of fallback steps over every episode this agent ran;
    :meth:`reset` does not clear it (the per-step flag is cleared).

    ``observation_builder`` (optional, additive) sits between the environment and the policy:
    the environment observation must then have the builder's ``input_len`` entries, the builder
    output must have the spec's ``obs_len`` entries, and the builder is reset with the agent and
    told every action the agent returns. Without a builder nothing changes. If the environment
    observation is non-finite, the agent falls back before calling the builder, so
    ``build`` is skipped for that step: any builder state advanced in ``build`` (for example a
    gait clock) pauses for that step, while ``record_action`` still receives the zero action.
    """

    def __init__(
        self, policy: ReferencePolicy, *, observation_builder: ObservationBuilder | None = None
    ) -> None:
        self.policy = policy
        self.spec = policy.spec
        if observation_builder is not None and observation_builder.output_len != self.spec.obs_len:
            raise ValueError(
                f"observation builder outputs {observation_builder.output_len} entries, "
                f"{self.spec.name} expects {self.spec.obs_len}"
            )
        self.observation_builder = observation_builder
        self._escalate = False
        self.escalations = 0

    def reset(self, seed: int) -> None:
        self._escalate = False
        if self.observation_builder is not None:
            self.observation_builder.reset(seed)
        self.policy.reset(seed)

    def act(self, observation: Sequence[float]) -> list[float]:
        builder = self.observation_builder
        expected = builder.input_len if builder is not None else self.spec.obs_len
        if len(observation) != expected:
            raise AgentError(
                f"{self.spec.name} expects {expected} observation entries, got {len(observation)}"
            )
        zero = [0.0] * self.spec.action_len
        if not all(_finite(v) for v in observation):
            return self._fallback(zero)
        if builder is not None:
            observation = list(builder.build(observation))
            if len(observation) != self.spec.obs_len:
                raise AgentError(
                    f"{self.spec.name} observation builder returned {len(observation)} entries, "
                    f"expected {self.spec.obs_len}"
                )
            if not all(_finite(v) for v in observation):
                return self._fallback(zero)
        action = list(self.policy(observation))
        if len(action) != self.spec.action_len or not all(_finite(v) for v in action):
            return self._fallback(zero)
        self._escalate = False
        return self._record([float(v) for v in action])

    def _fallback(self, zero: list[float]) -> list[float]:
        self._escalate = True
        self.escalations += 1
        return self._record(zero)

    def _record(self, action: list[float]) -> list[float]:
        if self.observation_builder is not None:
            self.observation_builder.record_action(action)
        return action

    def sai_extension(self) -> Mapping[str, Any]:
        """SAI v0.2 fields for the last action: only ``escalation_flag``."""
        return {"escalation_flag": self._escalate}


def _finite(value: Any) -> bool:
    """A finite real number (numpy scalars included); bools and strings are not numbers here."""
    if isinstance(value, bool | str | bytes):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False

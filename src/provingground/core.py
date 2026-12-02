"""Core abstractions (Phase 1 skeleton: interfaces only, implemented in Phase 2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

Observation = Any
Action = Any


@runtime_checkable
class Agent(Protocol):
    """Anything that maps observations to actions. Adapters: gymnasium-policy, http-agent,
    llm-tool-agent (OpenAI-compatible), or a plugin."""

    name: str

    def reset(self, seed: int) -> None: ...

    def act(self, observation: Observation) -> Action: ...


class Environment(ABC):
    """A simulation or tool sandbox. Adapters: Gymnasium, MuJoCo, PyBullet (Isaac Lab optional)."""

    name: str
    version: str

    @abstractmethod
    def reset(self, seed: int) -> Observation: ...

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        """Return (observation, reward, done, info). `info` carries safety events."""


@dataclass(frozen=True)
class Scenario:
    name: str
    environment: str
    episodes: int
    max_steps: int
    perturbations: Sequence[str] = field(default_factory=tuple)
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Suite:
    """Versioned, seeded set of scenarios loaded from YAML."""

    name: str
    version: str
    seed: int
    scenarios: Sequence[Scenario]
    thresholds: Mapping[str, float] = field(default_factory=dict)


class Metric(ABC):
    name: str

    @abstractmethod
    def update(self, step_info: Mapping[str, Any]) -> None: ...

    @abstractmethod
    def result(self) -> Mapping[str, Any]: ...


class Judge(ABC):
    """Decides success/violations for an episode. Rule-based by default; LLM-judge optional."""

    kind: str

    @abstractmethod
    def judge(self, transcript: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]: ...


class Backend(ABC):
    """Where episodes execute: local, docker, remote. `quantum` exists only as a stub (ADR-0008)."""

    name: str

    @abstractmethod
    def run(self, agent: Agent, suite: Suite) -> Mapping[str, Any]:
        """Run the suite and return a Scorecard dict that validates against the v0 schema."""


class QuantumBackend(Backend):
    """Interface placeholder for future quantum execution backends. Not implemented in v1."""

    name = "quantum-stub"

    def run(self, agent: Agent, suite: Suite) -> Mapping[str, Any]:
        raise NotImplementedError("Quantum backends are on the roadmap; see docs/adr/0008.")

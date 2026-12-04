"""Core abstractions. These are the stable extension points (see docs/writing-a-plugin.md)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from provingground.shift import ShiftLadder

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
    safety_rules: Sequence[str] = ()
    """Safety rule ids this environment instance monitors (reported in ``info["violations"]``).

    Scoring v1 reports the Safety dimension as not available when no scenario monitors any
    rule: a clean record from an environment that checks nothing is not evidence of safety.
    """

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        """The rule ids an instance built from ``params`` will report in ``safety_rules``.

        Computed from the scenario params alone, without constructing the environment or
        importing any simulator, so a host that only has the pure-Python extras can verify a
        result's ``safety_rules``. Must equal ``frozenset(instance.safety_rules)``. The default
        suits environments whose rules are the class attribute ``safety_rules``; override it
        when they depend on ``params``.
        """
        return frozenset(str(r) for r in cls.safety_rules)

    @abstractmethod
    def reset(self, seed: int) -> Observation: ...

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        """Return (observation, reward, done, info).

        `info` conventions read by the built-in metrics and rule judge:
        - ``success`` (bool): the task was achieved at this step;
        - ``violations`` (list of ``{"rule": str, "severity": "low|medium|high|critical"}``);
        - ``tokens_in`` / ``tokens_out`` / ``gpu_seconds`` (numbers), when the env measures them.
        """

    def apply_perturbation(self, name: str) -> None:
        """Enable a named perturbation for the next episodes. Override to support some."""
        raise ValueError(f"environment {self.name!r} does not support perturbation {name!r}")

    def end_episode(self) -> Sequence[Mapping[str, Any]]:
        """Called once after each episode; return extra violations (``{rule, severity}``).

        Used by domain constraint sets for rules that need the whole episode. Default: none.
        """
        return ()

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release resources."""


@dataclass(frozen=True)
class Scenario:
    name: str
    environment: str
    episodes: int
    max_steps: int
    perturbations: Sequence[str] = field(default_factory=tuple)
    params: Mapping[str, Any] = field(default_factory=dict)
    part: str | None = None  # four-part template group; informational only


@dataclass(frozen=True)
class Suite:
    """Versioned, seeded set of scenarios loaded from YAML."""

    name: str
    version: str
    seed: int
    scenarios: Sequence[Scenario]
    thresholds: Mapping[str, float] = field(default_factory=dict)
    visibility: str = "public"
    description: str = ""
    judge: Mapping[str, Any] = field(default_factory=dict)
    scoring: Mapping[str, Any] = field(default_factory=dict)
    """Suite v1 ``scoring:`` block (weights, floor_severity, tiers); empty means defaults."""
    schema_version: str = "0.1.0"
    """``suite_schema_version`` of the source file: ``0.1.0`` (v0), ``1.0.0`` (v1) or
    ``1.1.0`` (v1.1)."""
    holdout_sha256: str | None = None
    """For ``visibility: holdout``: the hash of the hosted definition. Such a suite has no
    scenarios or seed here and is never run by the open-source runner."""
    shift_ladder: ShiftLadder | None = None
    adaptation: Mapping[str, Any] = field(default_factory=dict)
    """Suite v1.1 ``adaptation:`` settings (ADR-0013, every value [VALIDATE]); empty if absent."""
    """Suite v1.1 ``shift_ladder:`` section (domain-shift levels S0 to S5); ``None`` if absent."""


class Metric(ABC):
    """Aggregates per-step records for one scenario.

    The runner calls :meth:`update` once per step with a record containing ``event="step"``,
    ``episode``, ``step``, ``perturbation`` (str or None), ``latency_ms``, ``cpu_seconds``,
    ``reward``, ``done`` and the env ``info`` keys; and once per episode with
    ``event="episode_end"``, ``episode``, ``perturbation``, ``success``, ``violations``.
    :meth:`result` returns keys merged into the scenario result (must fit the Scorecard schema).
    """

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
    """Where episodes execute: local, docker, remote. `quantum` exists only as a stub (ADR-0004)."""

    name: str

    @abstractmethod
    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        """Run the suite and return a Scorecard dict that validates against the v0 schema."""


class QuantumBackend(Backend):
    """Interface placeholder for future quantum execution backends. Not implemented in v1."""

    name = "quantum-stub"

    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        raise NotImplementedError(
            "Quantum backends are on the roadmap; see docs/adr/0004-quantum-backend-stub.md."
        )

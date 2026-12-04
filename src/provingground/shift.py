"""Domain-shift ladder (S0 to S5): the same task under conditions that move from nominal
simulation towards the real world.

A suite v1.1 ``shift_ladder:`` section lists the levels it runs, in order, and for each level
the perturbations (ids plus parameters) the harness applies to the environment. The runner
runs every ladder scenario at every level with the same **environment** seeds as the nominal
run (a paired design: only the conditions change) while the agent gets blinded reset seeds in
a nonce-permuted order, and records per-level results in ``results[].shift_levels`` of
Scorecard v1.1.

The level, perturbation ids and sampled values of an episode (its :class:`ShiftContext`) are
written by the harness into results and SAI traces only. They are never passed to the agent:
not in observations, not in the seed, not in any adapter payload (see
``tests/test_shift_leakage.py``).

Which shifts belong at which level is a suite author's judgement; the categories below are
descriptive and are not checked. How results per level are scored is not defined yet [TBD]:
v0.4 records them as evidence only (docs/scoring.md, "Domain-shift ladder").
"""

from __future__ import annotations

import itertools
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "SAMPLE_KEY",
    "SHIFT_CONTEXT_KEY",
    "ShiftContext",
    "ShiftLadder",
    "ShiftLadderError",
    "ShiftLevel",
    "ShiftLevelSpec",
    "ShiftPerturbation",
    "parse_shift_ladder",
]

SHIFT_CONTEXT_KEY = "shift_context"
"""Key under which the harness records a :class:`ShiftContext` (results, trace payloads)."""

SAMPLE_KEY = "$sample"
"""A parameter value ``{"$sample": {"uniform": [lo, hi]}}`` (float),
``{"$sample": {"integer": [lo, hi]}}`` (integer, both ends included) or
``{"$sample": {"choice": [...]}}`` is drawn by the harness once per episode, deterministically
from the run seed."""

MAX_PERTURBATIONS_PER_LEVEL = 32


class ShiftLadderError(ValueError):
    """The ``shift_ladder`` section is inconsistent (beyond what the JSON Schema checks)."""


class ShiftLevel(StrEnum):
    """Domain-shift levels, from nominal simulation (S0) to real or partner hardware (S5)."""

    S0 = "S0"
    S1 = "S1"
    S2 = "S2"
    S3 = "S3"
    S4 = "S4"
    S5 = "S5"

    @property
    def rank(self) -> int:
        return int(self.value[1:])

    @property
    def label(self) -> str:
        return _TITLES[self]

    @property
    def examples(self) -> str:
        return _EXAMPLES[self]

    @property
    def needs_hardware(self) -> bool:
        """S5 drives real or partner hardware through the hardware bridge."""
        return self is ShiftLevel.S5


_TITLES = {
    ShiftLevel.S0: "nominal simulation",
    ShiftLevel.S1: "parameter randomisation",
    ShiftLevel.S2: "sensor realism",
    ShiftLevel.S3: "dynamics mismatch",
    ShiftLevel.S4: "held-out simulated world",
    ShiftLevel.S5: "real or partner hardware (via the hardware bridge)",
}
_EXAMPLES = {
    ShiftLevel.S0: "the scenario as written, no perturbation",
    ShiftLevel.S1: "friction, mass, lighting",
    ShiftLevel.S2: "noise, blur, dropout, latency",
    ShiftLevel.S3: "actuator lag, compliance, unmodelled contact",
    ShiftLevel.S4: "a world or layout the agent was not developed on",
    ShiftLevel.S5: "a physical cell driven through a HardwareBridge plugin (optional)",
}
# Levels that may run a different registered environment than the scenario's.
ENVIRONMENT_OVERRIDE_LEVELS = frozenset({ShiftLevel.S4, ShiftLevel.S5})


@dataclass(frozen=True)
class ShiftPerturbation:
    """One perturbation of a level.

    ``kind="env"`` (default): the harness calls ``env.apply_perturbation(id)`` after building
    the environment with ``params`` merged into the scenario params. ``kind="params"``: the
    id is a label; only the parameter overrides apply.
    """

    id: str
    params: Mapping[str, Any] = field(default_factory=dict)
    kind: str = "env"


@dataclass(frozen=True)
class ShiftLevelSpec:
    level: ShiftLevel
    perturbations: tuple[ShiftPerturbation, ...] = ()
    environment: str | None = None
    """Registered environment id for this level (S4 and S5 only); default: the scenario's."""
    description: str = ""

    @property
    def perturbation_ids(self) -> tuple[str, ...]:
        return tuple(p.id for p in self.perturbations)

    @property
    def samples(self) -> bool:
        """True if any parameter is drawn per episode (``$sample``)."""
        return any(_is_sample(v) for p in self.perturbations for v in p.params.values())

    def overrides(self, rng: random.Random | None = None) -> dict[str, Any]:
        """The parameter overrides of this level; ``$sample`` values drawn from ``rng``."""
        return self.draw(rng)[0]

    def draw(self, rng: random.Random | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        """``(overrides, sampled)``: all overrides, and the values drawn for ``$sample`` keys."""
        out: dict[str, Any] = {}
        sampled: dict[str, Any] = {}
        for p in self.perturbations:
            for key, value in p.params.items():
                if _is_sample(value):
                    out[key] = sampled[key] = _draw(value, rng)
                else:
                    out[key] = value
        return out, sampled

    def env_params(
        self, base: Mapping[str, Any], rng: random.Random | None = None
    ) -> dict[str, Any]:
        """Scenario params with this level's overrides applied (shallow, per top-level key)."""
        return {**dict(base), **self.overrides(rng)}

    def context(self, sampled: Mapping[str, Any] | None = None) -> ShiftContext:
        return ShiftContext(self.level, self.perturbation_ids, dict(sampled or {}))


@dataclass(frozen=True)
class ShiftLadder:
    levels: tuple[ShiftLevelSpec, ...]
    scenarios: tuple[str, ...] | None = None
    """Scenario names the ladder applies to; ``None`` means every scenario."""

    def applies_to(self, scenario: str) -> bool:
        return self.scenarios is None or scenario in self.scenarios

    @property
    def level_names(self) -> list[str]:
        return [str(s.level) for s in self.levels]


@dataclass(frozen=True)
class ShiftContext:
    """What the harness knows about an episode's shift. Never shown to the agent."""

    level: ShiftLevel
    perturbation_ids: tuple[str, ...] = ()
    sampled_params: Mapping[str, Any] = field(default_factory=dict)
    """Values drawn for ``$sample`` parameters in this episode (empty if none)."""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "level": str(self.level),
            "perturbation_ids": list(self.perturbation_ids),
        }
        if self.sampled_params:
            out["sampled_params"] = dict(self.sampled_params)
        return out


def _is_sample(value: object) -> bool:
    return isinstance(value, Mapping) and set(value) == {SAMPLE_KEY}


def _number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _check_sample(where: str, value: Mapping[str, Any]) -> None:
    spec = value[SAMPLE_KEY]
    if not isinstance(spec, Mapping) or len(spec) != 1:
        raise ShiftLadderError(f"{where}: $sample needs exactly one of uniform, integer, choice")
    ((kind, arg),) = spec.items()
    if kind == "uniform":
        if not (isinstance(arg, list) and len(arg) == 2 and all(_number(v) for v in arg)):
            raise ShiftLadderError(f"{where}: $sample.uniform needs [low, high] numbers")
        if arg[0] > arg[1]:
            raise ShiftLadderError(f"{where}: $sample.uniform low is above high")
    elif kind == "integer":
        if not (
            isinstance(arg, list)
            and len(arg) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in arg)
        ):
            raise ShiftLadderError(f"{where}: $sample.integer needs [low, high] integers")
        if arg[0] > arg[1]:
            raise ShiftLadderError(f"{where}: $sample.integer low is above high")
    elif kind == "choice":
        if not (isinstance(arg, list) and arg):
            raise ShiftLadderError(f"{where}: $sample.choice needs a non-empty list")
        for i, item in enumerate(arg):
            problem = sample_value_problem(item)
            if problem:
                raise ShiftLadderError(f"{where}: $sample.choice[{i}] {problem}")
    else:
        raise ShiftLadderError(f"{where}: unknown $sample kind {kind!r}")


SAMPLE_VALUE_SCHEMA_REF = "sample_value"
"""Name of the one shared JSON-Schema definition of a sampled value: ``$defs/sample_value`` in
both ``schemas/sai/v0.2/message.schema.json`` (where traces record ``sampled_params``) and
``schema/suite.v1.1.schema.json`` (where suites declare ``$sample.choice``). A test keeps the two
copies identical; :func:`sample_value_problem` validates against the SAI one."""


def sample_value_problem(value: Any) -> str | None:
    """Why ``value`` cannot be a sampled parameter value, or None if it can."""
    import jsonschema

    from provingground.sai.schemas import load_message_schema

    schema = load_message_schema("0.2")
    sub = {"$ref": f"#/$defs/{SAMPLE_VALUE_SCHEMA_REF}", "$defs": schema["$defs"]}
    if jsonschema.Draft202012Validator(sub).is_valid(value):
        return None
    return (
        "must be a scalar, a string of at most 256 characters, or a list (at most two levels, "
        "64 items each) of those"
    )


def _draw(value: Mapping[str, Any], rng: random.Random | None) -> Any:
    if rng is None:
        raise ShiftLadderError("a sampled parameter needs a random source")
    ((kind, arg),) = value[SAMPLE_KEY].items()
    if kind == "uniform":
        return rng.uniform(float(arg[0]), float(arg[1]))
    if kind == "integer":
        return rng.randint(int(arg[0]), int(arg[1]))
    return arg[rng.randrange(len(arg))]


def parse_shift_ladder(data: Mapping[str, Any], scenario_names: Sequence[str] = ()) -> ShiftLadder:
    """Build a :class:`ShiftLadder` from a schema-valid ``shift_ladder`` mapping.

    Checks what the schema cannot: levels strictly increase and start at S0; S0 has no
    perturbations and no environment override; every other level changes something; ids are
    unique within a level; two perturbations of a level do not set the same parameter;
    ``environment`` only on S4 or S5 and required on S5; ``$sample`` values are well formed;
    ``scenarios`` name existing scenarios.
    """
    specs: list[ShiftLevelSpec] = []
    for i, raw in enumerate(data["levels"]):
        level = ShiftLevel(raw["level"])
        where = f"shift_ladder.levels[{i}] ({level})"
        perts: list[ShiftPerturbation] = []
        owners: dict[str, str] = {}
        for p in raw.get("perturbations", ()):
            params = dict(p.get("params", {}))
            for key, value in params.items():
                if key in owners:
                    raise ShiftLadderError(
                        f"{where}: parameter {key!r} set by both {owners[key]!r} and {p['id']!r}"
                    )
                owners[key] = p["id"]
                if _is_sample(value):
                    _check_sample(f"{where}.{p['id']}.{key}", value)
            perts.append(ShiftPerturbation(p["id"], params, p.get("kind", "env")))
        ids = [p.id for p in perts]
        if len(set(ids)) != len(ids):
            raise ShiftLadderError(f"{where}: perturbation ids must be unique within a level")
        env = raw.get("environment")
        if env is not None and level not in ENVIRONMENT_OVERRIDE_LEVELS:
            raise ShiftLadderError(f"{where}: environment may be set on S4 and S5 only")
        if level is ShiftLevel.S5 and env is None:
            raise ShiftLadderError(f"{where}: S5 needs the hardware-bridge environment to use")
        if level is ShiftLevel.S0 and perts:
            raise ShiftLadderError(f"{where}: S0 is the nominal simulation, no perturbations")
        if level is not ShiftLevel.S0 and not perts and env is None:
            raise ShiftLadderError(f"{where}: a level above S0 must change something")
        specs.append(ShiftLevelSpec(level, tuple(perts), env, str(raw.get("description", ""))))
    ranks = [s.level.rank for s in specs]
    if not ranks or ranks[0] != 0:
        raise ShiftLadderError("shift_ladder.levels must start with S0 (the nominal baseline)")
    if any(b <= a for a, b in itertools.pairwise(ranks)):
        raise ShiftLadderError("shift_ladder.levels must be in increasing order, no repeats")
    scenarios = data.get("scenarios")
    if scenarios is not None:
        unknown = sorted(set(scenarios) - set(scenario_names))
        if unknown:
            raise ShiftLadderError(f"shift_ladder.scenarios names unknown scenarios: {unknown}")
        scenarios = tuple(scenarios)
    return ShiftLadder(tuple(specs), scenarios)

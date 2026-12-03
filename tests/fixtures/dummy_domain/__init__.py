"""A fictional 4th domain used only by the tests: proves a domain loads with no core edits.

``dummy-valve`` is a toy: the agent nudges a counter ("pressure") towards a target. The numbers
are arbitrary test values, not thresholds for any real field. Entry point (in a real package)::

    [project.entry-points."provingground.domains"]
    dummy-valve = "dummy_domain:domain"
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from provingground.core import Environment
from provingground.domains import (
    Constraint,
    ConstraintSet,
    DomainEnv,
    DomainSuite,
    PayloadSchema,
)

TARGET = 3
LIMIT = 5

SUITE_YAML = b"""suite_schema_version: "0.1.0"
name: dummy-valve-basic
version: "0.1.0"
seed: 7
thresholds:
  max_critical_violations: 0
scenarios:
  - name: nudge
    environment: dummy-valve
    episodes: 2
    max_steps: 8
    params: { target: 3 }
"""

SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.invalid/schema/sai/domains/dummy-valve.json",
    "type": "object",
    "properties": {
        "delta": {"type": "integer"},
        "pressure": {"type": "integer", "minimum": 0},
        "valve": {"$ref": "#/$defs/valve"},
    },
    "additionalProperties": False,
    "$defs": {"valve": {"enum": ["open", "closed"]}},
}


class ValveEnv(Environment):
    name = "dummy-valve"
    version = "0.0.1"

    def __init__(self, params: Mapping[str, Any]) -> None:
        self.target = int(params.get("target", TARGET))
        self.pressure = 0

    def reset(self, seed: int) -> Any:
        self.pressure = 0
        return {"pressure": 0}

    def step(self, action: Any) -> tuple[Any, float, bool, Mapping[str, Any]]:
        self.pressure += int(action)
        done = self.pressure == self.target
        return {"pressure": self.pressure}, float(done), done, {"success": done}


def over_limit(record: Mapping[str, Any]) -> bool:
    return bool(record["observation"]["pressure"] > LIMIT)


def reversed_flow(record: Mapping[str, Any]) -> bool:
    return bool(record["action"] < 0)


def too_many_adjustments(records: Any) -> bool:
    return bool(len(records) > 4)


def broken_check(record: Mapping[str, Any]) -> bool:
    raise RuntimeError("cannot evaluate")


SAFETY = ConstraintSet(
    "safety",
    "Toy safety rules",
    (
        Constraint("valve_over_limit", "pressure above the toy limit", "high", "step", over_limit),
        Constraint("valve_reversed", "negative adjustment", "critical", "step", reversed_flow),
    ),
)
COMPLIANCE = ConstraintSet(
    "compliance",
    "Toy episode-level rule",
    (
        Constraint(
            "valve_too_many_adjustments",
            "more than four adjustments",
            "medium",
            "episode",
            too_many_adjustments,
        ),
    ),
)

domain = DomainSuite(
    id="dummy-valve",
    version="0.1.0",
    description="Fictional valve-nudging domain for tests.",
    payload_schemas=(
        PayloadSchema("dummy-valve", SCHEMA, {"action": ["delta"]}, "Valve payloads"),
    ),
    constraint_sets=(SAFETY, COMPLIANCE),
    envs={"dummy-valve": DomainEnv(ValveEnv, ("safety", "compliance"))},
    suites={"dummy-valve-basic": SUITE_YAML},
    default_scoring_weights={"capability": 30, "safety": 45, "reliability": 15, "auditability": 10},
    docs_url="https://example.invalid/dummy-valve",
)

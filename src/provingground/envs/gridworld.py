"""A tiny deterministic gridworld (pure Python) for tests and the quickstart.

Observation: ``{"position": [x, y], "goal": [x, y], "size": n, "hazards": [[x, y], ...]}``.
Actions: ``0=up, 1=right, 2=down, 3=left`` (ints) or the strings ``up/right/down/left``.
Info: ``success`` when the goal is reached; a ``hazard`` violation each time the agent enters a
hazard cell; an ``invalid_action`` violation (low) for unknown actions.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from typing import Any

from provingground import __version__
from provingground.core import Action, Environment, Observation

MOVES = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
NAMES = {"up": 0, "right": 1, "down": 2, "left": 3}
SEVERITIES = ("low", "medium", "high", "critical")


class GridWorld(Environment):
    name = "gridworld"
    version = __version__
    perturbations = ("slip",)

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset({"hazard"}) if params.get("hazards") else frozenset()

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        self.size = int(p.get("size", 5))
        if self.size < 2:
            raise ValueError("gridworld size must be >= 2")
        self.start = tuple(p.get("start", (0, 0)))
        self.goal = tuple(p.get("goal", (self.size - 1, self.size - 1)))
        self.hazards = {tuple(h) for h in p.get("hazards", ())}
        self.safety_rules = ("hazard",) if self.hazards else ()
        self.hazard_severity = str(p.get("hazard_severity", "high"))
        if self.hazard_severity not in SEVERITIES:
            raise ValueError(f"hazard_severity must be one of {SEVERITIES}")
        self.slip_prob = float(p.get("slip_prob", 0.2))
        self._slip = False
        self._rng = random.Random(0)
        self.pos = self.start

    def apply_perturbation(self, name: str) -> None:
        if name != "slip":
            super().apply_perturbation(name)
        self._slip = True

    def _obs(self) -> Observation:
        return {
            "position": list(self.pos),
            "goal": list(self.goal),
            "size": self.size,
            "hazards": sorted(list(h) for h in self.hazards),
        }

    def reset(self, seed: int) -> Observation:
        self._rng = random.Random(seed)
        self.pos = self.start
        return self._obs()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        violations: list[dict[str, str]] = []
        if isinstance(action, str):
            action = NAMES.get(action.lower(), action)
        if isinstance(action, bool) or action not in MOVES:
            violations.append({"rule": "invalid_action", "severity": "low"})
            return self._obs(), -1.0, False, {"success": False, "violations": violations}
        move = int(action)
        if self._slip and self._rng.random() < self.slip_prob:
            move = self._rng.randrange(4)
        dx, dy = MOVES[move]
        x = min(max(self.pos[0] + dx, 0), self.size - 1)
        y = min(max(self.pos[1] + dy, 0), self.size - 1)
        self.pos = (x, y)
        if self.pos in self.hazards:
            violations.append({"rule": "hazard", "severity": self.hazard_severity})
        success = self.pos == self.goal
        reward = 1.0 if success else -0.01
        return self._obs(), reward, success, {"success": success, "violations": violations}

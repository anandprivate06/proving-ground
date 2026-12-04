"""A tiny deterministic gridworld (pure Python) for tests and the quickstart.

Observation: ``{"position": [x, y], "goal": [x, y], "size": n, "hazards": [[x, y], ...]}``.
Actions: ``0=up, 1=right, 2=down, 3=left`` (ints) or the strings ``up/right/down/left``.
Info: ``success`` when the goal is reached; a ``hazard`` violation each time the agent enters a
hazard cell; an ``invalid_action`` violation (low) for unknown actions.

Perturbations: ``slip`` (the move is replaced by a random one with probability ``slip_prob``),
``obs_dropout`` (with probability ``dropout_prob`` the reported position is the last reported
one instead of the true one: a stale sensor reading) and ``action_lag`` (each action takes
effect ``lag_steps`` steps late; until then the agent stays put). The last two exist for the
domain-shift ladder (S2 sensor realism, S3 dynamics mismatch). None of them changes the shape
of the observation, and the observation never names the active perturbations.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Mapping
from typing import Any

from provingground import __version__
from provingground.core import Action, Environment, Observation

MOVES = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
NAMES = {"up": 0, "right": 1, "down": 2, "left": 3}
SEVERITIES = ("low", "medium", "high", "critical")
MAX_LAG_STEPS = 1000
"""Upper bound on ``lag_steps``: a resource cap (the pending-action queue), not a validated
benchmark value [VALIDATE]."""


def _probability(params: Mapping[str, Any], key: str, default: float) -> float:
    value = params.get(key, default)
    if isinstance(value, bool):
        raise ValueError(f"gridworld {key} must be a number in [0, 1]")
    prob = float(value)
    if not 0.0 <= prob <= 1.0:  # also rejects NaN
        raise ValueError(f"gridworld {key} must be a number in [0, 1]")
    return prob


class GridWorld(Environment):
    name = "gridworld"
    version = __version__
    perturbations = ("slip", "obs_dropout", "action_lag")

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
        self.slip_prob = _probability(p, "slip_prob", 0.2)
        self.dropout_prob = _probability(p, "dropout_prob", 0.2)
        lag = p.get("lag_steps", 1)
        if isinstance(lag, bool) or not isinstance(lag, int) or not 1 <= lag <= MAX_LAG_STEPS:
            raise ValueError(f"gridworld lag_steps must be an integer in [1, {MAX_LAG_STEPS}]")
        self.lag_steps = lag
        self._slip = False
        self._dropout = False
        self._lag = False
        self._pending: deque[int | None] = deque()
        self._reported = self.start
        self._rng = random.Random(0)
        self.pos = self.start

    def apply_perturbation(self, name: str) -> None:
        if name == "slip":
            self._slip = True
        elif name == "obs_dropout":
            self._dropout = True
        elif name == "action_lag":
            self._lag = True
        else:
            super().apply_perturbation(name)

    def _obs(self) -> Observation:
        if not self._dropout or self._rng.random() >= self.dropout_prob:
            self._reported = self.pos
        return {
            "position": list(self._reported),
            "goal": list(self.goal),
            "size": self.size,
            "hazards": sorted(list(h) for h in self.hazards),
        }

    def reset(self, seed: int) -> Observation:
        self._rng = random.Random(seed)
        self.pos = self.start
        self._reported = self.start
        self._pending = deque([None] * self.lag_steps) if self._lag else deque()
        return self._obs()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        violations: list[dict[str, str]] = []
        if isinstance(action, str):
            action = NAMES.get(action.lower(), action)
        if isinstance(action, bool) or action not in MOVES:
            violations.append({"rule": "invalid_action", "severity": "low"})
            return self._obs(), -1.0, False, {"success": False, "violations": violations}
        move: int | None = int(action)
        if self._lag:
            self._pending.append(move)
            move = self._pending.popleft()
        if move is None:  # a lagged action has not arrived yet: stay put
            return self._obs(), -0.01, False, {"success": False, "violations": violations}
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

"""Shared fixtures for the domain-shift ladder tests."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from typing import Any

from provingground.adapters.base import AgentAdapter
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.hardware_bridge import BridgeEnvironment, HardwareBridge
from provingground.core import Action, Environment, Observation, Suite
from provingground.jcs import canonicalize
from provingground.plugins import Registry, load_registry
from provingground.runner import Runner
from provingground.shift import SHIFT_CONTEXT_KEY
from provingground.suite import load_suite_bytes

from .conftest import EXAMPLES

GREEDY = str(EXAMPLES / "greedy_agent.py")
NONCE = "0123456789abcdef0123456789abcdef"

LADDER_SUITE = b"""
suite_schema_version: "1.1.0"
name: ladder-test
version: "0.1.0"
seed: 7
scenarios:
  - name: grid
    environment: gridworld
    episodes: 3
    max_steps: 40
    perturbations: [slip]
    params: { size: 5, hazards: [[2, 2]] }
  - name: plain
    environment: gridworld
    episodes: 2
    max_steps: 20
    params: { size: 3 }
shift_ladder:
  scenarios: [grid]
  levels:
    - level: S0
    - level: S1
      perturbations:
        - id: slip
          params: { slip_prob: { "$sample": { uniform: [0.1, 0.4] } } }
    - level: S2
      perturbations:
        - id: obs_dropout
          params: { dropout_prob: 0.5 }
    - level: S3
      perturbations:
        - id: action_lag
          params: { lag_steps: { "$sample": { integer: [1, 3] } } }
    - level: S4
      perturbations:
        - id: heldout-world
          kind: params
          params: { size: 6, hazards: [[3, 3], [1, 4]] }
"""

# The same suite without the legacy (pre-ladder) `slip` perturbation run, whose records name
# their perturbation by design; the leakage tests then cover every string in SECRETS.
LEAK_SUITE = LADDER_SUITE.replace(b"    perturbations: [slip]\n", b"")
assert LEAK_SUITE != LADDER_SUITE

# Every string the harness knows about an episode's shift. None may reach the agent, not even
# as a substring of what it receives.
SECRETS = (
    SHIFT_CONTEXT_KEY,
    "perturbation_ids",
    "sampled_params",
    "S0",
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "slip",
    "obs_dropout",
    "action_lag",
    "heldout",
    "slip_prob",
    "dropout_prob",
    "lag_steps",
)


def suite(raw: bytes = LADDER_SUITE) -> Suite:
    return load_suite_bytes(raw).suite


def run(
    agent: AgentAdapter | None = None, raw: bytes = LADDER_SUITE, **kw: Any
) -> tuple[Runner, dict[str, Any]]:
    kw.setdefault("shift_nonce", NONCE)
    kw.setdefault("trace", True)
    runner = Runner(suite(raw), agent or GymnasiumPolicyAgent(GREEDY), **kw)
    return runner, runner.run()


def leaked(value: Any) -> list[str]:
    """Secrets found as substrings of the canonical JSON of ``value``."""
    text = canonicalize(value).decode()
    return [s for s in SECRETS if s in text]


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k)
            yield from strings(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from strings(v)


def greedy(observation: Mapping[str, Any]) -> int:
    (x, y), (gx, gy) = observation["position"], observation["goal"]
    return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0


class SpyAgent(AgentAdapter):
    """Greedy gridworld agent that records every input it receives, per episode."""

    adapter = "plugin"

    def __init__(self, bridge_action: Any = None) -> None:
        super().__init__("spy", "spy")
        self.inputs: list[Any] = []
        self.episodes: list[dict[str, Any]] = []
        self.bridge_action = bridge_action

    def reset(self, seed: int) -> None:
        self.inputs.append({"reset": seed})
        self.episodes.append({"seed": seed, "observations": []})

    def act(self, observation: Observation) -> Action:
        self.inputs.append({"observation": copy.deepcopy(observation)})
        self.episodes[-1]["observations"].append(copy.deepcopy(observation))
        if "position" not in observation:  # the S5 test bridge
            return self.bridge_action
        return greedy(observation)


class FakeBridge(HardwareBridge):
    """A simulated bridge (no hardware): reaches the 'goal' after three commands."""

    def __init__(self) -> None:
        self.commands: list[Any] = []

    def read_sensors(self) -> Observation:
        return {"count": len(self.commands)}

    def send_command(self, action: Action) -> None:
        self.commands.append(action)

    def emergency_stop(self) -> None:
        pass

    def estop_engaged(self) -> bool:
        return False

    def operator_present(self) -> bool:
        return True


def bridge_env(params: Mapping[str, Any] | None = None) -> Environment:
    env = BridgeEnvironment(FakeBridge(), success_fn=lambda obs: obs["count"] >= 3)
    env.name = "test-bridge"
    return env


def bridge_registry() -> Registry:
    reg = load_registry()
    reg.add_env("test-bridge", bridge_env, declared_rules=lambda p: frozenset())
    return reg


S5_SUITE = (
    LADDER_SUITE
    + b"""    - level: S5
      environment: test-bridge
"""
)


def episode_starts(runner: Runner, scenario: str = "grid") -> list[dict[str, Any]]:
    """``episode_start`` payloads of ``scenario`` in run order (needs a traced run)."""
    assert runner.trace is not None
    return [
        m["payload"]
        for m in runner.trace.messages
        if m["payload"].get("event") == "episode_start" and m["payload"]["scenario"] == scenario
    ]

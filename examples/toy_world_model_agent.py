"""Toy world-model reference agent (ADR-0015): a test fixture, not a strong policy.

A small learned dynamics model (a bootstrap ensemble of ridge regressions) fitted on a seeded
random rollout of the nominal environment, plus a sampling-based MPC planner (CEM) on top.
It reports a heuristic, uncalibrated ``model_uncertainty`` (and no ``confidence``), and can
adapt online.
Works on the ``gridworld`` and ``mujoco-pick-place`` environments (the latter needs the
``mujoco`` extra); the task is chosen from the first observation.

Run it as a world-model agent (``model_uncertainty`` reaches the runner and the trace; in-process
only, so only on a machine where running this file is safe)::

    pg run gridworld-demo --adapter world-model --agent examples/toy_world_model_agent.py
    pg run manipulation-basic --adapter world-model --agent examples/toy_world_model_agent.py

or as a plain policy (``--adapter gymnasium-policy``, the default): the module-level
``reset(seed)`` and ``act(obs)`` below wrap the same agent, but no metadata is reported.

Set the mode with ``MODE`` (``frozen``, ``online`` or ``few_shot``). Limits: see
docs/world-model-agents.md. Needs numpy.
"""

from __future__ import annotations

from provingground.adapters.toy_world_model import LazyToyWorldModelAgent
from provingground.adapters.world_model import AdaptationMode, WorldModelAdapter

MODE = AdaptationMode.ONLINE
SEED = 0


def make_agent() -> LazyToyWorldModelAgent:
    return LazyToyWorldModelAgent(mode=MODE, seed=SEED, name="toy-world-model")


_adapter: WorldModelAdapter | None = None


def reset(seed: int) -> None:
    global _adapter
    if _adapter is None:
        _adapter = WorldModelAdapter(make_agent())
    _adapter.reset(seed)


def act(obs: object) -> object:
    if _adapter is None:
        reset(0)
    assert _adapter is not None
    return _adapter.act(obs)

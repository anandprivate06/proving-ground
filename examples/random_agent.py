"""A random gridworld policy for the quickstart.

Run: `pg run gridworld-demo --agent examples/random_agent.py`.

A gymnasium-policy agent is any Python file exposing `act(obs)` and optionally `reset(seed)`.
"""

import random

_rng = random.Random(0)


def reset(seed: int) -> None:
    _rng.seed(seed)


def act(obs: dict) -> int:
    return _rng.randrange(4)

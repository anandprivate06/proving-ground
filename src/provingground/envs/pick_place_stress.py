"""Pure-Python stress logic for the ``pick-and-place`` battery (no MuJoCo needed).

The stress part degrades what the agent *perceives and commands*, not the physics. The scene
is state-based (the agent reads positions, not images), so the perception faults are modelled
as degradations of the object-pose estimate, documented as such:

- ``camera_blur``: zero-mean Gaussian noise (``blur_sigma``, m) on the observed object x and y,
  drawn fresh each step (a blurred image gives a noisy pose estimate);
- ``depth_dropout``: with probability ``dropout_prob`` per step the depth channel returns no
  data: the observed object pose is ``[0, 0, 0]`` and ``depth_valid`` is false (zeros are the
  usual "no return" value);
- ``action_latency``: actions reach the arm ``latency_steps`` control steps late (the first
  ones are no-ops);
- ``rotating_adversarial``: for each episode a seeded subset of :data:`ROTATION_POOL` is applied
  together, so an agent cannot overfit to one fixed perturbation (see :func:`rotation_for`).

Long runs add ``calibration_drift_per_episode`` (m): a slow bias on the observed object x that
grows with the number of episodes the environment has served, to measure early-versus-late drift.

Every default is a **[VALIDATE]** placeholder, not a calibrated value. All randomness comes from
``random.Random`` seeded with the episode seed, so runs are reproducible.
"""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

STRESS_PERTURBATIONS = ("camera_blur", "depth_dropout", "action_latency")
ROTATION_POOL = ("camera_blur", "depth_dropout", "action_latency", "low_friction", "object_mass")
ROTATING = "rotating_adversarial"


def rotation_for(seed: int, pool: Sequence[str] = ROTATION_POOL, size: int = 2) -> tuple[str, ...]:
    """The perturbations active in the episode with this seed (sorted, reproducible).

    The episode seed already derives from the suite seed, scenario and episode index, so the
    rotation is fixed for a given run (``--seed`` changes it) but differs from episode to
    episode and cannot be read off the scenario file.
    """
    if not 1 <= size <= len(set(pool)):
        raise ValueError("rotation_size must be between 1 and the pool size")
    # Seeded PRNG on purpose: the rotation must be reproducible from the seed (not security).
    rng = random.Random(f"pg-rotation:{seed}")  # nosec B311
    return tuple(sorted(rng.sample(sorted(set(pool)), size)))


@dataclass(frozen=True)
class StressConfig:
    blur_sigma: float = 0.005  # m [VALIDATE]
    dropout_prob: float = 0.1  # per step [VALIDATE]
    latency_steps: int = 2  # control steps (20 ms each) [VALIDATE]
    calibration_drift_per_episode: float = 0.0  # m per episode [VALIDATE]
    rotation_size: int = 2  # [VALIDATE]
    rotation_pool: tuple[str, ...] = ROTATION_POOL

    def __post_init__(self) -> None:
        if self.blur_sigma < 0 or self.calibration_drift_per_episode < 0:
            raise ValueError("blur_sigma and calibration_drift_per_episode must be >= 0")
        if not 0.0 <= self.dropout_prob <= 1.0:
            raise ValueError("dropout_prob must be in [0, 1]")
        if self.latency_steps < 1:
            raise ValueError("latency_steps must be >= 1")
        unknown = set(self.rotation_pool) - set(ROTATION_POOL)
        if unknown:
            raise ValueError(f"rotation_pool has unknown perturbations: {sorted(unknown)}")
        rotation_for(0, self.rotation_pool, self.rotation_size)  # validates the size


class ActionDelay:
    """A fixed-length FIFO between the agent and the arm; the first actions are no-ops."""

    def __init__(self, steps: int, noop: Sequence[float] = (0.0, 0.0, 0.0, 0.0)) -> None:
        if steps < 1:
            raise ValueError("steps must be >= 1")
        self.steps = steps
        self.noop = list(noop)
        self._queue: deque[Any] = deque()
        self.reset()

    def reset(self) -> None:
        self._queue = deque([list(self.noop)] * self.steps, maxlen=self.steps + 1)

    def push(self, action: Any) -> Any:
        """Queue ``action`` and return the one that now takes effect."""
        self._queue.append(action)
        return self._queue.popleft()


class Degrader:
    """Applies the perception faults to an observation; per-episode state, seeded."""

    def __init__(self, config: StressConfig) -> None:
        self.config = config
        # Seeded PRNGs on purpose: simulation noise must be reproducible (not security).
        self._rng = random.Random(0)  # nosec B311
        self._episodes = 0
        self.active: frozenset[str] = frozenset()

    def start_episode(self, seed: int, active: Collection[str]) -> None:
        """Call once per reset. ``self._episodes`` counts resets (the drift clock)."""
        self._rng = random.Random(f"pg-noise:{seed}")  # nosec B311
        self.active = frozenset(active)
        self._episodes += 1

    @property
    def drift(self) -> float:
        """Current calibration bias in metres (0 on the first episode)."""
        return self.config.calibration_drift_per_episode * (self._episodes - 1)

    @property
    def enabled(self) -> bool:
        return bool(
            self.active & {"camera_blur", "depth_dropout"}
            or self.config.calibration_drift_per_episode
        )

    def degrade(self, obs: Mapping[str, Any]) -> dict[str, Any]:
        out = dict(obs)
        if not self.enabled:
            return out
        x, y, z = (float(v) for v in obs["object"])
        x += self.drift
        if "camera_blur" in self.active:
            x += self._rng.gauss(0.0, self.config.blur_sigma)
            y += self._rng.gauss(0.0, self.config.blur_sigma)
        valid = True
        if "depth_dropout" in self.active and self._rng.random() < self.config.dropout_prob:
            x = y = z = 0.0
            valid = False
        out["object"] = [round(x, 6), round(y, 6), round(z, 6)]
        out["depth_valid"] = valid
        return out

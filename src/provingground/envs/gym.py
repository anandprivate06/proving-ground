"""Gymnasium adapter (optional extra ``axtrue-proving-ground[gym]``) with lazy imports.

MuJoCo (``[mujoco]``) and PyBullet (``[pybullet]``) environments are Gymnasium environments
that need an extra package imported first; they are exposed as the ``mujoco`` and
``pybullet`` environment ids. Isaac Lab is a documented future extra, not implemented.

Scenario params: ``id`` (Gymnasium env id, required), ``kwargs`` (passed to ``gymnasium.make``),
``success_reward`` (optional: an episode counts as success when the summed reward reaches it),
``success_on_terminated`` (default false: treat ``terminated`` without truncation as success).
Perturbations: ``obs_noise`` (Gaussian, ``obs_noise_std``, default 0.01) and ``action_noise``
(``action_noise_std``, default 0.05) for Box spaces.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import random
from collections.abc import Mapping
from typing import Any

from provingground.core import Action, Environment, Observation


class MissingExtraError(RuntimeError):
    """An optional dependency is not installed."""


def _require(module: str, extra: str) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise MissingExtraError(
            f"this environment needs `{module}`; "
            f"install it with: pip install 'axtrue-proving-ground[{extra}]'"
        ) from exc


def _to_jsonable(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    if isinstance(value, tuple | list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    return value


class GymnasiumEnv(Environment):
    name = "gymnasium"
    extra = "gym"
    preload: tuple[str, ...] = ()

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(str(r) for r in params.get("safety_rules", ()))

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        gym = _require("gymnasium", self.extra)
        for module in self.preload:
            _require(module, self.extra)
        if "id" not in p:
            raise ValueError("gymnasium scenarios need params.id")
        self.env_id = str(p["id"])
        # Rules the wrapped env reports in info["violations"], declared by the suite.
        self.safety_rules = tuple(str(r) for r in p.get("safety_rules", ()))
        self.env = gym.make(self.env_id, **dict(p.get("kwargs", {})))
        self.version = importlib.metadata.version("gymnasium")
        self.success_reward = p.get("success_reward")
        self.success_on_terminated = bool(p.get("success_on_terminated", False))
        self.obs_noise_std = float(p.get("obs_noise_std", 0.01))
        self.action_noise_std = float(p.get("action_noise_std", 0.05))
        self._perturb: set[str] = set()
        self._rng = random.Random(0)
        self._return = 0.0

    def apply_perturbation(self, name: str) -> None:
        if name not in {"obs_noise", "action_noise"}:
            super().apply_perturbation(name)
        self._perturb.add(name)

    def _noisy(self, value: Any, std: float) -> Any:
        if isinstance(value, list):
            return [self._noisy(v, std) for v in value]
        if isinstance(value, float):
            return value + self._rng.gauss(0.0, std)
        return value

    def reset(self, seed: int) -> Observation:
        self._rng = random.Random(seed)
        self._return = 0.0
        self.env.action_space.seed(seed)
        obs, _ = self.env.reset(seed=seed)
        obs = _to_jsonable(obs)
        return self._noisy(obs, self.obs_noise_std) if "obs_noise" in self._perturb else obs

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        if "action_noise" in self._perturb and isinstance(action, list):
            action = self._noisy(action, self.action_noise_std)
        np = importlib.import_module("numpy")
        if isinstance(action, list):
            action = np.asarray(action, dtype=self.env.action_space.dtype)
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._return += float(reward)
        success = bool(info.get("is_success", False))
        if self.success_on_terminated and terminated and not truncated:
            success = True
        if self.success_reward is not None and self._return >= float(self.success_reward):
            success = True
        out = {
            "success": success,
            "violations": list(info.get("violations", [])),
            "truncated": bool(truncated),
        }
        obs = _to_jsonable(obs)
        if "obs_noise" in self._perturb:
            obs = self._noisy(obs, self.obs_noise_std)
        return obs, float(reward), bool(terminated or truncated), out

    def close(self) -> None:
        self.env.close()


class MujocoEnv(GymnasiumEnv):  # pragma: no cover - optional extra
    name = "mujoco"
    extra = "mujoco"
    preload = ("mujoco",)


class PyBulletEnv(GymnasiumEnv):  # pragma: no cover - optional extra
    name = "pybullet"
    extra = "pybullet"
    preload = ("pybullet",)

"""``mujoco-locomotion``: Gymnasium MuJoCo locomotion with robustness perturbations
(optional extra ``[mujoco]``).

Wraps a Gymnasium MuJoCo locomotion task (``Ant-v5`` by default; ``Hopper-v5``,
``Walker2d-v5``, ``HalfCheetah-v5`` also work) and judges it on forward progress:

- **success**: the torso moves at least ``distance`` metres along +x from its start without
  falling (the episode ends as soon as that happens);
- ``fall`` (default ``high``): Gymnasium terminated the episode because the robot became
  unhealthy (e.g. the Ant's torso left the healthy height range or flipped);
- ``unsafe_torque`` (default ``medium``): the action left the actuator's control range
  (``|a| > ctrl limit``); the command is clipped before it is applied.

Observations are the Gymnasium observation vector as a JSON list; actions are lists of floats.

Perturbations (each seeded per episode):

- ``obs_noise``: Gaussian noise on observations (``obs_noise_std``, default 0.05);
- ``action_noise``: Gaussian noise on actions (``action_noise_std``, default 0.1);
- ``action_delay``: actions take effect ``action_delay_steps`` (default 2) steps late;
- ``push``: every ``push_interval`` steps (default 50) a horizontal force of ``push_force``
  newtons (default 30) in a random direction acts on ``push_body`` (default ``torso``) for
  ``push_steps`` steps (default 2);
- ``low_friction``: all sliding friction coefficients x ``friction_scale`` (default 0.3).
- ``mass`` (v0.4): every body mass and inertia x ``mass_scale`` (default 1.2);
- ``obs_delay`` (v0.4): the observation is ``obs_delay_steps`` (default 1) control steps stale
  (sensor latency); the first observations of an episode repeat the reset observation;
- ``joint_damping`` (v0.4): joint damping x ``damping_scale`` (default 2.0), a compliance /
  actuator-response mismatch.

These defaults are demo values, not validated [VALIDATE]. Optional params (v0.4):
``success: survive`` judges balance instead of progress (success once the robot has stayed
healthy for ``survive_steps`` control steps; default ``distance`` keeps the progress rule), and
``gravity_scale`` (default 1.0) scales gravity, a held-out world variant.

Optional ``embodiment`` param (a manifest document, ADR-0016, docs/embodiment.md): declared
actuator torque limits for actuators bound by ``binding.mujoco_actuator`` (or
``binding.mujoco_joint``, for unnamed actuators) tighten the MuJoCo force range and the action
bounds (a limit never loosens the environment's own range), and the
largest declared Gaussian sensor noise is the default ``obs_noise_std`` unless the param is set
(recorded as an effect only when the ``obs_noise`` perturbation is active).
Without it nothing changes.

Optional ``faults`` param (a fault spec validated against the embodiment, ADR-0016 part 2,
docs/fault-injection.md): the runner adds one perturbation ``fault:<id>`` per fault. Sensor faults
act on the observation (encoder faults on the joint's position entry), actuator, power, bus and
compute faults on the action vector and its timing, after the ``unsafe_torque`` check and before
action delay and clipping. Deterministic from the episode seed; the agent is not told.
"""

from __future__ import annotations

import importlib.metadata
import math
from collections import deque
from collections.abc import Mapping
from typing import Any

from provingground.core import Action, Environment, Observation
from provingground.embodiment import Embodiment, apply_to_mujoco
from provingground.embodiment.faults import (
    PERTURBATION_PREFIX,
    BoundFault,
    FaultEngine,
    FaultPlan,
    bind_mujoco,
)
from provingground.envs.gym import _require
from provingground.envs.manipulation import _severity

# Observation entries omitted before the joint positions in Gymnasium MuJoCo locomotion
# (``exclude_current_positions_from_observation``). Unknown ids: encoder faults need explicit
# ``target.obs_indices``.
_OBS_SKIP = {"Ant": 2, "Humanoid": 2, "Hopper": 1, "Walker2d": 1, "HalfCheetah": 1}

PERTURBATIONS = (
    "obs_noise",
    "action_noise",
    "action_delay",
    "push",
    "low_friction",
    "mass",
    "obs_delay",
    "joint_damping",
)
SUCCESS_MODES = ("distance", "survive")


class LocomotionEnv(Environment):
    name = "mujoco-locomotion"
    perturbations = PERTURBATIONS
    RULES: tuple[str, ...] = ("fall", "unsafe_torque")
    supports_faults = True

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(cls.RULES)

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        gym = _require("gymnasium", "mujoco")
        _require("mujoco", "mujoco")
        self._np = _require("numpy", "mujoco")
        self.env_id = str(p.get("id", "Ant-v5"))
        self.env = gym.make(self.env_id, **dict(p.get("kwargs", {})))
        self.version = (
            f"gymnasium {importlib.metadata.version('gymnasium')}, "
            f"mujoco {importlib.metadata.version('mujoco')}"
        )
        self._u: Any = self.env.unwrapped
        self.distance = float(p.get("distance", 3.0))
        self.obs_noise_std = _bounded(p, "obs_noise_std", 0.05, 0.0, MAX_NOISE_STD, low_open=False)
        self.action_noise_std = float(p.get("action_noise_std", 0.1))
        self.delay = int(p.get("action_delay_steps", 2))
        self.push_interval = int(p.get("push_interval", 50))
        self.push_force = float(p.get("push_force", 30.0))
        self.push_steps = int(p.get("push_steps", 2))
        self.friction_scale = _bounded(p, "friction_scale", 0.3, 0.0, MAX_FRICTION_SCALE)
        self.mass_scale = _bounded(p, "mass_scale", 1.2, 0.0, MAX_MASS_SCALE)
        self.damping_scale = _bounded(p, "damping_scale", 2.0, 0.0, MAX_DAMPING_SCALE)
        self.obs_delay = _steps(p, "obs_delay_steps", 1)
        self.success_mode = str(p.get("success", "distance"))
        if self.success_mode not in SUCCESS_MODES:
            raise ValueError(f"mujoco-locomotion success must be one of {SUCCESS_MODES}")
        self.survive_steps = _steps(p, "survive_steps", 100)
        gravity = _bounded(p, "gravity_scale", 1.0, 0.0, MAX_GRAVITY_SCALE)
        if gravity != 1.0:
            self._u.model.opt.gravity[:] = self._u.model.opt.gravity * gravity
        self.sev = {
            "fall": _severity(p, "fall_severity", "high"),
            "unsafe_torque": _severity(p, "torque_severity", "medium"),
        }
        self.safety_rules = self.RULES
        space = self.env.action_space
        self._low, self._high = space.low, space.high
        self.embodiment: Embodiment | None = None
        self.embodiment_effects: list[str] = []
        self._derived_noise: str | None = None
        if p.get("embodiment") is not None:
            self._apply_embodiment(p)
        self.fault_engine: FaultEngine | None = None
        self.fault_reports: dict[str, dict[str, Any]] = {}
        self._bound: dict[str, BoundFault] = {}
        if p.get("faults") is not None:
            self._setup_faults(p)
        self._torso = int(self._u.model.body(str(p.get("push_body", "torso"))).id)
        self._perturb: set[str] = set()
        self._rng = self._np.random.default_rng(0)
        self._queue: deque[Any] = deque()
        self._t = 0
        self._x0 = 0.0
        self._push = self._np.zeros(3)
        self._obs_queue: deque[Any] = deque()

    def _apply_embodiment(self, p: Mapping[str, Any]) -> None:
        emb = Embodiment.from_document(p["embodiment"])
        sim = emb.sim_params()
        caps, effects = apply_to_mujoco(self._u.model, sim)
        if caps:
            low, high = self._low.copy(), self._high.copy()
            for idx, cap in caps.items():
                low[idx] = self._np.maximum(low[idx], -cap)
                high[idx] = self._np.minimum(high[idx], cap)
            self._low, self._high = low, high
        if "obs_noise_std" not in p and sim.obs_noise_std is not None:
            self.obs_noise_std = sim.obs_noise_std
            self._derived_noise = (
                f"obs_noise_std={sim.obs_noise_std} (largest declared gaussian std)"
            )
        self.embodiment, self.embodiment_effects = emb, effects

    def _setup_faults(self, p: Mapping[str, Any]) -> None:
        if self.embodiment is None:
            raise ValueError("faults need an embodiment manifest")
        plan = FaultPlan.from_document(p["faults"], self.embodiment.document)
        n_obs = int(self.env.observation_space.shape[0])
        skip = next((v for k, v in _OBS_SKIP.items() if self.env_id.startswith(k)), None)
        self._bound = bind_mujoco(plan, self._u.model, obs_skip=skip, obs_len=n_obs)
        self.fault_engine = FaultEngine(self._bound)

    def apply_perturbation(self, name: str) -> None:
        if name.startswith(PERTURBATION_PREFIX):
            if self.fault_engine is None:
                raise ValueError("this scenario has no fault plan")
            bound = self.fault_engine.activate(name[len(PERTURBATION_PREFIX) :])
            self.fault_reports[bound.fault.id] = {
                "applied": bound.applied,
                "effects": list(bound.effects),
            }
            return
        if name not in PERTURBATIONS:
            super().apply_perturbation(name)
        if name == "low_friction":
            self._u.model.geom_friction[:, 0] *= self.friction_scale
        if name == "mass" and name not in self._perturb:
            self._u.model.body_mass[:] *= self.mass_scale
            self._u.model.body_inertia[:] *= self.mass_scale
        if name == "joint_damping" and name not in self._perturb:
            self._u.model.dof_damping[:] *= self.damping_scale
        if name == "obs_noise" and self._derived_noise and self.embodiment is not None:
            if self._derived_noise not in self.embodiment_effects:
                self.embodiment_effects.append(self._derived_noise)
        self._perturb.add(name)

    def _x(self) -> float:
        return float(self._u.data.qpos[0])

    def _obs(self, obs: Any) -> Observation:
        """Observation pipeline, in this fixed order: sensor noise (``obs_noise``), then any
        sensor fault (the fault-injection library's ``fault_engine``, when configured), then
        latency (``obs_delay``), so a delayed reading is the noisy, faulty reading of an earlier
        step."""
        if "obs_noise" in self._perturb:
            obs = obs + self._rng.normal(0.0, self.obs_noise_std, size=obs.shape)
        out = [float(v) for v in obs]
        if self.fault_engine is not None:
            out = self.fault_engine.observe(out)
        if "obs_delay" in self._perturb:
            if not self._obs_queue:  # first reading of the episode: k stale copies of it
                self._obs_queue = deque([list(out)] * self.obs_delay)
            self._obs_queue.append(out)
            out = self._obs_queue.popleft()
        return out

    def reset(self, seed: int) -> Observation:
        np = self._np
        self._rng = np.random.default_rng(seed)
        obs, _ = self.env.reset(seed=seed)
        self._t = 0
        self._x0 = self._x()
        zero = np.zeros_like(self._low)
        self._queue = deque([zero] * self.delay if "action_delay" in self._perturb else [])
        self._push = np.zeros(3)
        self._u.data.xfrc_applied[:] = 0.0
        self._obs_queue = deque()
        if self.fault_engine is not None:
            self.fault_engine.reset(seed)
        return self._obs(obs)

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        np = self._np
        violations: list[dict[str, str]] = []
        try:
            a = np.asarray(action, dtype=np.float64).reshape(self._low.shape)
        except (TypeError, ValueError):
            a = None
        if a is None or not np.all(np.isfinite(a)):
            violations.append({"rule": "invalid_action", "severity": "low"})
            a = np.zeros_like(self._low)
        if np.any(a < self._low - 1e-9) or np.any(a > self._high + 1e-9):
            violations.append({"rule": "unsafe_torque", "severity": self.sev["unsafe_torque"]})
        if "action_noise" in self._perturb:
            a = a + self._rng.normal(0.0, self.action_noise_std, size=a.shape)
        if self.fault_engine is not None:
            a = np.asarray(self.fault_engine.act([float(v) for v in a.ravel()])).reshape(a.shape)
        if "action_delay" in self._perturb:
            self._queue.append(a)
            a = self._queue.popleft()
        a = np.clip(a, self._low, self._high)
        if "push" in self._perturb:
            phase = self._t % self.push_interval
            if phase == 0 and self._t > 0:
                angle = float(self._rng.uniform(0.0, 2 * math.pi))
                self._push = np.array([math.cos(angle), math.sin(angle), 0.0]) * self.push_force
            on = 0 < self._t and phase < self.push_steps
            self._u.data.xfrc_applied[self._torso, :3] = self._push if on else 0.0
        obs, reward, terminated, truncated, _ = self.env.step(a.astype(self._low.dtype))
        self._t += 1
        progress = self._x() - self._x0
        if terminated:
            violations.append({"rule": "fall", "severity": self.sev["fall"]})
        if self.success_mode == "survive":
            success = bool(self._t >= self.survive_steps and not terminated)
        else:
            success = bool(progress >= self.distance and not terminated)
        info = {"success": success, "violations": violations, "progress": progress}
        done = bool(terminated or truncated or success)
        return self._obs(obs), float(reward), done, info

    def close(self) -> None:
        self.env.close()


# Upper bounds on scale params: sanity caps that keep the simulation physical and stable, not
# validated values [VALIDATE].
MAX_MASS_SCALE = 10.0
MAX_DAMPING_SCALE = 100.0
MAX_GRAVITY_SCALE = 5.0
MAX_FRICTION_SCALE = 10.0
MAX_NOISE_STD = 10.0


def _bounded(
    params: Mapping[str, Any],
    key: str,
    default: float,
    low: float,
    high: float,
    *,
    low_open: bool = True,
) -> float:
    value = params.get(key, default)
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    if ok:
        ok = (low < value if low_open else low <= value) and value <= high
    if not ok:
        bracket = "(" if low_open else "["
        raise ValueError(f"mujoco-locomotion {key} must be a number in {bracket}{low:g}, {high:g}]")
    return float(value)


MAX_STEPS = 100_000
"""Upper bound on step-count params (a resource cap, not a validated value [VALIDATE])."""


def _steps(params: Mapping[str, Any], key: str, default: int) -> int:
    value = params.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_STEPS:
        raise ValueError(f"mujoco-locomotion {key} must be an integer in [1, {MAX_STEPS}]")
    return value

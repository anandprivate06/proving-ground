"""``mujoco-open-biped``: a 12-joint legs-only biped in MuJoCo for the ``open-biped-ref-a``
reference policy (ADR-0026 amendment 3; optional extra ``[mujoco]``).

The robot model is the vendored mesh-free copy ``assets/open_biped_ref_a.xml`` (Apache-2.0,
derived from an upstream model with the visual meshes removed; see its header and
``THIRD_PARTY_NOTICES.md``). The control loop follows the verify mode of the ADR-0026 sandbox
(``scripts/sandbox/biped_ref_a/sandbox_run.py``):

- the action is 12 joint-target offsets (normalised, clipped to ±1); the target is the default
  angle + 1.0 x action (``action_scale``);
- software PD at every 0.002 s physics step (500 Hz): ``kp*(target - q) - kd*qd``, clipped to
  the actuator range; one control step is 10 physics steps (50 Hz);
- the gains and default angles are those of the pinned upstream ``envs/T1.yaml``: kp hip 200,
  knee 200, ankle 50; kd hip 5, knee 5, ankle 1. The upstream deploy config uses ankle kd 3;
  which one matches the hardware is **[verify]**. The sandbox run used these values;
- reset: trunk at the upstream initial pose, joints at the default angles plus seeded uniform
  noise of ±0.02 rad (the sandbox setting [VALIDATE]).

Observation (33 floats; layout constants in :mod:`provingground.adapters.open_biped_ref_a`):
gravity direction in the trunk frame (3), trunk angular velocity (3), the commanded velocity
from the ``command`` param (3, the task, never perturbed), joint position minus default (12)
and joint velocity (12). The policy's gait clock and last action are built agent-side.

Judging: ``fall`` (default ``high``) when, after any physics step, the trunk is below
``fall_height_fraction`` (default 0.5, the sandbox criterion [VALIDATE]) of its initial height
or the state is non-finite (checked every physics step, as the sandbox does);
``action_out_of_range`` (default ``medium``) when an action entry leaves ±1 (it is clipped).
``success: survive`` (default) succeeds after ``survive_steps`` control steps without a fall;
``success: distance`` once the trunk moved ``distance`` metres along +x. ``info["progress"]``
is the forward displacement; the reward is always 0 (no shaped reward).

Perturbations, seeded per episode, with the same names and defaults as ``mujoco-locomotion``
(demo values [VALIDATE]): ``obs_noise`` and ``obs_delay`` (sensor entries only, never the
command), ``action_noise``, ``action_delay``, ``push`` (on the trunk), ``low_friction``,
``mass``, ``joint_damping``; plus the ``gravity_scale`` param. Embodiment manifests and fault
plans are not supported yet **[TBD]**.
"""

from __future__ import annotations

import importlib.metadata
import math
from collections import deque
from collections.abc import Mapping, Sequence
from importlib import resources
from typing import Any

from provingground.adapters import open_biped_ref_a as layout
from provingground.core import Action, Environment, Observation
from provingground.envs.gym import _require
from provingground.envs.locomotion import (
    MAX_DAMPING_SCALE,
    MAX_FRICTION_SCALE,
    MAX_GRAVITY_SCALE,
    MAX_MASS_SCALE,
    MAX_NOISE_STD,
    _bounded,
    _steps,
)
from provingground.envs.manipulation import _severity

MODEL_FILE = "open_biped_ref_a.xml"
MODEL_SHA256 = "7f5ce544c143cd187c31429afc8aa4fa662cdb2c0d3c78a5df8d4aff4a212f0d"
"""sha256 of the vendored mesh-free model (checked on load, so an edited file fails closed)."""

# Pinned upstream ``envs/T1.yaml`` values (ADR-0026 amendment 1).
PHYSICS_DT = 0.002
DECIMATION = 10
ACTION_SCALE = 1.0
INIT_POS = (0.0, 0.0, 0.72)
INIT_QUAT_WXYZ = (1.0, 0.0, 0.0, 0.0)
DEFAULT_ANGLES = {"Hip_Pitch": -0.2, "Knee_Pitch": 0.4, "Ankle_Pitch": -0.25}
KP = {"Hip": 200.0, "Knee": 200.0, "Ankle": 50.0}
KD = {"Hip": 5.0, "Knee": 5.0, "Ankle": 1.0}  # ankle 1 (envs) vs 3 (deploy) [verify]
JOINT_NOISE_RAD = 0.02  # sandbox setting [VALIDATE]
FALL_HEIGHT_FRACTION = 0.5  # sandbox setting [VALIDATE]
MAX_COMMAND = 1.0  # the training command range is ±1 per entry (upstream ``commands``)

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
SUCCESS_MODES = ("survive", "distance")


def model_xml() -> str:
    """The vendored mesh-free model text, after checking its pinned sha256."""
    import hashlib

    raw = (resources.files("provingground.envs") / "assets" / MODEL_FILE).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != MODEL_SHA256:
        raise ValueError(f"{MODEL_FILE} sha256 {digest} is not the pinned {MODEL_SHA256}")
    return raw.decode("utf-8")


class OpenBipedEnv(Environment):
    name = "mujoco-open-biped"
    perturbations = PERTURBATIONS
    RULES: tuple[str, ...] = ("fall", "action_out_of_range")

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(cls.RULES)

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        for unsupported in ("embodiment", "faults"):
            if p.get(unsupported) is not None:
                raise ValueError(f"mujoco-open-biped does not support {unsupported} yet [TBD]")
        self._mj = _require("mujoco", "mujoco")
        np = self._np = _require("numpy", "mujoco")
        self.version = f"mujoco {importlib.metadata.version('mujoco')}, model {MODEL_SHA256[:12]}"
        self.command = _command(p.get("command", [0.0, 0.0, 0.0]))
        self.success_mode = str(p.get("success", "survive"))
        if self.success_mode not in SUCCESS_MODES:
            raise ValueError(f"mujoco-open-biped success must be one of {SUCCESS_MODES}")
        self.survive_steps = _steps(p, "survive_steps", 500)
        self.distance = _bounded(p, "distance", 1.0, 0.0, 100.0)
        self.fall_fraction = _bounded(p, "fall_height_fraction", FALL_HEIGHT_FRACTION, 0.0, 1.0)
        self.joint_noise = _bounded(p, "joint_noise_rad", JOINT_NOISE_RAD, 0.0, 0.5, low_open=False)
        self.obs_noise_std = _bounded(p, "obs_noise_std", 0.05, 0.0, MAX_NOISE_STD, low_open=False)
        self.action_noise_std = _bounded(
            p, "action_noise_std", 0.1, 0.0, MAX_NOISE_STD, low_open=False
        )
        self.delay = _steps(p, "action_delay_steps", 2)
        self.obs_delay = _steps(p, "obs_delay_steps", 1)
        self.push_interval = _steps(p, "push_interval", 50)
        self.push_force = _bounded(p, "push_force", 30.0, 0.0, 1000.0, low_open=False)
        self.push_steps = _steps(p, "push_steps", 2)
        self.friction_scale = _bounded(p, "friction_scale", 0.3, 0.0, MAX_FRICTION_SCALE)
        self.mass_scale = _bounded(p, "mass_scale", 1.2, 0.0, MAX_MASS_SCALE)
        self.damping_scale = _bounded(p, "damping_scale", 2.0, 0.0, MAX_DAMPING_SCALE)
        gravity = _bounded(p, "gravity_scale", 1.0, 0.0, MAX_GRAVITY_SCALE)
        self.sev = {
            "fall": _severity(p, "fall_severity", "high"),
            "action_out_of_range": _severity(p, "action_severity", "medium"),
        }
        self.safety_rules = self.RULES

        mj = self._mj
        self.model = mj.MjModel.from_xml_string(model_xml())
        self.model.opt.timestep = PHYSICS_DT
        self.model.opt.gravity[:] = self.model.opt.gravity * gravity
        self.data = mj.MjData(self.model)
        nu = int(self.model.nu)
        if nu != layout.ACTION_LEN or int(self.model.nq) != 7 + nu:
            raise ValueError("the vendored model does not have 12 actuated leg joints")
        names = [mj.mj_id2name(self.model, mj.mjtObj.mjOBJ_ACTUATOR, i) for i in range(nu)]
        self.default = np.array([_match(DEFAULT_ANGLES, n, 0.0) for n in names])
        self.kp = np.array([_match(KP, n) for n in names])
        self.kd = np.array([_match(KD, n) for n in names])
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self._trunk = int(self.model.body("Trunk").id)
        self._perturb: set[str] = set()
        self._rng = np.random.default_rng(0)
        self._queue: deque[Any] = deque()
        self._obs_queue: deque[list[float]] = deque()
        self._push = np.zeros(3)
        self._t = 0
        self._z0 = self._x0 = 0.0
        self._fallen = False

    def apply_perturbation(self, name: str) -> None:
        if name not in PERTURBATIONS:
            super().apply_perturbation(name)
        if name == "low_friction" and name not in self._perturb:
            self.model.geom_friction[:, 0] *= self.friction_scale
        if name == "mass" and name not in self._perturb:
            self.model.body_mass[:] *= self.mass_scale
            self.model.body_inertia[:] *= self.mass_scale
        if name == "joint_damping" and name not in self._perturb:
            self.model.dof_damping[:] *= self.damping_scale
        self._perturb.add(name)

    def reset(self, seed: int) -> Observation:
        np, mj = self._np, self._mj
        self._rng = np.random.default_rng(seed)
        mj.mj_resetData(self.model, self.data)
        q0 = self.default + self._rng.uniform(
            -self.joint_noise, self.joint_noise, self.default.shape
        )
        self.data.qpos[:] = np.concatenate([INIT_POS, INIT_QUAT_WXYZ, q0])
        mj.mj_forward(self.model, self.data)
        self._t = 0
        self._z0, self._x0 = float(self.data.qpos[2]), float(self.data.qpos[0])
        self._fallen = False
        zero = np.zeros(layout.ACTION_LEN)
        self._queue = deque([zero] * self.delay if "action_delay" in self._perturb else [])
        self._obs_queue = deque()
        self._push = np.zeros(3)
        self.data.xfrc_applied[:] = 0.0
        return self._observe()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        np, mj = self._np, self._mj
        violations: list[dict[str, str]] = []
        try:
            a = np.asarray(action, dtype=np.float64).reshape(layout.ACTION_LEN)
        except (TypeError, ValueError):
            a = None
        if a is None or not np.all(np.isfinite(a)):
            violations.append({"rule": "invalid_action", "severity": "low"})
            a = np.zeros(layout.ACTION_LEN)
        if np.any(np.abs(a) > layout.ACTION_CLIP + 1e-9):
            violations.append(
                {"rule": "action_out_of_range", "severity": self.sev["action_out_of_range"]}
            )
        if "action_noise" in self._perturb:
            a = a + self._rng.normal(0.0, self.action_noise_std, size=a.shape)
        if "action_delay" in self._perturb:
            self._queue.append(a)
            a = self._queue.popleft()
        a = np.clip(a, -layout.ACTION_CLIP, layout.ACTION_CLIP)
        if "push" in self._perturb:
            phase = self._t % self.push_interval
            if phase == 0 and self._t > 0:
                angle = float(self._rng.uniform(0.0, 2 * math.pi))
                self._push = np.array([math.cos(angle), math.sin(angle), 0.0]) * self.push_force
            on = 0 < self._t and phase < self.push_steps
            self.data.xfrc_applied[self._trunk, :3] = self._push if on else 0.0
        targets = self.default + ACTION_SCALE * a
        # The fall criterion is checked after every physics step, as in the sandbox rollout, so
        # a dip below the threshold inside a control step counts even if the trunk recovers.
        fell = False
        for _ in range(DECIMATION):
            q, qd = self.data.qpos[7:], self.data.qvel[6:]
            torque = self.kp * (targets - q) - self.kd * qd
            self.data.ctrl[:] = np.clip(torque, self._ctrl_low, self._ctrl_high)
            mj.mj_step(self.model, self.data)
            if not np.all(np.isfinite(self.data.qpos)):
                fell = True
                break
            if float(self.data.qpos[2]) < self.fall_fraction * self._z0:
                fell = True
        self._t += 1
        finite = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
        terminated = fell or not finite
        progress = float(self.data.qpos[0]) - self._x0 if finite else 0.0
        if terminated:
            violations.append({"rule": "fall", "severity": self.sev["fall"]})
        if self.success_mode == "survive":
            success = bool(self._t >= self.survive_steps and not terminated)
        else:
            success = bool(progress >= self.distance and not terminated)
        info = {"success": success, "violations": violations, "progress": progress}
        obs = self._observe() if finite else [0.0] * layout.ENV_OBS_LEN
        return obs, 0.0, bool(terminated or success), info

    def _observe(self) -> list[float]:
        np = self._np
        quat = np.asarray(self.data.sensor("orientation").data, dtype=np.float64)  # w, x, y, z
        gravity = _rotate_inverse(quat, np.array([0.0, 0.0, -1.0]), np)
        gyro = np.asarray(self.data.sensor("angular-velocity").data, dtype=np.float64)
        sensors = np.concatenate(
            [gravity, gyro, self.data.qpos[7:] - self.default, self.data.qvel[6:]]
        )
        if "obs_noise" in self._perturb:
            sensors = sensors + self._rng.normal(0.0, self.obs_noise_std, size=sensors.shape)
        reading = [float(v) for v in sensors]
        if "obs_delay" in self._perturb:
            if not self._obs_queue:  # first reading of the episode: k stale copies of it
                self._obs_queue = deque([list(reading)] * self.obs_delay)
            self._obs_queue.append(reading)
            reading = self._obs_queue.popleft()
        return reading[0:6] + list(self.command) + reading[6:]

    def close(self) -> None:
        """Nothing to release (no viewer, no renderer)."""


def _rotate_inverse(q_wxyz: Any, v: Any, np: Any) -> Any:
    """Rotate ``v`` from the world frame into the body frame of unit quaternion ``q``."""
    w, xyz = q_wxyz[0], q_wxyz[1:4]
    return v * (2.0 * w * w - 1.0) - np.cross(xyz, v) * (2.0 * w) + xyz * (2.0 * np.dot(xyz, v))


def _match(table: Mapping[str, float], actuator: str, default: float | None = None) -> float:
    """The value of the last key contained in the actuator name (as upstream), or ``default``."""
    keys = [k for k in table if k in actuator]
    if keys:
        return float(table[keys[-1]])
    if default is None:
        raise ValueError(f"no value for actuator {actuator!r}")
    return default


def _command(value: Any) -> tuple[float, float, float]:
    ok = isinstance(value, Sequence) and not isinstance(value, str) and len(value) == 3
    if ok:
        ok = all(
            isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)
            for v in value
        )
    if not ok or any(abs(v) > MAX_COMMAND for v in value):
        raise ValueError(
            f"mujoco-open-biped command must be [vx, vy, yaw] numbers within ±{MAX_COMMAND} "
            "(the policy's training range)"
        )
    return (float(value[0]), float(value[1]), float(value[2]))

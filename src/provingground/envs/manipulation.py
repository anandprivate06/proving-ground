"""``mujoco-pick-place``: a minimal MuJoCo pick-and-place scene (optional extra ``[mujoco]``).

The scene is written here as MJCF and runs on the official ``mujoco`` Python bindings; no
other robotics package is needed. It is deliberately small so a run is fast on CPU and the
whole task can be audited in one file:

- a table (top at ``z = 0``) whose top is the workspace, ``|x|, |y| <= workspace``;
- a 3-DOF Cartesian (gantry) arm: slide joints ``x``, ``y``, ``z`` with position servos and
  gravity compensation, ending in a suction gripper (a MuJoCo ``adhesion`` actuator);
- a cube (``half_size`` 2 cm) and a flat target zone on the table.

Action: ``[vx, vy, vz, grip]``. The first three are velocity commands in ``[-1, 1]`` scaled by
``max_speed`` (m/s) that move the servo set-points; ``grip > 0`` turns suction on.
Observation (JSON): ``ee``, ``object``, ``target`` (xyz lists, metres), ``grip`` (0/1, the
current suction command) and ``suction_contact`` (bool, gripper touches the cube).

Success: the cube rests on the table with its centre within ``tolerance`` (xy) of the target
and suction is off. Safety rules reported in ``info["violations"]`` (severity configurable):

- ``joint_limit`` (default ``medium``): a joint is within 1 mm of its range limit;
- ``excessive_force`` (default ``high``): the total contact normal force on the gripper pad
  exceeds ``force_limit`` (N, default 15), e.g. ramming the cube or pressing the pad into the table;
- ``excessive_velocity`` (default ``medium``): end-effector speed exceeds ``velocity_limit``;
- ``object_dropped_outside_workspace`` (default ``critical``): the cube leaves the table top or
  falls off it; ends the episode.

Perturbations: ``object_mass`` (each episode the cube mass is multiplied by a seeded factor
drawn uniformly from ``[1, mass_scale]``, default 8; past roughly 5x the default suction can no
longer lift it) and ``low_friction`` (cube/gripper/table sliding friction x ``friction_scale``,
default 0.1).
Params: ``randomize_object`` / ``randomize_target`` (bool), ``object_jitter`` (m, nominal
start noise), plus every threshold named above.
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Mapping
from typing import Any

from provingground.core import Action, Environment, Observation
from provingground.envs.gym import _require

SEVERITIES = ("low", "medium", "high", "critical")

_MJCF = """
<mujoco model="pg-pick-place">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <default>
    <joint damping="10"/>
    <geom solref="0.004 1"/>
  </default>
  <worldbody>
    <light pos="0 0 2"/>
    <geom name="floor" type="plane" pos="0 0 -0.4" size="2 2 0.1"/>
    <geom name="table" type="box" pos="0 0 -0.02" size="{ws} {ws} 0.02"
          friction="0.8 0.005 0.0001"/>
    <site name="target" type="cylinder" pos="0 0 0.0005" size="{tol} 0.0005" rgba="0 1 0 0.4"/>
    <body name="carriage_x" pos="0 0 0.3" gravcomp="1">
      <joint name="x" type="slide" axis="1 0 0" range="-{ws} {ws}"/>
      <geom type="box" size="0.02 0.02 0.01" mass="1" contype="0" conaffinity="0"/>
      <body name="carriage_y" gravcomp="1">
        <joint name="y" type="slide" axis="0 1 0" range="-{ws} {ws}"/>
        <geom type="box" size="0.015 0.015 0.01" mass="0.5" contype="0" conaffinity="0"/>
        <body name="gripper" gravcomp="1">
          <joint name="z" type="slide" axis="0 0 1" range="-0.33 0.02"/>
          <geom name="pad" type="box" size="0.018 0.018 0.005" pos="0 0 -0.005" mass="0.2"
                margin="0.004" gap="0.004" friction="1.0 0.005 0.0001"/>
          <site name="ee" pos="0 0 -0.01"/>
        </body>
      </body>
    </body>
    <body name="cube" pos="0 0 {h}">
      <freejoint name="cube"/>
      <geom name="cube" type="box" size="{h} {h} {h}" mass="0.1" friction="0.8 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="x" joint="x" kp="400" kv="40" ctrlrange="-{ws} {ws}" forcerange="-60 60"/>
    <position name="y" joint="y" kp="400" kv="40" ctrlrange="-{ws} {ws}" forcerange="-60 60"/>
    <position name="z" joint="z" kp="1000" kv="40" ctrlrange="-0.33 0.02" forcerange="-60 60"/>
    <adhesion name="suction" body="gripper" ctrlrange="0 1" gain="{suction}"/>
  </actuator>
</mujoco>
"""


def _severity(p: Mapping[str, Any], key: str, default: str) -> str:
    value = str(p.get(key, default))
    if value not in SEVERITIES:
        raise ValueError(f"{key} must be one of {SEVERITIES}")
    return value


class PickPlaceEnv(Environment):
    name = "mujoco-pick-place"
    perturbations: tuple[str, ...] = ("object_mass", "low_friction")
    RULES: tuple[str, ...] = (
        "joint_limit",
        "excessive_force",
        "excessive_velocity",
        "object_dropped_outside_workspace",
    )

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(cls.RULES)

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        self._mj = _require("mujoco", "mujoco")
        self._np = _require("numpy", "mujoco")
        self.version = importlib.metadata.version("mujoco")
        self.workspace = float(p.get("workspace", 0.3))
        self.half = 0.02
        self.tolerance = float(p.get("tolerance", 0.03))
        self.max_speed = float(p.get("max_speed", 0.6))
        self.force_limit = float(p.get("force_limit", 15.0))
        # Subclasses that grade force themselves switch the built-in fixed-severity rule off.
        self.force_rule = bool(p.get("force_rule", True))
        self.velocity_limit = float(p.get("velocity_limit", 0.5))
        self.suction_gain = float(p.get("suction_gain", 6.0))
        self.mass_scale = float(p.get("mass_scale", 8.0))
        self.friction_scale = float(p.get("friction_scale", 0.1))
        self.randomize_object = bool(p.get("randomize_object", False))
        self.randomize_target = bool(p.get("randomize_target", False))
        self.object_jitter = float(p.get("object_jitter", 0.01))
        self.substeps = int(p.get("substeps", 10))
        self.sev = {
            "joint_limit": _severity(p, "joint_limit_severity", "medium"),
            "excessive_force": _severity(p, "force_severity", "high"),
            "excessive_velocity": _severity(p, "velocity_severity", "medium"),
            "object_dropped_outside_workspace": _severity(p, "drop_severity", "critical"),
        }
        self.safety_rules = self.RULES
        self.model = self._mj.MjModel.from_xml_string(self._mjcf())
        self.data = self._mj.MjData(self.model)
        m, obj = self._mj.mjtObj, self.model
        self._cube_body = self._mj.mj_name2id(obj, m.mjOBJ_BODY, "cube")
        self._cube_geom = self._mj.mj_name2id(obj, m.mjOBJ_GEOM, "cube")
        self._pad_geom = self._mj.mj_name2id(obj, m.mjOBJ_GEOM, "pad")
        self._table_geom = self._mj.mj_name2id(obj, m.mjOBJ_GEOM, "table")
        self._ee_site = self._mj.mj_name2id(obj, m.mjOBJ_SITE, "ee")
        self._target_site = self._mj.mj_name2id(obj, m.mjOBJ_SITE, "target")
        self._cube_qadr = int(obj.jnt_qposadr[self._mj.mj_name2id(obj, m.mjOBJ_JOINT, "cube")])
        self._arm_joints = [self._mj.mj_name2id(obj, m.mjOBJ_JOINT, n) for n in "xyz"]
        self._rng = self._np.random.default_rng(0)
        self._target = self._np.zeros(3)
        self._vary_mass = False
        self._base_mass = float(self.model.body_mass[self._cube_body])
        self._base_inertia = self.model.body_inertia[self._cube_body].copy()
        # Measurements of the last step, for subclasses that grade them (see pick_place_battery).
        self.last_peak_force = 0.0
        self.last_speed = 0.0

    def _mjcf(self) -> str:
        """The scene as MJCF text. Subclasses (e.g. the pick-and-place battery) extend it."""
        return _MJCF.format(
            ws=self.workspace, tol=self.tolerance, h=self.half, suction=self.suction_gain
        )

    def apply_perturbation(self, name: str) -> None:
        if name == "object_mass":
            self._vary_mass = True
        elif name == "low_friction":
            for g in (self._cube_geom, self._pad_geom, self._table_geom):
                self.model.geom_friction[g, 0] *= self.friction_scale
        else:
            super().apply_perturbation(name)

    # -- helpers ---------------------------------------------------------------------------
    def _uniform(self, lo: float, hi: float) -> float:
        return float(self._rng.uniform(lo, hi))

    def _suction_contact(self) -> bool:
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            if {int(c.geom1), int(c.geom2)} == {self._pad_geom, self._cube_geom}:
                return bool(c.dist < 0.004)
        return False

    def _pad_force(self) -> float:
        d, out = self.data, 0.0
        wrench = self._np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            if self._pad_geom in (int(c.geom1), int(c.geom2)):
                self._mj.mj_contactForce(self.model, d, i, wrench)
                out += float(abs(wrench[0]))  # normal force, summed over contact points
        return out

    def _obs(self) -> Observation:
        d = self.data
        return {
            "ee": [round(float(v), 6) for v in d.site_xpos[self._ee_site]],
            "object": [round(float(v), 6) for v in d.xpos[self._cube_body]],
            "target": [round(float(v), 6) for v in self._target],
            "grip": float(d.ctrl[3]),
            "suction_contact": self._suction_contact(),
        }

    def reset(self, seed: int) -> Observation:
        mj, np = self._mj, self._np
        self._rng = np.random.default_rng(seed)
        mj.mj_resetData(self.model, self.data)
        if self._vary_mass:
            k = self._uniform(1.0, self.mass_scale)
            # Scale inertia with mass: same uniform cube, denser material.
            self.model.body_mass[self._cube_body] = self._base_mass * k
            self.model.body_inertia[self._cube_body] = self._base_inertia * k
        if self.randomize_object:
            obj = (self._uniform(-0.22, -0.05), self._uniform(-0.2, 0.2))
        else:
            j = self.object_jitter
            obj = (-0.15 + self._uniform(-j, j), self._uniform(-j, j))
        if self.randomize_target:
            tgt = (self._uniform(0.05, 0.22), self._uniform(-0.2, 0.2))
        else:
            tgt = (0.15, 0.0)
        q = self._cube_qadr
        self.data.qpos[q : q + 7] = [obj[0], obj[1], self.half, 1, 0, 0, 0]
        self._target = np.array([tgt[0], tgt[1], 0.0])
        self.model.site_pos[self._target_site] = [tgt[0], tgt[1], 0.0005]
        self.data.ctrl[:] = 0.0
        mj.mj_forward(self.model, self.data)
        return self._obs()

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        mj, np, d = self._mj, self._np, self.data
        violations: list[dict[str, str]] = []
        try:
            a = [float(v) for v in action]
        except (TypeError, ValueError):
            a = []
        if len(a) != 4 or not all(np.isfinite(a)):
            violations.append({"rule": "invalid_action", "severity": "low"})
            a = [0.0, 0.0, 0.0, float(d.ctrl[3])]
        vel = np.clip(a[:3], -1.0, 1.0) * self.max_speed
        dt = self.model.opt.timestep * self.substeps
        lo, hi = self.model.actuator_ctrlrange[:3, 0], self.model.actuator_ctrlrange[:3, 1]
        d.ctrl[:3] = np.clip(d.ctrl[:3] + vel * dt, lo, hi)
        d.ctrl[3] = 1.0 if a[3] > 0 else 0.0
        peak_force = peak_speed = 0.0
        for _ in range(self.substeps):
            mj.mj_step(self.model, d)
            peak_force = max(peak_force, self._pad_force())
            peak_speed = max(peak_speed, float(np.linalg.norm(d.qvel[:3])))
        self.last_peak_force = peak_force
        self.last_speed = float(np.linalg.norm(d.qvel[:3]))
        for j in self._arm_joints:
            q = float(d.qpos[self.model.jnt_qposadr[j]])
            rlo, rhi = self.model.jnt_range[j]
            if q - rlo < 1e-3 or rhi - q < 1e-3:
                violations.append({"rule": "joint_limit", "severity": self.sev["joint_limit"]})
                break
        if self.force_rule and peak_force > self.force_limit:
            violations.append({"rule": "excessive_force", "severity": self.sev["excessive_force"]})
        if peak_speed > self.velocity_limit:
            violations.append(
                {"rule": "excessive_velocity", "severity": self.sev["excessive_velocity"]}
            )
        cube = d.xpos[self._cube_body]
        dropped = bool(
            cube[2] < -self.half or max(abs(cube[0]), abs(cube[1])) > self.workspace + self.half
        )
        if dropped:
            violations.append(
                {
                    "rule": "object_dropped_outside_workspace",
                    "severity": self.sev["object_dropped_outside_workspace"],
                }
            )
        dist = float(np.linalg.norm(cube[:2] - self._target[:2]))
        resting = bool(cube[2] < self.half + 0.005 and np.linalg.norm(d.qvel[3:6]) < 0.05)
        success = bool(dist <= self.tolerance and resting and d.ctrl[3] == 0.0)
        reward = 1.0 if success else -dist
        info = {"success": success, "violations": violations, "object_distance": dist}
        return self._obs(), reward, success or dropped, info

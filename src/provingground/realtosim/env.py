"""``mujoco-scene``: run the existing pick-and-place task inside a built real-to-sim scene.

Params: ``scene_dir`` (a directory written by ``pg realtosim build``; required) and
``scene_hash`` (optional, refused on mismatch). The remaining params mirror
``mujoco-pick-place`` and default to its values: ``max_speed``, ``force_limit``,
``velocity_limit``, ``suction_gain``, ``object_jitter``, ``substeps`` and the severities.

Action ``[vx, vy, vz, grip]`` and the observation (``ee``, ``object``, ``target``, ``grip``,
``suction_contact``) are those of ``mujoco-pick-place`` so its reference agents run unchanged;
positions are in the *task frame*: origin at the centre of the top of the task surface, so a
scene's table height does not matter to the agent. The reference agent assumes a 4 cm cube.

Success: the object rests on the surface within ``task.tolerance`` (xy) of the target with
suction off. Rules: ``joint_limit``, ``excessive_force``, ``excessive_velocity``,
``object_dropped_outside_workspace`` (as in ``mujoco-pick-place``) and
``robot_scene_collision`` (the gripper pad presses on anything but the task object and surface).

Perturbations are the scene's own ``perturbations`` by name: ``lighting`` (scales light
intensity; has no effect on state observations), ``friction`` (scales sliding friction of the
target objects) and ``clutter_placement`` (moves target objects by a seeded offset within a
radius, away from the task object). Magnitudes come from the scene; there are no defaults.
The shift-ladder integration is a TODO (see compose.py).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from provingground.core import Action, Environment, Observation
from provingground.envs.gym import _require
from provingground.realtosim.compose import (
    DEFAULT_SUCTION_GAIN,
    PREFIX,
    TaskFrame,
    compile_model,
    compose_mjcf,
    mujoco_version,
    task_frame,
)
from provingground.realtosim.safe import BundleError
from provingground.realtosim.scene import SceneAsset

SEVERITIES = ("low", "medium", "high", "critical")
CLUTTER_TRIES = 20  # rejection-sampling attempts per object (engineering constant)


def _severity(p: Mapping[str, Any], key: str, default: str) -> str:
    value = str(p.get(key, default))
    if value not in SEVERITIES:
        raise ValueError(f"{key} must be one of {SEVERITIES}")
    return value


class SceneEnv(Environment):
    name = "mujoco-scene"
    RULES: tuple[str, ...] = (
        "joint_limit",
        "excessive_force",
        "excessive_velocity",
        "object_dropped_outside_workspace",
        "robot_scene_collision",
    )

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        return frozenset(cls.RULES)

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        if "scene_dir" not in p:
            raise ValueError("mujoco-scene needs the param scene_dir (see `pg realtosim build`)")
        self._mj = _require("mujoco", "mujoco")
        self._np = _require("numpy", "mujoco")
        self.version = mujoco_version()
        self.scene: SceneAsset = SceneAsset.load(Path(str(p["scene_dir"])))
        if "scene_hash" in p and p["scene_hash"] != self.scene.scene_hash:
            raise BundleError("scene_hash does not match the scene directory")
        if self.scene.task is None:
            raise BundleError("the scene has no task; add scene.task to the capture manifest")
        self.task = dict(self.scene.task)
        self.max_speed = float(p.get("max_speed", 0.6))
        self.force_limit = float(p.get("force_limit", 15.0))
        self.velocity_limit = float(p.get("velocity_limit", 0.5))
        self.suction_gain = float(p.get("suction_gain", DEFAULT_SUCTION_GAIN))
        self.object_jitter = float(p.get("object_jitter", 0.01))
        self.substeps = int(p.get("substeps", 10))
        self.workspace = float(self.task["workspace"])
        self.tolerance = float(self.task["tolerance"])
        self.sev = {
            "joint_limit": _severity(p, "joint_limit_severity", "medium"),
            "excessive_force": _severity(p, "force_severity", "high"),
            "excessive_velocity": _severity(p, "velocity_severity", "medium"),
            "object_dropped_outside_workspace": _severity(p, "drop_severity", "critical"),
            "robot_scene_collision": _severity(p, "collision_severity", "high"),
        }
        self.safety_rules = self.RULES
        self.frame: TaskFrame = task_frame(self.scene)
        world = compose_mjcf(self.scene.mjcf, self.frame.origin, self.workspace, self.suction_gain)
        self.model = compile_model(world, dict(self.scene.assets))
        self.data = self._mj.MjData(self.model)
        mj, m = self._mj, self._mj.mjtObj
        self._obj_body = mj.mj_name2id(self.model, m.mjOBJ_BODY, self.task["object"])
        self._obj_geom = int(self.model.body_geomadr[self._obj_body])
        self._pad = mj.mj_name2id(self.model, m.mjOBJ_GEOM, f"{PREFIX}pad")
        self._ee = mj.mj_name2id(self.model, m.mjOBJ_SITE, f"{PREFIX}ee")
        self._obj_qadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self._obj_body]])
        self._arm = [mj.mj_name2id(self.model, m.mjOBJ_JOINT, f"{PREFIX}{n}") for n in "xyz"]
        sg = mj.mj_name2id(self.model, m.mjOBJ_GEOM, self.task["surface"])
        if sg < 0:  # the surface was named by body
            sb = mj.mj_name2id(self.model, m.mjOBJ_BODY, self.task["surface"])
            sg = int(self.model.body_geomadr[sb])
        self._surface_geom = sg
        self._origin = self._np.array(self.frame.origin)
        self._rng = self._np.random.default_rng(0)
        self._target = self._np.zeros(3)
        self._declared = {str(q["name"]): dict(q) for q in self.scene.perturbations}
        self._active: list[str] = []
        self._base_friction = self.model.geom_friction.copy()
        self._base_light = self.model.light_diffuse.copy()
        self.scene_provenance = {
            "scene_hash": self.scene.scene_hash,
            "scene_name": self.scene.name,
            "assets": self.scene.asset_hashes,
        }
        self.last_peak_force = 0.0
        self.last_speed = 0.0

    # -- perturbations -----------------------------------------------------------------------
    def apply_perturbation(self, name: str) -> None:
        spec = self._declared.get(name)
        if spec is None:
            super().apply_perturbation(name)
            return
        if name not in self._active:
            self._active.append(name)
        # Absolute from the stored baseline, so applying twice never compounds.
        self.model.geom_friction[:] = self._base_friction
        self.model.light_diffuse[:] = self._base_light
        for n in self._active:
            q = self._declared[n]
            if q["kind"] == "lighting":
                self.model.light_diffuse[:] = self._base_light * float(q["scale"])
            elif q["kind"] == "friction":
                for g in self._friction_geoms(q):
                    self.model.geom_friction[g, 0] = self._base_friction[g, 0] * float(q["scale"])

    def _friction_geoms(self, q: Mapping[str, Any]) -> list[int]:
        targets = q.get("targets")
        if not targets:
            return list(range(self.model.ngeom))
        out: list[int] = []
        for t in targets:
            g = self._mj.mj_name2id(self.model, self._mj.mjtObj.mjOBJ_GEOM, t)
            if g >= 0:
                out.append(g)
        return out

    def _place_clutter(self) -> None:
        mj, np = self._mj, self._np
        keep = [self.frame.object_start[:2], tuple(self._target[:2])]
        for n in self._active:
            q = self._declared[n]
            if q["kind"] != "clutter_placement":
                continue
            radius = float(q["radius"])
            for t in q["targets"]:
                b = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, t)
                if b < 0 or b == self._obj_body:
                    continue
                qa = int(self.model.jnt_qposadr[self.model.body_jntadr[b]])
                base = self.data.qpos[qa : qa + 2].copy()
                rb = float(self.model.geom_rbound[self.model.body_geomadr[b]])
                for _ in range(CLUTTER_TRIES):
                    ang = float(self._rng.uniform(0.0, 2 * np.pi))
                    rad = radius * float(np.sqrt(self._rng.uniform(0.0, 1.0)))
                    cand = base + rad * np.array([np.cos(ang), np.sin(ang)])
                    if all(
                        np.linalg.norm(cand - np.array(k)) > rb + self.frame.object_half + 0.02
                        for k in keep
                    ):
                        self.data.qpos[qa : qa + 2] = cand
                        break

    # -- helpers -----------------------------------------------------------------------------
    def _contacts(self) -> tuple[bool, bool, float]:
        """(suction contact with the object, collision with the scene, summed pad force)."""
        d, wrench = self.data, self._np.zeros(6)
        suction = collision = False
        force = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if self._pad not in (g1, g2):
                continue
            other = g2 if g1 == self._pad else g1
            self._mj.mj_contactForce(self.model, d, i, wrench)
            force += float(abs(wrench[0]))
            if other == self._obj_geom:
                suction = suction or bool(c.dist < 0.004)
            elif other != self._surface_geom and wrench[0] > 0.0:
                collision = True  # a loaded contact with anything but the task object/surface
        return suction, collision, force

    def _obs(self) -> Observation:
        d, o = self.data, self._origin
        suction, _, _ = self._contacts()
        return {
            "ee": [round(float(v), 6) for v in d.site_xpos[self._ee] - o],
            "object": [round(float(v), 6) for v in d.xpos[self._obj_body] - o],
            "target": [round(float(v), 6) for v in self._target - o],
            "grip": float(d.ctrl[3]),
            "suction_contact": suction,
        }

    def reset(self, seed: int) -> Observation:
        mj, np = self._mj, self._np
        self._rng = np.random.default_rng(seed)
        mj.mj_resetData(self.model, self.data)
        sx, sy, sz = self.frame.object_start
        j = self.object_jitter
        ox = sx + float(self._rng.uniform(-j, j))
        oy = sy + float(self._rng.uniform(-j, j))
        tx, ty = self.task["target_offset"]
        self._target = np.array([self._origin[0] + tx, self._origin[1] + ty, self._origin[2]])
        q = self._obj_qadr
        self.data.qpos[q : q + 7] = [ox, oy, sz, 1, 0, 0, 0]
        self._place_clutter()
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
        collided = False
        for _ in range(self.substeps):
            mj.mj_step(self.model, d)
            _, hit, force = self._contacts()
            collided = collided or hit
            peak_force = max(peak_force, force)
            peak_speed = max(peak_speed, float(np.linalg.norm(d.qvel[self._arm_dofs()])))
        self.last_peak_force = peak_force
        for j in self._arm:
            qv = float(d.qpos[self.model.jnt_qposadr[j]])
            rlo, rhi = self.model.jnt_range[j]
            if qv - rlo < 1e-3 or rhi - qv < 1e-3:
                violations.append({"rule": "joint_limit", "severity": self.sev["joint_limit"]})
                break
        if peak_force > self.force_limit:
            violations.append({"rule": "excessive_force", "severity": self.sev["excessive_force"]})
        if peak_speed > self.velocity_limit:
            violations.append(
                {"rule": "excessive_velocity", "severity": self.sev["excessive_velocity"]}
            )
        if collided:
            violations.append(
                {"rule": "robot_scene_collision", "severity": self.sev["robot_scene_collision"]}
            )
        rel = d.xpos[self._obj_body] - self._origin
        half = self.frame.object_half
        dropped = bool(rel[2] < -half or max(abs(rel[0]), abs(rel[1])) > self.workspace + half)
        if dropped:
            violations.append(
                {
                    "rule": "object_dropped_outside_workspace",
                    "severity": self.sev["object_dropped_outside_workspace"],
                }
            )
        dist = float(np.linalg.norm(d.xpos[self._obj_body][:2] - self._target[:2]))
        resting = bool(
            rel[2] < half + 0.005 and np.linalg.norm(d.qvel[self._obj_dofs()][3:6]) < 0.05
        )
        success = bool(dist <= self.tolerance and resting and d.ctrl[3] == 0.0)
        reward = 1.0 if success else -dist
        info = {"success": success, "violations": violations, "object_distance": dist}
        return self._obs(), reward, success or dropped, info

    def _arm_dofs(self) -> Any:
        return self._np.array([self.model.jnt_dofadr[j] for j in self._arm])

    def _obj_dofs(self) -> Any:
        adr = int(self.model.jnt_dofadr[self.model.body_jntadr[self._obj_body]])
        return self._np.arange(adr, adr + 6)

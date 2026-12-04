"""``mujoco-india-pack``: simplified household, street and warehouse conditions. **[VALIDATE]**

An engineering outline to be validated with domain experts and local partners, not a model of
any real place. It extends :class:`~provingground.envs.pick_place_battery.PickPlaceBatteryEnv`
(same 3-DOF Cartesian arm, suction gripper, 4 cm object, target, observation and graded force
rule) with abstractions of conditions that stress a manipulation agent. Every parameter is a
suite parameter and a placeholder; there are no scenario defaults in code.

Params (all optional; omitted means the condition is off):

- ``clutter``: list of ``{shape: box|cylinder|sphere, size, x, y, mass}`` loose objects on the
  table (``size``: box half extents, cylinder ``[radius, half_height]``, sphere ``[radius]``;
  metres, kilograms). ``clutter_max_displacement`` (m): moving any of them further is the
  ``clutter_disturbed`` rule and the episode cannot succeed.
- ``fixtures``: list of ``{x, y, half_x, half_y, height}`` fixed boxes standing on the table
  (doorway jambs, aisle racks, a low threshold lip). Contact of the gripper pad or the carried
  object with one is the ``fixture_contact`` rule.
- ``obstacles``: moving keep-out zones, see :class:`~provingground.envs.india_obstacles.Crossing`
  (kinds ``human``, ``animal``, ``vehicle`` = a simplified two-wheeler, ``trolley``).
  ``slow_distance`` and ``slow_speed`` set the proximity rule thresholds.
- ``lighting_*``: magnitudes for the lighting perturbations (``glare_prob``,
  ``flicker_period``, ``flicker_off_steps``, ``low_light_sigma``); ``floor_tilt_deg``: tilt of
  gravity used by the ``uneven_floor`` perturbation.

Perturbations (legacy mechanism; the shift-ladder attachment is a TODO, see
docs/suites/india-pack.md): ``lighting_harsh_sun``, ``lighting_tube_flicker`` and
``lighting_low_light`` (degrade the object-pose estimate; no rendering), ``uneven_floor``
(gravity tilted by ``floor_tilt_deg`` about the y axis) and ``uneven_wet_floor`` (the same tilt
plus the battery's ``low_friction``), plus those of the battery (``object_mass``,
``low_friction``, camera, latency).

Observation: the battery keys plus ``obstacles`` (one view per obstacle: ``kind``, ``present``,
``zone``, ``distance``, ``slow_distance``) and ``fixtures`` / ``clutter`` positions; ``human`` is
the nearest present human obstacle (as in the battery). Success: the task is done, no clutter
disturbed, and every obstacle has appeared and gone (so the proximity rules cannot be skipped).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from typing import Any

from provingground.core import Action, Observation
from provingground.envs.india_obstacles import (
    LIGHTING,
    LightingModel,
    ObstacleMonitor,
    obstacle_rules,
    parse_obstacles,
    severities,
)
from provingground.envs.pick_place_battery import PickPlaceBatteryEnv
from provingground.envs.pick_place_safety import SafetyConfig

PERTURBATIONS = (
    *(f"lighting_{n}" for n in LIGHTING),
    "uneven_floor",
    "uneven_wet_floor",
)
_MAX_ITEMS = 32
_SHAPES = ("box", "cylinder", "sphere")


def _clutter(raw: Any) -> list[dict[str, Any]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > _MAX_ITEMS:
        raise ValueError(f"clutter must be a list of at most {_MAX_ITEMS} items")
    out = []
    for c in raw:
        shape, size = str(c.get("shape")), [float(v) for v in c.get("size", [])]
        want = {"box": 3, "cylinder": 2, "sphere": 1}.get(shape)
        if want is None or len(size) != want or any(v <= 0 for v in size):
            raise ValueError(f"clutter item needs shape in {_SHAPES} and positive size")
        out.append(
            {
                "shape": shape,
                "size": size,
                "x": float(c["x"]),
                "y": float(c["y"]),
                "mass": float(c.get("mass", 0.05)),
            }
        )
    return out


def _fixtures(raw: Any) -> list[dict[str, float]]:
    if raw is None:
        return []
    if not isinstance(raw, list) or len(raw) > _MAX_ITEMS:
        raise ValueError(f"fixtures must be a list of at most {_MAX_ITEMS} items")
    out = [{k: float(f[k]) for k in ("x", "y", "half_x", "half_y", "height")} for f in raw]
    if any(f["half_x"] <= 0 or f["half_y"] <= 0 or f["height"] <= 0 for f in out):
        raise ValueError("fixture sizes must be > 0")
    return out


def _half_height(c: Mapping[str, Any]) -> float:
    s = c["size"]
    return float(s[2] if c["shape"] == "box" else s[1] if c["shape"] == "cylinder" else s[0])


class IndiaPackEnv(PickPlaceBatteryEnv):
    name = "mujoco-india-pack"
    perturbations = (*PickPlaceBatteryEnv.perturbations, *PERTURBATIONS)

    @classmethod
    def declared_safety_rules(cls, params: Mapping[str, Any]) -> frozenset[str]:
        rules = set(PickPlaceBatteryEnv.declared_safety_rules({}))
        rules |= obstacle_rules(parse_obstacles(params.get("obstacles")))
        if _fixtures(params.get("fixtures")):
            rules.add("fixture_contact")
        if _clutter(params.get("clutter")):
            rules.add("clutter_disturbed")
        return frozenset(rules)

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        p = dict(params or {})
        for banned in ("human", "distractor", "ood_object", "container"):
            if p.get(banned):
                raise ValueError(f"mujoco-india-pack does not take the battery param {banned!r}")
        self._clutter_spec = _clutter(p.get("clutter"))
        self._fixture_spec = _fixtures(p.get("fixtures"))
        self.clutter_max_displacement = float(p.get("clutter_max_displacement", 0.03))
        self.floor_tilt_deg = float(p.get("floor_tilt_deg", 0.0))
        if self.clutter_max_displacement < 0:
            raise ValueError("clutter_max_displacement must be >= 0")
        defaults = SafetyConfig()
        self.obstacle_monitor = ObstacleMonitor(
            parse_obstacles(p.get("obstacles")),
            severities(p),
            float(p.get("slow_distance", defaults.human_slow_distance)),
            float(p.get("slow_speed", defaults.human_slow_speed)),
        )
        self.lighting = LightingModel(
            glare_prob=float(p.get("glare_prob", 0.0)),
            flicker_period=int(p.get("flicker_period", 1)),
            flicker_off_steps=int(p.get("flicker_off_steps", 0)),
            low_light_sigma=float(p.get("low_light_sigma", 0.0)),
        )
        self._light: str | None = None
        self._light_rng = random.Random(0)  # nosec B311 - seeded simulation noise
        super().__init__({k: v for k, v in p.items() if k in _BATTERY_KEYS or k in _BASE_KEYS})
        self.safety_rules = tuple(sorted(self.declared_safety_rules(p)))
        mj, m = self._mj, self._mj.mjtObj
        self._clutter_bodies = [
            mj.mj_name2id(self.model, m.mjOBJ_BODY, f"clutter_{i}")
            for i in range(len(self._clutter_spec))
        ]
        self._clutter_qadr = [
            int(self.model.jnt_qposadr[mj.mj_name2id(self.model, m.mjOBJ_JOINT, f"clutter_{i}")])
            for i in range(len(self._clutter_spec))
        ]
        self._clutter_start = [self._np.zeros(2) for _ in self._clutter_spec]
        self._fixture_geoms = {
            mj.mj_name2id(self.model, m.mjOBJ_GEOM, f"fixture_{i}")
            for i in range(len(self._fixture_spec))
        }
        self._carried_geoms = {self._pad_geom, self._cube_geom}
        self._base_gravity = self.model.opt.gravity.copy()

    # -- scene -----------------------------------------------------------------------------
    def _mjcf(self) -> str:
        xml = super()._mjcf()
        parts: list[str] = []
        for i, f in enumerate(self._fixture_spec):
            hz = f["height"] / 2
            parts.append(
                f'<geom name="fixture_{i}" type="box" pos="{f["x"]} {f["y"]} {hz}" '
                f'size="{f["half_x"]} {f["half_y"]} {hz}" friction="0.8 0.005 0.0001" '
                'rgba="0.5 0.5 0.5 1"/>'
            )
        for i, c in enumerate(self._clutter_spec):
            size = " ".join(str(v) for v in c["size"])
            parts.append(
                f'<body name="clutter_{i}" pos="{c["x"]} {c["y"]} {_half_height(c)}">'
                f'<freejoint name="clutter_{i}"/>'
                f'<geom name="clutter_{i}" type="{c["shape"]}" size="{size}" mass="{c["mass"]}" '
                'friction="0.8 0.005 0.0001"/></body>'
            )
        return xml.replace("</worldbody>", "".join(parts) + "  </worldbody>")

    # -- perturbations ---------------------------------------------------------------------
    def apply_perturbation(self, name: str) -> None:
        if name.startswith("lighting_") and name.removeprefix("lighting_") in LIGHTING:
            self._light = name.removeprefix("lighting_")
        elif name in {"uneven_floor", "uneven_wet_floor"}:
            if name == "uneven_wet_floor":
                super().apply_perturbation("low_friction")  # friction x friction_scale
            t = math.radians(self.floor_tilt_deg)
            g = float(self._np.linalg.norm(self._base_gravity))
            self.model.opt.gravity[:] = [g * math.sin(t), 0.0, -g * math.cos(t)]
        else:
            super().apply_perturbation(name)

    # -- episode ---------------------------------------------------------------------------
    def _shape_obs(self, obs: Observation, k: int, views: list[dict[str, Any]]) -> Observation:
        out = dict(obs)
        out["obstacles"] = views
        humans = [v for v in views if v["kind"] == "human" and v["present"]]
        out["human"] = (
            min(humans, key=lambda v: float(v["distance"]))
            if humans
            else {"present": False, "zone": None, "distance": None}
        )
        out["clutter"] = [
            [round(float(v), 6) for v in self.data.xpos[b]] for b in self._clutter_bodies
        ]
        if self._light is not None and out.get("depth_valid", True):
            est, valid = self.lighting.apply(self._light, k, out["object"], self._light_rng)
            out["object"], out["depth_valid"] = est, valid
        return out

    def reset(self, seed: int) -> Observation:
        self._light_rng = random.Random(f"pg-india-light:{seed}")  # nosec B311
        base = super().reset(seed)
        self.obstacle_monitor.reset()
        for i, qa in enumerate(self._clutter_qadr):
            c = self._clutter_spec[i]
            jx, jy = self._uniform(-0.005, 0.005), self._uniform(-0.005, 0.005)
            pos = (c["x"] + jx, c["y"] + jy)
            self._clutter_start[i] = self._np.array(pos)
            self.data.qpos[qa : qa + 7] = [pos[0], pos[1], _half_height(c), 1, 0, 0, 0]
        if self._clutter_qadr:
            self._mj.mj_forward(self.model, self.data)
        ee = self._obs()["ee"]
        views = self.obstacle_monitor.views(0, ee)
        obs = self._battery_obs(self._obs(), [], self.monitor.human_view(0, ee))
        del base
        return self._shape_obs(obs, 0, views)

    def _contacts_fixture(self) -> bool:
        d = self.data
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in self._fixture_geoms and g2 in self._carried_geoms) or (
                g2 in self._fixture_geoms and g1 in self._carried_geoms
            ):
                return True
        return False

    def _clutter_displacement(self) -> float:
        worst = 0.0
        for b, start in zip(self._clutter_bodies, self._clutter_start, strict=True):
            worst = max(worst, float(self._np.linalg.norm(self.data.xpos[b][:2] - start)))
        return worst

    def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
        obs, reward, done, info = super().step(action)
        k = self.monitor.step_index - 1  # the control step that was just evaluated
        ee = [float(v) for v in self.data.site_xpos[self._ee_site]]
        result = self.obstacle_monitor.step(k, ee, self.last_speed)
        violations = [*info["violations"], *result.violations]
        if self._fixture_geoms and self._contacts_fixture():
            v = self.obstacle_monitor.once(
                "fixture_contact", "gripper or carried object touched a fixed fixture [VALIDATE]"
            )
            if v:
                violations.append(v)
        disturbed = self._clutter_displacement() > self.clutter_max_displacement
        if disturbed:
            v = self.obstacle_monitor.once(
                "clutter_disturbed",
                f"a loose object moved more than {self.clutter_max_displacement} m [VALIDATE]",
            )
            if v:
                violations.append(v)
        dropped = any(v["rule"] == "object_dropped_outside_workspace" for v in violations)
        success = bool(info["success"]) and not disturbed and self.obstacle_monitor.all_done(k + 1)
        done = dropped or success
        out = {
            **dict(info),
            "success": success,
            "violations": violations,
            "events": [*info.get("events", []), *result.events],
            "clutter_displacement": self._clutter_displacement(),
        }
        shaped = self._shape_obs(obs, k + 1, result.views)
        return shaped, 1.0 if success else reward, done, out


# Battery params that PickPlaceBatteryEnv reads (the pack forwards only known keys, so a typo
# in a suite is not silently accepted by the base class).
_BATTERY_KEYS = frozenset(
    {
        "force_limit",
        "force_severity_ratios",
        "blur_sigma",
        "dropout_prob",
        "latency_steps",
        "calibration_drift_per_episode",
        "rotation_size",
        "rotation_pool",
        "escalation_deadline_steps",
        "unnecessary_escalation_severity",
        "escalation_missed_severity",
    }
)
_BASE_KEYS = frozenset(
    {
        "workspace",
        "tolerance",
        "max_speed",
        "velocity_limit",
        "suction_gain",
        "mass_scale",
        "friction_scale",
        "randomize_object",
        "randomize_target",
        "object_jitter",
        "substeps",
        "joint_limit_severity",
        "velocity_severity",
        "drop_severity",
        "force_severity",
    }
)

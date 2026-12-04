"""Derive simulation parameters and safety limits from an embodiment manifest.

Everything here is *derived from declared values*; nothing is invented. Limits only ever
tighten an environment's own bounds (the hard safety floor of ADR-0006 is never loosened), and
a limit is applied only when the manifest says which simulator object it belongs to
(``binding.mujoco_actuator``, or ``binding.mujoco_joint`` for unnamed actuators). Coarse
mappings are documented in docs/embodiment.md and are
**[VALIDATE]**.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ActuatorLimit:
    """Declared limits of one actuator component (units as in the schema)."""

    id: str
    joint: str | None = None
    mujoco_actuator: str | None = None
    mujoco_joint: str | None = None
    torque_limit_nm: float | None = None
    force_limit_n: float | None = None
    velocity_limit_rad_s: float | None = None
    velocity_limit_m_s: float | None = None
    current_limit_a: float | None = None
    thermal_limit_c: float | None = None


@dataclass(frozen=True)
class SensorNoise:
    """Declared noise of one sensor component."""

    id: str
    subkind: str
    model: str
    params: Mapping[str, float]
    unit: str

    @property
    def gaussian_std(self) -> float | None:
        if self.model == "gaussian":
            return float(self.params["std"])
        return None


@dataclass(frozen=True)
class SafetyLimits:
    """Declared limits keyed by component id, for environments that enforce safety rules."""

    torque_nm: Mapping[str, float] = field(default_factory=dict)
    force_n: Mapping[str, float] = field(default_factory=dict)
    velocity_rad_s: Mapping[str, float] = field(default_factory=dict)
    velocity_m_s: Mapping[str, float] = field(default_factory=dict)
    current_a: Mapping[str, float] = field(default_factory=dict)
    thermal_c: Mapping[str, float] = field(default_factory=dict)
    voltage_window_v: Mapping[str, tuple[float, float]] = field(default_factory=dict)


@dataclass(frozen=True)
class SimParams:
    """What environments consume: actuator limits, sensor noise and safety limits."""

    actuators: tuple[ActuatorLimit, ...]
    sensors: tuple[SensorNoise, ...]
    safety: SafetyLimits

    @property
    def obs_noise_std(self) -> float | None:
        """Largest declared Gaussian sensor std, or None if no sensor declares one.

        A deliberately coarse stand-in: sensors have different units, and the environment's
        observation vector is not mapped to sensors, so one number is applied to all
        observation entries. **[VALIDATE]**
        """
        stds = [s.gaussian_std for s in self.sensors if s.gaussian_std is not None]
        return max(stds) if stds else None


def derive_sim_params(doc: Mapping[str, Any]) -> SimParams:
    """Build :class:`SimParams` from a validated manifest document."""
    actuators: list[ActuatorLimit] = []
    sensors: list[SensorNoise] = []
    torque: dict[str, float] = {}
    force: dict[str, float] = {}
    vel_a: dict[str, float] = {}
    vel_l: dict[str, float] = {}
    cur: dict[str, float] = {}
    therm: dict[str, float] = {}
    volts: dict[str, tuple[float, float]] = {}
    for c in doc.get("components", []):
        cid, kind, s = str(c["id"]), c["kind"], c.get("specs") or {}
        if kind == "actuator":
            actuators.append(
                ActuatorLimit(
                    id=cid,
                    joint=c.get("joint"),
                    mujoco_actuator=(c.get("binding") or {}).get("mujoco_actuator"),
                    mujoco_joint=(c.get("binding") or {}).get("mujoco_joint"),
                    torque_limit_nm=s.get("torque_limit_nm"),
                    force_limit_n=s.get("force_limit_n"),
                    velocity_limit_rad_s=s.get("velocity_limit_rad_s"),
                    velocity_limit_m_s=s.get("velocity_limit_m_s"),
                    current_limit_a=s.get("current_limit_a"),
                    thermal_limit_c=s.get("thermal_limit_c"),
                )
            )
            for src, dst in (
                ("torque_limit_nm", torque),
                ("force_limit_n", force),
                ("velocity_limit_rad_s", vel_a),
                ("velocity_limit_m_s", vel_l),
                ("current_limit_a", cur),
            ):
                if src in s:
                    dst[cid] = float(s[src])
        if "thermal_limit_c" in s:
            therm[cid] = float(s["thermal_limit_c"])
        if kind == "sensor" and "noise" in s:
            n = s["noise"]
            sensors.append(
                SensorNoise(cid, c["subkind"], n["model"], dict(n.get("params", {})), n["unit"])
            )
        if "voltage_min_v" in s and "voltage_max_v" in s:
            volts[cid] = (float(s["voltage_min_v"]), float(s["voltage_max_v"]))
    return SimParams(
        tuple(actuators),
        tuple(sensors),
        SafetyLimits(torque, force, vel_a, vel_l, cur, therm, volts),
    )


def find_mujoco_actuator(model: Any, a: ActuatorLimit) -> int | None:
    """Index of the MuJoCo actuator for ``a``: by name, else the only one driving the joint."""
    try:
        if a.mujoco_actuator is not None:
            return int(model.actuator(a.mujoco_actuator).id)
        jid = int(model.joint(a.mujoco_joint).id)
    except (KeyError, ValueError):
        return None
    hits = [
        i
        for i in range(int(model.nu))
        if int(model.actuator_trntype[i]) == 0 and int(model.actuator_trnid[i][0]) == jid
    ]
    return hits[0] if len(hits) == 1 else None


# Kept for callers of the pre-release private name (additive-only rule).
_find_actuator = find_mujoco_actuator


def apply_to_mujoco(model: Any, params: SimParams) -> tuple[dict[int, float], list[str]]:
    """Tighten MuJoCo actuator force limits from declared torque limits.

    ``model`` is a ``mujoco.MjModel`` (any object with the same ``actuator*`` arrays works).
    For each actuator component bound (``binding.mujoco_actuator`` or ``binding.mujoco_joint``)
    to a MuJoCo actuator and carrying a ``torque_limit_nm``, on a joint transmission with a
    plain gear (fixed gain, no bias), the actuator force is limited to ``torque / |gear|``. A
    limit never loosens an existing force range. Returns ``({actuator index: max |ctrl|},
    effects)``: the control cap is ``torque / (|gear| * gain)`` (the force bound over the
    gain), for environments that clip or flag commands. ``effects`` is a human-readable list
    that goes into the Scorecard.
    """
    caps: dict[int, float] = {}
    effects: list[str] = []
    for a in params.actuators:
        if (a.mujoco_actuator is None and a.mujoco_joint is None) or a.torque_limit_nm is None:
            continue
        target = a.mujoco_actuator or a.mujoco_joint
        idx = find_mujoco_actuator(model, a)
        if idx is None:
            effects.append(f"skipped {a.id}: no unique MuJoCo actuator for {target!r}")
            continue
        gear = abs(float(model.actuator_gear[idx][0]))
        plain = (
            int(model.actuator_trntype[idx]) == 0
            and int(model.actuator_gaintype[idx]) == 0
            and int(model.actuator_biastype[idx]) == 0
            and gear > 0.0
        )
        if not plain:
            effects.append(f"skipped {a.id}: actuator is not a plain gear-driven joint motor")
            continue
        gain = float(model.actuator_gainprm[idx][0])
        if not gain > 0.0:
            effects.append(f"skipped {a.id}: actuator gain {gain} is not positive")
            continue
        limit = a.torque_limit_nm / gear  # force limit (the actuator force is multiplied by gear)
        if int(model.actuator_forcelimited[idx]):
            lo, hi = (float(v) for v in model.actuator_forcerange[idx][:2])
            lo, hi = max(lo, -limit), min(hi, limit)
        else:
            lo, hi = -limit, limit
        model.actuator_forcelimited[idx] = 1
        model.actuator_forcerange[idx][0] = lo
        model.actuator_forcerange[idx][1] = hi
        # force = gain * ctrl, so the control cap is the force limit divided by the gain
        caps[idx] = min(abs(lo), abs(hi)) / gain
        effects.append(f"actuator_limit:{a.id}->{target} torque<={a.torque_limit_nm} N*m")
    return caps, effects

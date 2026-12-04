"""Component fault library (ADR-0016 part 2).

A fault is tagged to one component id of an embodiment manifest and validated against that
component's kind. Faults are deterministic from the episode seed, follow an onset/duration
schedule, and are applied inside the environment: the agent is never told (ADR-0012). All
default parameters and schedules live in ``fault_defaults.json`` and are **[VALIDATE]**; nothing
here is a claim about real hardware, and a fault model is a simplification.

Library
-------
==========================  ===========================  =====  ==========================
type                        component                    level  effect
==========================  ===========================  =====  ==========================
``encoder_dropout``         sensor / encoder             S2     reading held at last value
``encoder_quantisation``    sensor / encoder             S2     reading rounded to a step
``ft_drift``                sensor / force_torque        S2     linear drift of the reading
``imu_bias``                sensor / imu                 S2     constant offset
``imu_bias_walk``           sensor / imu                 S2     random-walk offset
``bus_latency``             interface (any bus)          S3     commands delayed
``bus_packet_loss``         interface (any bus)          S3     command frames dropped (held)
``driver_thermal_derating`` actuator / driver            S3     torque scaled down over a ramp
``power_brownout``          power (any)                  S3     torque scaled down downstream
``compute_throttle``        compute                      S3     control rate reduced / delayed
==========================  ===========================  =====  ==========================

Shift-ladder integration point
------------------------------
INTEGRATION POINT (PR #39, ``shift_ladder`` schema): faults carry a ``level`` label (S2 sensor
realism, S3 dynamics mismatch) and are activated through the environment's existing
``apply_perturbation("fault:<id>")`` hook, so they run today without #39. :func:`ladder_level`
is the single place to map a fault to whatever level object #39 defines.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from provingground._json import JSONLimitError, check_depth, loads_bounded
from provingground.embodiment.sim import ActuatorLimit, derive_sim_params, find_mujoco_actuator
from provingground.jcs import canonicalize
from provingground.schemas import load_json_schema

FAULT_SCHEMA_VERSION = "0.1.0"
FAULT_SCHEMA_FILE = "faults.v0.schema.json"
DEFAULTS_FILE = Path(__file__).with_name("fault_defaults.json")
PERTURBATION_PREFIX = "fault:"
MAX_REPORTED_ERRORS = 20
MAX_SPEC_BYTES = 1_048_576  # engineering limit [VALIDATE]
MAX_DEPTH = 16


class FaultError(ValueError):
    """The fault spec is malformed or inconsistent with the manifest."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        shown = "; ".join(errors[:MAX_REPORTED_ERRORS])
        more = len(errors) - MAX_REPORTED_ERRORS
        super().__init__(
            f"invalid fault spec: {shown}" + (f"; ... and {more} more" if more > 0 else "")
        )


# -- fault types ------------------------------------------------------------------------------
@dataclass(frozen=True)
class FaultType:
    name: str
    kind: str
    subkinds: tuple[str, ...] | None  # None: any sub-kind of the kind
    params: Mapping[str, str]  # param name -> constraint name (see _CHECKS)
    effect: str


_CHECKS: dict[str, tuple[Callable[[float], bool], str]] = {
    "prob": (lambda v: 0.0 <= v <= 1.0, "a finite number in [0, 1]"),
    "pos": (lambda v: v > 0.0, "a finite number > 0"),
    "nonneg": (lambda v: v >= 0.0, "a finite number >= 0"),
    "number": (lambda v: True, "a finite number"),
    "posint": (lambda v: float(v).is_integer() and v >= 1, "a finite integer >= 1"),
    "nonnegint": (lambda v: float(v).is_integer() and v >= 0, "a finite integer >= 0"),
}

_T = FaultType
FAULT_TYPES: dict[str, FaultType] = {
    t.name: t
    for t in (
        _T("encoder_dropout", "sensor", ("encoder",), {"drop_prob": "prob"}, "reading held"),
        _T("encoder_quantisation", "sensor", ("encoder",), {"step": "pos"}, "reading rounded"),
        _T("ft_drift", "sensor", ("force_torque",), {"drift_per_step": "number"}, "linear drift"),
        _T("imu_bias", "sensor", ("imu",), {"bias": "number"}, "constant offset"),
        _T("imu_bias_walk", "sensor", ("imu",), {"walk_std": "nonneg"}, "random-walk offset"),
        _T("bus_latency", "interface", None, {"delay_steps": "posint"}, "commands delayed"),
        _T("bus_packet_loss", "interface", None, {"loss_prob": "prob"}, "frames dropped"),
        _T(
            "driver_thermal_derating",
            "actuator",
            ("driver",),
            {"derate_factor": "prob", "ramp_steps": "nonnegint"},
            "torque derated",
        ),
        _T("power_brownout", "power", None, {"sag_fraction": "prob"}, "torque sag"),
        _T(
            "compute_throttle",
            "compute",
            None,
            {"rate_divisor": "posint", "delay_steps": "nonnegint"},
            "control rate reduced",
        ),
    )
}
SENSOR_FAULTS = frozenset(n for n, t in FAULT_TYPES.items() if t.kind == "sensor")


def load_defaults(path: str | Path | None = None) -> dict[str, Any]:
    """The default parameters, levels and schedule (config, not code; **[VALIDATE]**)."""
    data = json.loads(Path(path or DEFAULTS_FILE).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("types"), dict):
        raise FaultError(["fault defaults file is malformed"])
    return data


def ladder_level(fault: Fault) -> str:
    """The shift-ladder level of a fault. INTEGRATION POINT for #39's ``shift_ladder`` schema."""
    return fault.level


@dataclass(frozen=True)
class Fault:
    id: str
    type: str
    component: str
    params: Mapping[str, float]
    onset_step: int
    duration_steps: int | None
    level: str
    obs_indices: tuple[int, ...] | None = None

    @property
    def perturbation(self) -> str:
        return PERTURBATION_PREFIX + self.id

    def active(self, t: int) -> bool:
        end = None if self.duration_steps is None else self.onset_step + self.duration_steps
        return t >= self.onset_step and (end is None or t < end)


@dataclass(frozen=True)
class Subsystem:
    id: str
    name: str
    components: tuple[str, ...]


def default_subsystem(doc: Mapping[str, Any]) -> Subsystem:
    """Joint control: the actuators (motors and drivers) and the encoders of the manifest."""
    ids = [
        str(c["id"])
        for c in doc["components"]
        if c["kind"] == "actuator" or (c["kind"] == "sensor" and c.get("subkind") == "encoder")
    ]
    return Subsystem("joint_control", "Joint control", tuple(sorted(ids)))


@dataclass(frozen=True)
class FaultPlan:
    """A validated set of faults against one manifest. ``document`` is the spec as validated."""

    faults: tuple[Fault, ...]
    subsystems: tuple[Subsystem, ...]
    document: dict[str, Any]
    embodiment: Mapping[str, Any] = field(repr=False, default_factory=dict)

    def fault(self, fault_id: str) -> Fault:
        for f in self.faults:
            if f.id == fault_id:
                return f
        raise KeyError(fault_id)

    def subsystem(self, subsystem_id: str | None = None) -> Subsystem:
        if subsystem_id is None:
            return self.subsystems[0]
        for s in self.subsystems:
            if s.id == subsystem_id:
                return s
        raise FaultError([f"unknown subsystem {subsystem_id!r}"])

    @classmethod
    def from_document(
        cls,
        spec: Any,
        embodiment: Mapping[str, Any],
        *,
        defaults: Mapping[str, Any] | None = None,
    ) -> FaultPlan:
        """Validate ``spec`` against the schema and the manifest; fill defaults from config."""
        defaults = defaults or load_defaults()
        if not isinstance(spec, dict):
            raise FaultError(["a fault spec must be a JSON object"])
        try:
            check_depth(spec, MAX_DEPTH)
        except JSONLimitError as exc:
            raise FaultError([str(exc)]) from exc
        if _has_non_finite(spec):
            raise FaultError(["NaN and Infinity are not allowed anywhere in a fault spec"])
        validator = jsonschema.Draft202012Validator(load_json_schema(FAULT_SCHEMA_FILE))
        errors = [
            f"{_path(e.absolute_path)}: {e.message[:200]}"
            for e in sorted(validator.iter_errors(spec), key=lambda e: _path(e.absolute_path))
        ]
        if errors:
            raise FaultError(errors)
        comps = {str(c["id"]): c for c in embodiment["components"]}
        max_faults = int(defaults.get("max_faults", 0)) or None
        if max_faults is not None and len(spec["faults"]) > max_faults:
            raise FaultError([f"{len(spec['faults'])} faults exceed the limit of {max_faults}"])
        faults: list[Fault] = []
        seen: set[str] = set()
        for i, raw in enumerate(spec["faults"]):
            where = f"faults[{i}]"
            if raw["id"] in seen:
                errors.append(f"{where}.id: duplicate fault id {raw['id']!r}")
            seen.add(raw["id"])
            fault, errs = _build_fault(raw, comps, defaults, where)
            errors.extend(errs)
            if fault is not None:
                faults.append(fault)
        subsystems = _subsystems(spec, embodiment, comps, errors)
        if errors:
            raise FaultError(errors)
        faults.sort(key=lambda f: f.id)
        plan = cls(tuple(faults), subsystems, {}, embodiment)
        return cls(plan.faults, subsystems, plan.resolved_document(), embodiment)

    def resolved_document(self) -> dict[str, Any]:
        """The validated spec with every default filled in; faults sorted by id.

        This, not the file the user wrote, is what a Scorecard records: it is complete, so it does
        not depend on the config defaults of whoever re-checks it.
        """
        faults: list[dict[str, Any]] = []
        for f in self.faults:
            row: dict[str, Any] = {
                "id": f.id,
                "type": f.type,
                "component": f.component,
                "params": {k: f.params[k] for k in sorted(f.params)},
                "schedule": {"onset_step": f.onset_step, "duration_steps": f.duration_steps},
                "level": f.level,
            }
            if f.obs_indices is not None:
                row["target"] = {"obs_indices": list(f.obs_indices)}
            faults.append(row)
        return {
            "faults_schema_version": FAULT_SCHEMA_VERSION,
            "faults": faults,
            "subsystems": [
                {"id": s.id, "name": s.name, "components": list(s.components)}
                for s in self.subsystems
            ],
        }

    def sha256(self) -> str:
        """SHA-256 of the JCS canonical form (faults and subsystems sorted by id)."""
        doc = self.resolved_document()
        doc["subsystems"] = sorted(doc["subsystems"], key=lambda s: s["id"])
        return hashlib.sha256(canonicalize(doc)).hexdigest()


def _has_non_finite(value: Any) -> bool:
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, float) and not math.isfinite(node):
            return True
        if isinstance(node, dict):
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return False


def _path(parts: Any) -> str:
    out = ""
    for p in parts:
        out += f"[{p}]" if isinstance(p, int) else (f".{p}" if out else str(p))
    return out or "<root>"


def _build_fault(
    raw: Mapping[str, Any], comps: Mapping[str, Any], defaults: Mapping[str, Any], where: str
) -> tuple[Fault | None, list[str]]:
    errors: list[str] = []
    ftype = FAULT_TYPES.get(raw["type"])
    if ftype is None:
        return None, [f"{where}.type: unknown fault type {raw['type']!r}"]
    comp = comps.get(raw["component"])
    if comp is None:
        errors.append(f"{where}.component: unknown component id {raw['component']!r}")
    elif comp["kind"] != ftype.kind or (
        ftype.subkinds is not None and comp.get("subkind") not in ftype.subkinds
    ):
        want = ftype.kind + (f" ({'/'.join(ftype.subkinds)})" if ftype.subkinds else "")
        have = comp["kind"] + (f" ({comp['subkind']})" if comp.get("subkind") else "")
        errors.append(
            f"{where}.component: fault {ftype.name!r} needs a {want} component, "
            f"but {raw['component']!r} is a {have}"
        )
    tdefaults = defaults["types"].get(ftype.name, {})
    params = {**tdefaults.get("params", {}), **raw.get("params", {})}
    for name in raw.get("params", {}):
        if name not in ftype.params:
            errors.append(f"{where}.params.{name}: not a parameter of {ftype.name!r}")
    for name, check in ftype.params.items():
        if name not in params:
            errors.append(f"{where}.params.{name}: no value and no default in the config")
            continue
        value = params[name]
        pred, text = _CHECKS[check]
        finite = (
            not isinstance(value, bool) and isinstance(value, int | float) and math.isfinite(value)
        )
        if not finite or not pred(value):
            errors.append(f"{where}.params.{name}: must be {text}, got {value!r}")
    sched = {**defaults.get("schedule", {}), **raw.get("schedule", {})}
    onset, duration = sched.get("onset_step"), sched.get("duration_steps")
    if not isinstance(onset, int) or isinstance(onset, bool) or onset < 0:
        errors.append(f"{where}.schedule.onset_step: must be an integer >= 0")
    if duration is not None and (
        not isinstance(duration, int) or isinstance(duration, bool) or duration < 1
    ):
        errors.append(f"{where}.schedule.duration_steps: must be null or an integer >= 1")
    level = raw.get("level") or tdefaults.get("level")
    if level is None:
        errors.append(f"{where}.level: no level and no default in the config")
    if errors:
        return None, errors
    target = raw.get("target", {}).get("obs_indices")
    return (
        Fault(
            id=raw["id"],
            type=ftype.name,
            component=raw["component"],
            params=dict(params),
            onset_step=int(onset or 0),
            duration_steps=None if duration is None else int(duration),
            level=str(level),
            obs_indices=None if target is None else tuple(int(i) for i in target),
        ),
        [],
    )


def _subsystems(
    spec: Mapping[str, Any],
    embodiment: Mapping[str, Any],
    comps: Mapping[str, Any],
    errors: list[str],
) -> tuple[Subsystem, ...]:
    out: list[Subsystem] = []
    seen: set[str] = set()
    for i, s in enumerate(spec.get("subsystems", [])):
        if s["id"] in seen:
            errors.append(f"subsystems[{i}].id: duplicate subsystem id {s['id']!r}")
        seen.add(s["id"])
        unknown = [c for c in s["components"] if c not in comps]
        errors.extend(f"subsystems[{i}].components: unknown component id {c!r}" for c in unknown)
        out.append(Subsystem(s["id"], s.get("name", s["id"]), tuple(sorted(set(s["components"])))))
    return tuple(out) or (default_subsystem(embodiment),)


def load_fault_plan(path: str | Path, embodiment: Mapping[str, Any]) -> FaultPlan:
    """Read a fault spec file (size-capped JSON) and validate it against the manifest."""
    with Path(path).open("rb") as fh:
        raw = fh.read(MAX_SPEC_BYTES + 1)
    try:
        spec = loads_bounded(raw, max_bytes=MAX_SPEC_BYTES, max_depth=MAX_DEPTH, finite_only=True)
    except JSONLimitError as exc:
        raise FaultError([str(exc)]) from exc
    except ValueError as exc:
        raise FaultError([f"not valid JSON: {str(exc)[:200]}"]) from exc
    return FaultPlan.from_document(spec, embodiment)


def sweep_spec(
    embodiment: Mapping[str, Any],
    *,
    subsystem: str | None = None,
    spec_subsystems: Sequence[Mapping[str, Any]] = (),
    defaults: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """A spec with one default fault per applicable (component, fault type) pair.

    With ``subsystem`` only that subsystem's components are swept. Faults on components that
    exist in the manifest but cannot affect the simulation are still included; the Scorecard
    reports them as ``applied: false``.
    """
    defaults = defaults or load_defaults()
    members: set[str] | None = None
    subs = list(spec_subsystems)
    sub = default_subsystem(embodiment)
    if subsystem is not None and subsystem != sub.id:
        found = [s for s in subs if s["id"] == subsystem]
        if not found:
            raise FaultError([f"unknown subsystem {subsystem!r}"])
        members = set(found[0]["components"])
    elif subsystem is not None or not subs:
        members = set(sub.components)
    faults: list[dict[str, Any]] = []
    for c in embodiment["components"]:
        if members is not None and c["id"] not in members:
            continue
        for ft in FAULT_TYPES.values():
            if (
                ft.name in defaults["types"]
                and c["kind"] == ft.kind
                and (ft.subkinds is None or c.get("subkind") in ft.subkinds)
            ):
                faults.append({"id": f"{c['id']}.{ft.name}", "type": ft.name, "component": c["id"]})
    if not faults:
        raise FaultError(["no component in the manifest can take a library fault"])
    spec: dict[str, Any] = {"faults_schema_version": FAULT_SCHEMA_VERSION, "faults": faults}
    if subs:
        spec["subsystems"] = subs
    return spec


# -- which actuators does a fault reach? -----------------------------------------------------
def affected_actuator_ids(doc: Mapping[str, Any], fault: Fault) -> list[str]:
    """Motor component ids whose commands a bus, driver, power or compute fault reaches.

    Bus: motors on a data connection ``via`` the bus, and motors powered by a driver on it.
    Driver: motors it powers. Power: every motor reachable along power links. Compute: all motors.
    Sensor faults reach no actuator. Derived only from the manifest's connections.
    """
    comps = {str(c["id"]): c for c in doc["components"]}
    motors = {
        i for i, c in comps.items() if c["kind"] == "actuator" and c.get("subkind") == "motor"
    }
    succ: dict[str, set[str]] = {}
    for link in doc.get("connections", []):
        if link["kind"] == "power":
            succ.setdefault(link["from"], set()).add(link["to"])

    def reach(starts: set[str]) -> set[str]:
        seen, stack = set(), list(starts)
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            stack.extend(succ.get(n, ()))
        return seen

    kind = FAULT_TYPES[fault.type].kind
    if kind == "compute":
        return sorted(motors)
    if kind == "power":
        return sorted(reach({fault.component}) & motors)
    if fault.type == "driver_thermal_derating":
        return sorted(reach({fault.component}) & motors)
    if kind == "interface":
        ends: set[str] = set()
        for link in doc.get("connections", []):
            if link["kind"] == "data" and link.get("via") == fault.component:
                ends.update((link["from"], link["to"]))
        return sorted(
            (ends | reach({e for e in ends if e in comps and comps[e]["kind"] == "actuator"}))
            & motors
        )
    return []


# -- binding to a simulator -------------------------------------------------------------------
@dataclass(frozen=True)
class BoundFault:
    """A fault plus the observation / action indices it acts on in one environment."""

    fault: Fault
    obs_idx: tuple[int, ...]
    act_idx: tuple[int, ...]
    effects: tuple[str, ...]

    @property
    def applied(self) -> bool:
        return bool(self.obs_idx or self.act_idx)


def bind_mujoco(
    plan: FaultPlan, model: Any, *, obs_skip: int | None, obs_len: int
) -> dict[str, BoundFault]:
    """Resolve each fault to observation and action indices of a MuJoCo model.

    Encoder faults act on the position entry of the component's ``joint`` (the observation
    omits the first ``obs_skip`` position entries; ``None`` means unknown and joint lookup is
    skipped); other sensors need the fault's ``target.obs_indices``. Action faults map the
    affected motors through ``binding.mujoco_actuator`` / ``mujoco_joint`` or, failing that, the
    motor's ``joint`` label. Anything unresolved is listed in ``effects``, never guessed.
    """
    doc = plan.embodiment
    comps = {str(c["id"]): c for c in doc["components"]}
    limits = {a.id: a for a in derive_sim_params(doc).actuators}
    out: dict[str, BoundFault] = {}
    for f in plan.faults:
        notes: list[str] = []
        obs: list[int] = []
        acts: list[int] = []
        if f.type in SENSOR_FAULTS:
            if f.obs_indices is not None:
                obs = [i for i in f.obs_indices if 0 <= i < obs_len]
                if len(obs) != len(f.obs_indices):
                    notes.append("some target.obs_indices are outside the observation")
            elif f.type.startswith("encoder") and comps[f.component].get("joint"):
                joint = comps[f.component]["joint"]
                try:
                    qadr = int(model.jnt_qposadr[int(model.joint(joint).id)])
                except (KeyError, ValueError):
                    qadr = -1
                idx = qadr - obs_skip if obs_skip is not None and qadr >= 0 else -1
                if 0 <= idx < obs_len:
                    obs = [idx]
                else:
                    notes.append(f"no observation entry found for joint {joint!r}")
            else:
                notes.append("no observation mapping: give the fault target.obs_indices")
        else:
            for mid in affected_actuator_ids(doc, f):
                lim = limits.get(mid)
                joint = comps[mid].get("joint")
                if (
                    lim is not None
                    and lim.mujoco_actuator is None
                    and lim.mujoco_joint is None
                    and joint
                ):
                    lim = ActuatorLimit(id=mid, mujoco_joint=joint)
                idx_a = None if lim is None else find_mujoco_actuator(model, lim)
                if idx_a is None:
                    notes.append(f"motor {mid!r} has no unique MuJoCo actuator; not affected")
                else:
                    acts.append(idx_a)
            if not acts and not notes:
                notes.append("no motor is reached through the manifest's connections")
        eff = f"{f.type} on {f.component}: " + (
            f"obs{sorted(obs)}" if obs else f"actions{sorted(set(acts))}" if acts else "no effect"
        )
        out[f.id] = BoundFault(f, tuple(obs), tuple(sorted(set(acts))), (eff, *notes))
    return out


# -- the engine -------------------------------------------------------------------------------
@dataclass
class _State:
    rng: random.Random
    last: dict[int, float] = field(default_factory=dict)
    hist: deque[list[float]] = field(default_factory=deque)
    bias: dict[int, float] = field(default_factory=dict)
    held: list[float] | None = None


class FaultEngine:
    """Applies activated faults to observations and actions, deterministically from the seed.

    ``t`` counts actions taken in the episode. Per step the environment calls :meth:`act` (which
    then advances ``t``) and :meth:`observe` on the resulting observation; the reset observation
    is seen at ``t = 0``. Pure Python, no simulator needed.
    """

    def __init__(self, bound: Mapping[str, BoundFault]) -> None:
        self._bound = dict(bound)
        self._active: list[BoundFault] = []
        self._states: dict[str, _State] = {}
        self._t = 0

    @property
    def active_ids(self) -> list[str]:
        return [b.fault.id for b in self._active]

    def activate(self, fault_id: str) -> BoundFault:
        if fault_id not in self._bound:
            raise ValueError(f"unknown fault {fault_id!r}")
        b = self._bound[fault_id]
        if b not in self._active:
            self._active.append(b)
        return b

    def reset(self, seed: int) -> None:
        self._t = 0
        self._states = {
            b.fault.id: _State(random.Random(f"{seed}:{b.fault.id}")) for b in self._active
        }

    def observe(self, obs: Sequence[float]) -> list[float]:
        out = [float(v) for v in obs]
        for b in self._active:
            f = b.fault
            if f.type in SENSOR_FAULTS and f.active(self._t):
                _SENSOR[f.type](f, b, self._states[f.id], out, self._t)
            elif f.type == "encoder_dropout":  # remember readings so the first active step can drop
                for i in b.obs_idx:
                    self._states[f.id].last[i] = out[i]
        return out

    def act(self, action: Sequence[float]) -> list[float]:
        out = [float(v) for v in action]
        for b in self._active:
            f = b.fault
            if f.type in SENSOR_FAULTS:
                continue
            st = self._states[f.id]
            if f.type in _RECORDING:  # delay lines record every step, active or not
                _record(f, b, st, out)
            if f.active(self._t):
                _ACTION[f.type](f, b, st, out, self._t)
        self._t += 1
        return out


def _record(f: Fault, b: BoundFault, st: _State, out: list[float]) -> None:
    depth = int(f.params["delay_steps"]) + 1
    st.hist.append([out[i] for i in b.act_idx])
    while len(st.hist) > depth:
        st.hist.popleft()


def _delay(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    delay = int(f.params["delay_steps"])
    vals = st.hist[0] if len(st.hist) > delay else [0.0] * len(b.act_idx)
    for i, v in zip(b.act_idx, vals, strict=True):
        out[i] = v


def _encoder_dropout(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    for i in b.obs_idx:
        if st.rng.random() < f.params["drop_prob"] and i in st.last:
            out[i] = st.last[i]
        st.last[i] = out[i]


def _quantise(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    step = f.params["step"]
    for i in b.obs_idx:
        out[i] = round(out[i] / step) * step


def _drift(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    for i in b.obs_idx:
        out[i] += f.params["drift_per_step"] * (t - f.onset_step + 1)


def _bias(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    for i in b.obs_idx:
        out[i] += f.params["bias"]


def _walk(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    for i in b.obs_idx:
        st.bias[i] = st.bias.get(i, 0.0) + st.rng.gauss(0.0, f.params["walk_std"])
        out[i] += st.bias[i]


def _packet_loss(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    lost = st.rng.random() < f.params["loss_prob"]
    if lost:
        prev = st.held or [0.0] * len(b.act_idx)
        for i, v in zip(b.act_idx, prev, strict=True):
            out[i] = v
    else:
        st.held = [out[i] for i in b.act_idx]


def _derate(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    ramp = max(1, int(f.params["ramp_steps"]))
    scale = 1.0 - (1.0 - f.params["derate_factor"]) * min(1.0, (t - f.onset_step + 1) / ramp)
    for i in b.act_idx:
        out[i] *= scale


def _brownout(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    for i in b.act_idx:
        out[i] *= 1.0 - f.params["sag_fraction"]


def _throttle(f: Fault, b: BoundFault, st: _State, out: list[float], t: int) -> None:
    _delay(f, b, st, out, t)
    if (t - f.onset_step) % int(f.params["rate_divisor"]) == 0 or st.held is None:
        st.held = [out[i] for i in b.act_idx]
    for i, v in zip(b.act_idx, st.held, strict=True):
        out[i] = v


_Apply = Callable[[Fault, BoundFault, _State, list[float], int], None]
_SENSOR: dict[str, _Apply] = {
    "encoder_dropout": _encoder_dropout,
    "encoder_quantisation": _quantise,
    "ft_drift": _drift,
    "imu_bias": _bias,
    "imu_bias_walk": _walk,
}
_ACTION: dict[str, _Apply] = {
    "bus_latency": _delay,
    "bus_packet_loss": _packet_loss,
    "driver_thermal_derating": _derate,
    "power_brownout": _brownout,
    "compute_throttle": _throttle,
}
_RECORDING = frozenset({"bus_latency", "compute_throttle"})

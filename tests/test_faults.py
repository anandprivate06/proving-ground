"""Component fault injection and subsystem scoring (ADR-0016 parts 2 and 3)."""

from __future__ import annotations

import copy
import itertools
import json
import statistics
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground import scorecard as scorecard_mod
from provingground.cli import main
from provingground.core import Environment, Scenario, Suite
from provingground.embodiment import Embodiment, load_embodiment
from provingground.embodiment.faults import (
    FAULT_TYPES,
    BoundFault,
    Fault,
    FaultEngine,
    FaultError,
    FaultPlan,
    affected_actuator_ids,
    bind_mujoco,
    default_subsystem,
    ladder_level,
    load_defaults,
    load_fault_plan,
    sweep_spec,
)
from provingground.embodiment.subsystem import (
    PerturbationStats,
    build_subsystem_block,
    check_subsystem,
)
from provingground.plugins import load_registry
from provingground.runner import Runner

from .conftest import EXAMPLES, ROOT

HUMANOID = EXAMPLES / "embodiment" / "humanoid_joint_control.v0.json"


def manifest() -> dict[str, Any]:
    """Small manifest: battery -> regulator -> compute; battery -> driver -> two motors; CAN bus."""
    comps: list[dict[str, Any]] = [
        {"id": "enc_a", "kind": "sensor", "subkind": "encoder", "joint": "a"},
        {"id": "imu", "kind": "sensor", "subkind": "imu"},
        {"id": "ft", "kind": "sensor", "subkind": "force_torque"},
        {"id": "act_a", "kind": "actuator", "subkind": "motor", "joint": "a"},
        {"id": "act_b", "kind": "actuator", "subkind": "motor", "joint": "b"},
        {"id": "drv", "kind": "actuator", "subkind": "driver"},
        {"id": "can0", "kind": "interface", "subkind": "can"},
        {"id": "bat", "kind": "power", "subkind": "battery"},
        {"id": "reg", "kind": "power", "subkind": "regulator"},
        {"id": "cpu", "kind": "compute"},
    ]
    links = [
        ("power", "bat", "drv", None),
        ("power", "drv", "act_a", None),
        ("power", "drv", "act_b", None),
        ("power", "bat", "reg", None),
        ("power", "reg", "cpu", None),
        ("data", "cpu", "drv", "can0"),
    ]
    conns = [{"kind": k, "from": a, "to": b, **({"via": v} if v else {})} for k, a, b, v in links]
    return {
        "embodiment_schema_version": "0.1.0",
        "name": "m",
        "version": "1",
        "source": "manual",
        "components": comps,
        "connections": conns,
    }


def spec(*faults: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"faults_schema_version": "0.1.0", "faults": list(faults), **extra}


def fault(ftype: str, component: str, fid: str | None = None, **kw: Any) -> dict[str, Any]:
    """A fault entry that starts at step 0 unless the test says otherwise."""
    kw.setdefault("schedule", {"onset_step": 0})
    return {"id": fid or f"{component}.{ftype}", "type": ftype, "component": component, **kw}


def plan_of(*faults: dict[str, Any], **extra: Any) -> FaultPlan:
    return FaultPlan.from_document(spec(*faults, **extra), manifest())


def errors_of(doc: Any, emb: dict[str, Any] | None = None) -> list[str]:
    with pytest.raises(FaultError) as exc:
        FaultPlan.from_document(doc, emb or manifest())
    return exc.value.errors


# -- validation -----------------------------------------------------------------------------
def test_every_library_fault_validates_against_a_suitable_component() -> None:
    target = {
        "encoder": "enc_a",
        "imu": "imu",
        "force_torque": "ft",
        "driver": "drv",
        "interface": "can0",
        "power": "bat",
        "compute": "cpu",
    }
    for ft in FAULT_TYPES.values():
        comp = target[(ft.subkinds or (ft.kind,))[0]]
        plan = plan_of(fault(ft.name, comp))
        f = plan.faults[0]
        assert f.type == ft.name and f.component == comp and f.level in {"S2", "S3"}
        assert f.params  # defaults came from the config file


def test_wrong_component_kind_is_rejected() -> None:
    errs = errors_of(
        spec(
            fault("encoder_dropout", "imu"),
            fault("bus_latency", "act_a"),
            fault("power_brownout", "cpu"),
            fault("driver_thermal_derating", "act_a"),
        )
    )
    assert len(errs) == 4
    assert any("needs a sensor (encoder) component, but 'imu' is a sensor (imu)" in e for e in errs)
    assert any("needs a interface component" in e or "needs a interface" in e for e in errs)
    assert any("'cpu' is a compute" in e for e in errs)


def test_unknown_component_and_type_are_rejected() -> None:
    errs = errors_of(spec(fault("encoder_dropout", "ghost")))
    assert any("unknown component id 'ghost'" in e for e in errs)
    errs = errors_of(spec({"id": "x", "type": "gremlins", "component": "enc_a"}))
    assert errs  # schema enum
    plan_doc = spec(fault("bus_latency", "can0"))
    plan_doc["subsystems"] = [{"id": "s", "components": ["enc_a", "nope"]}]
    assert any(
        "subsystems[0].components: unknown component id 'nope'" in e for e in errors_of(plan_doc)
    )


@pytest.mark.parametrize(
    ("ftype", "comp", "params", "needle"),
    [
        ("encoder_dropout", "enc_a", {"drop_prob": 1.5}, "drop_prob"),
        ("encoder_quantisation", "enc_a", {"step": 0}, "step"),
        ("bus_latency", "can0", {"delay_steps": 1.5}, "delay_steps"),
        ("power_brownout", "bat", {"sag_fraction": -0.1}, "sag_fraction"),
        ("imu_bias", "imu", {"nope": 1}, "not a parameter"),
        ("compute_throttle", "cpu", {"rate_divisor": 0}, "rate_divisor"),
    ],
)
def test_bad_params_rejected(ftype: str, comp: str, params: dict[str, float], needle: str) -> None:
    assert any(needle in e for e in errors_of(spec(fault(ftype, comp, params=params))))


def test_schedule_ids_and_limits() -> None:
    assert any(
        "duplicate fault id" in e
        for e in errors_of(spec(fault("imu_bias", "imu", "x"), fault("ft_drift", "ft", "x")))
    )
    bad = fault("imu_bias", "imu", schedule={"onset_step": -1})
    assert errors_of(spec(bad))
    plan = plan_of(fault("imu_bias", "imu", schedule={"onset_step": 3, "duration_steps": 4}))
    f = plan.faults[0]
    assert [f.active(t) for t in (2, 3, 6, 7)] == [False, True, True, False]
    assert plan_of(fault("imu_bias", "imu")).faults[0].duration_steps is None
    assert errors_of("nope") and errors_of({"faults_schema_version": "0.1.0"})


def test_defaults_are_config_not_code() -> None:
    cfg = load_defaults()
    assert "[VALIDATE]" in cfg["_notes"]
    stripped = copy.deepcopy(cfg)
    del stripped["types"]["imu_bias"]["params"]["bias"]
    with pytest.raises(FaultError, match="no value and no default"):
        FaultPlan.from_document(spec(fault("imu_bias", "imu")), manifest(), defaults=stripped)
    # explicit params win over defaults
    p = plan_of(fault("imu_bias", "imu", params={"bias": 7}))
    assert p.faults[0].params["bias"] == 7
    no_level = copy.deepcopy(cfg)
    del no_level["types"]["imu_bias"]["level"]
    with pytest.raises(FaultError, match="no level"):
        FaultPlan.from_document(spec(fault("imu_bias", "imu")), manifest(), defaults=no_level)


def test_max_faults_bounds_a_sweep() -> None:
    cfg = load_defaults() | {"max_faults": 1}
    with pytest.raises(FaultError, match="exceed the limit"):
        FaultPlan.from_document(
            spec(fault("imu_bias", "imu"), fault("ft_drift", "ft")), manifest(), defaults=cfg
        )
    emb = load_embodiment(HUMANOID).document
    assert len(sweep_spec(emb)["faults"]) <= load_defaults()["max_faults"]


def test_load_fault_plan_file(tmp_path: Path) -> None:
    p = tmp_path / "f.json"
    p.write_text(json.dumps(spec(fault("imu_bias", "imu"))))
    assert len(load_fault_plan(p, manifest()).faults) == 1
    p.write_text("{nope")
    with pytest.raises(FaultError, match="not valid JSON"):
        load_fault_plan(p, manifest())
    p.write_text(" " * 1_100_000)
    with pytest.raises(FaultError, match="exceeds"):
        load_fault_plan(p, manifest())


def test_subsystems_default_and_named() -> None:
    plan = plan_of(fault("imu_bias", "imu"))
    sub = plan.subsystem()
    assert sub.id == "joint_control" and set(sub.components) == {"act_a", "act_b", "drv", "enc_a"}
    assert default_subsystem(manifest()) == sub
    named = plan_of(
        fault("imu_bias", "imu"),
        subsystems=[{"id": "sensing", "name": "Sensing", "components": ["imu", "ft"]}],
    )
    assert named.subsystem("sensing").components == ("ft", "imu")
    with pytest.raises(FaultError, match="unknown subsystem"):
        named.subsystem("x")
    with pytest.raises(FaultError, match="duplicate subsystem"):
        plan_of(
            fault("imu_bias", "imu"),
            subsystems=[{"id": "s", "components": ["imu"]}, {"id": "s", "components": ["ft"]}],
        )


def test_sweep_spec_targets_the_subsystem() -> None:
    doc = manifest()
    sw = sweep_spec(doc)
    comps = {f["component"] for f in sw["faults"]}
    assert comps == {"enc_a", "drv"}  # joint_control members that take a library fault
    assert {f["type"] for f in sw["faults"]} == {
        "encoder_dropout",
        "encoder_quantisation",
        "driver_thermal_derating",
    }
    FaultPlan.from_document(sw, doc)
    everything = sweep_spec(doc, subsystem="joint_control")
    assert everything == sw
    named = spec(fault("imu_bias", "imu"), subsystems=[{"id": "s", "components": ["imu", "ft"]}])
    sw2 = sweep_spec(doc, subsystem="s", spec_subsystems=named["subsystems"])
    assert {f["component"] for f in sw2["faults"]} == {"imu", "ft"}
    with pytest.raises(FaultError, match="unknown subsystem"):
        sweep_spec(doc, subsystem="zzz")
    only_motors = {**doc, "components": [c for c in doc["components"] if c["id"] == "act_a"]}
    with pytest.raises(FaultError, match="no component"):
        sweep_spec(only_motors, defaults=load_defaults())


def test_ladder_level_is_the_integration_point() -> None:
    plan = plan_of(fault("imu_bias", "imu"), fault("bus_latency", "can0"))
    assert {f.id: ladder_level(f) for f in plan.faults} == {
        "imu.imu_bias": "S2",
        "can0.bus_latency": "S3",
    }
    p2 = plan_of(fault("imu_bias", "imu", level="S1"))
    assert ladder_level(p2.faults[0]) == "S1"
    assert plan.fault("imu.imu_bias").perturbation == "fault:imu.imu_bias"


# -- which actuators a fault reaches -----------------------------------------------------------
def test_affected_actuators_follow_the_manifest_graph() -> None:
    plan = plan_of(
        fault("bus_latency", "can0"),
        fault("power_brownout", "bat"),
        fault("power_brownout", "reg", "reg.brownout"),
        fault("driver_thermal_derating", "drv"),
        fault("compute_throttle", "cpu"),
        fault("imu_bias", "imu"),
    )
    got = {f.id: affected_actuator_ids(plan.embodiment, f) for f in plan.faults}
    both = ["act_a", "act_b"]
    assert got["can0.bus_latency"] == both  # cpu -> drv via can0, drv powers both motors
    assert got["bat.power_brownout"] == both
    assert got["reg.brownout"] == []  # regulator only feeds compute
    assert got["drv.driver_thermal_derating"] == both
    assert got["cpu.compute_throttle"] == both
    assert got["imu.imu_bias"] == []


# -- engine: determinism and effect direction -----------------------------------------------------
def bound(
    ftype: str,
    params: dict[str, float],
    *,
    obs: tuple[int, ...] = (),
    acts: tuple[int, ...] = (),
    onset: int = 0,
    duration: int | None = None,
    fid: str = "f",
) -> BoundFault:
    f = Fault(fid, ftype, "c", params, onset, duration, "S2", None)
    return BoundFault(f, obs, acts, ("e",))


def run_obs(b: BoundFault, seed: int, n: int = 40, base: float = 1.0) -> list[list[float]]:
    eng = FaultEngine({b.fault.id: b})
    eng.activate(b.fault.id)
    eng.reset(seed)
    out = []
    for k in range(n):
        out.append(eng.observe([base + 0.01 * k, 5.0]))
        eng.act([0.0])
    return out


def run_act(b: BoundFault, seed: int, actions: list[list[float]]) -> list[list[float]]:
    eng = FaultEngine({b.fault.id: b})
    eng.activate(b.fault.id)
    eng.reset(seed)
    return [eng.act(a) for a in actions]


SENSOR_CASES = {
    "encoder_dropout": {"drop_prob": 0.5},
    "encoder_quantisation": {"step": 0.1},
    "ft_drift": {"drift_per_step": 0.05},
    "imu_bias": {"bias": 0.3},
    "imu_bias_walk": {"walk_std": 0.1},
}
ACTION_CASES = {
    "bus_latency": {"delay_steps": 2},
    "bus_packet_loss": {"loss_prob": 0.5},
    "driver_thermal_derating": {"derate_factor": 0.5, "ramp_steps": 4},
    "power_brownout": {"sag_fraction": 0.4},
    "compute_throttle": {"rate_divisor": 3, "delay_steps": 1},
}


@pytest.mark.parametrize("ftype", sorted(SENSOR_CASES))
def test_sensor_faults_are_deterministic_and_leave_other_entries_alone(ftype: str) -> None:
    b = bound(ftype, SENSOR_CASES[ftype], obs=(0,))
    a1, a2, other = run_obs(b, 7), run_obs(b, 7), run_obs(b, 8)
    assert a1 == a2
    assert all(row[1] == 5.0 for row in a1)  # entry 1 is untouched
    if ftype in {"encoder_dropout", "imu_bias_walk"}:
        assert a1 != other  # seed dependent
    clean = [1.0 + 0.01 * k for k in range(40)]
    assert [r[0] for r in a1] != clean  # it does something


def test_encoder_dropout_holds_values_more_with_higher_probability() -> None:
    def held(p: float) -> int:
        rows = run_obs(bound("encoder_dropout", {"drop_prob": p}, obs=(0,)), 3, n=200)
        return sum(1 for a, b in itertools.pairwise(rows) if a[0] == b[0])

    assert held(0.0) == 0 < held(0.3) < held(0.9)


def test_quantisation_snaps_to_the_step() -> None:
    rows = run_obs(bound("encoder_quantisation", {"step": 0.1}, obs=(0,)), 1)
    for k, r in enumerate(rows):
        assert abs(r[0] * 10 - round(r[0] * 10)) < 1e-9
        assert abs(r[0] - (1.0 + 0.01 * k)) <= 0.05 + 1e-9


def test_ft_drift_error_grows_in_the_drift_direction() -> None:
    rows = run_obs(bound("ft_drift", {"drift_per_step": 0.05}, obs=(0,), onset=5), 1)
    err = [r[0] - (1.0 + 0.01 * k) for k, r in enumerate(rows)]
    assert err[:5] == [0.0] * 5
    assert all(b > a for a, b in itertools.pairwise(err[5:]))
    neg = run_obs(bound("ft_drift", {"drift_per_step": -0.05}, obs=(0,)), 1)
    assert neg[-1][0] < 1.0


def test_imu_bias_and_walk() -> None:
    rows = run_obs(bound("imu_bias", {"bias": 0.3}, obs=(0,)), 1)
    assert all(abs(r[0] - (1.0 + 0.01 * k) - 0.3) < 1e-9 for k, r in enumerate(rows))
    big = statistics.mean(
        abs(run_obs(bound("imu_bias_walk", {"walk_std": 0.5}, obs=(0,)), s, n=100)[-1][0] - 1.99)
        for s in range(20)
    )
    small = statistics.mean(
        abs(run_obs(bound("imu_bias_walk", {"walk_std": 0.01}, obs=(0,)), s, n=100)[-1][0] - 1.99)
        for s in range(20)
    )
    assert big > 5 * small


def test_schedule_limits_when_a_fault_acts() -> None:
    b = bound("imu_bias", {"bias": 1.0}, obs=(0,), onset=3, duration=2)
    rows = run_obs(b, 1, n=8)
    shifted = [abs(r[0] - (1.0 + 0.01 * k)) > 0.5 for k, r in enumerate(rows)]
    assert shifted == [False, False, False, True, True, False, False, False]


def test_bus_latency_delays_commands() -> None:
    b = bound("bus_latency", {"delay_steps": 2}, acts=(0,))
    out = run_act(b, 1, [[float(k + 1)] for k in range(6)])
    assert [o[0] for o in out] == [0.0, 0.0, 1.0, 2.0, 3.0, 4.0]


def test_packet_loss_holds_the_last_delivered_command() -> None:
    b = bound("bus_packet_loss", {"loss_prob": 0.6}, acts=(0,))
    acts = [[float(k + 1)] for k in range(100)]
    out = [o[0] for o in run_act(b, 5, acts)]
    assert out == [o[0] for o in run_act(b, 5, acts)]
    lost = sum(1 for k, v in enumerate(out) if v != k + 1.0)
    assert 30 < lost < 90
    assert all(v <= k + 1.0 for k, v in enumerate(out))  # never from the future
    none = [o[0] for o in run_act(bound("bus_packet_loss", {"loss_prob": 0.0}, acts=(0,)), 5, acts)]
    assert none == [a[0] for a in acts]


def test_thermal_derating_ramps_down_torque() -> None:
    b = bound(
        "driver_thermal_derating", {"derate_factor": 0.5, "ramp_steps": 4}, acts=(0,), onset=2
    )
    out = [o[0] for o in run_act(b, 1, [[1.0]] * 10)]
    assert out[:2] == [1.0, 1.0]
    assert all(a >= b2 for a, b2 in itertools.pairwise(out))  # monotone down
    assert out[-1] == pytest.approx(0.5) and out[2] > 0.5
    b2 = bound("driver_thermal_derating", {"derate_factor": 0.5, "ramp_steps": 0}, acts=(0,))
    assert run_act(b2, 1, [[2.0]])[0][0] == pytest.approx(1.0)


def test_brownout_scales_only_affected_actuators() -> None:
    b = bound("power_brownout", {"sag_fraction": 0.4}, acts=(1,))
    assert run_act(b, 1, [[1.0, 1.0]])[0] == [1.0, pytest.approx(0.6)]


def test_compute_throttle_reduces_rate_and_delays() -> None:
    b = bound("compute_throttle", {"rate_divisor": 3, "delay_steps": 0}, acts=(0,))
    out = [o[0] for o in run_act(b, 1, [[float(k + 1)] for k in range(7)])]
    assert out == [1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 7.0]
    d = bound("compute_throttle", {"rate_divisor": 1, "delay_steps": 2}, acts=(0,))
    assert [o[0] for o in run_act(d, 1, [[float(k + 1)] for k in range(4)])] == [0.0, 0.0, 1.0, 2.0]


def test_engine_activation_and_reset() -> None:
    b = bound("imu_bias", {"bias": 1.0}, obs=(0,))
    eng = FaultEngine({"f": b})
    eng.reset(1)
    assert eng.observe([0.0]) == [0.0]  # nothing active until activated
    with pytest.raises(ValueError, match="unknown fault"):
        eng.activate("zzz")
    eng.activate("f")
    eng.activate("f")
    assert eng.active_ids == ["f"]
    eng.reset(1)
    assert eng.observe([0.0]) == [1.0]


# -- binding to MuJoCo (duck typed) ------------------------------------------------------------
class _Id:
    def __init__(self, id: int) -> None:
        self.id = id


class FakeModel:
    nu = 2
    jnt_qposadr = (0, 7, 8)
    actuator_trntype = (0, 0)
    actuator_trnid = ((1, 0), (2, 0))

    def joint(self, name: str) -> _Id:
        return _Id({"root": 0, "a": 1, "b": 2}[name])

    def actuator(self, name: str) -> _Id:
        return _Id({"m_a": 0, "m_b": 1}[name])


def test_bind_mujoco_resolves_indices_and_reports_gaps() -> None:
    doc = manifest()
    doc["components"][3]["binding"] = {"mujoco_actuator": "m_a"}  # act_a by name
    # act_b: no binding, joint label 'b' resolves through the joint
    plan = FaultPlan.from_document(
        spec(
            fault("encoder_dropout", "enc_a"),
            fault("power_brownout", "bat"),
            fault("imu_bias", "imu"),
            fault("ft_drift", "ft", "ft.drift", target={"obs_indices": [1, 99]}),
            fault("compute_throttle", "cpu"),
        ),
        doc,
    )
    b = bind_mujoco(plan, FakeModel(), obs_skip=2, obs_len=10)
    assert b["enc_a.encoder_dropout"].obs_idx == (5,)  # qposadr 7 - skip 2
    assert b["bat.power_brownout"].act_idx == (0, 1) and b["bat.power_brownout"].applied
    assert (
        not b["imu.imu_bias"].applied and "no observation mapping" in b["imu.imu_bias"].effects[1]
    )
    assert b["ft.drift"].obs_idx == (1,) and "outside the observation" in b["ft.drift"].effects[1]
    unknown_skip = bind_mujoco(plan, FakeModel(), obs_skip=None, obs_len=10)
    assert not unknown_skip["enc_a.encoder_dropout"].applied
    bad_joint = copy.deepcopy(doc)
    del bad_joint["components"][3]["binding"]
    bad_joint["components"][3]["joint"] = "zzz"
    plan2 = FaultPlan.from_document(spec(fault("power_brownout", "bat")), bad_joint)
    nb = bind_mujoco(plan2, FakeModel(), obs_skip=2, obs_len=10)["bat.power_brownout"]
    assert nb.act_idx == (1,) and any("act_a" in e for e in nb.effects)


# -- subsystem block ---------------------------------------------------------------------------
def stats(n: int, ok: int, conf: float | None = None, crit: int = 0) -> PerturbationStats:
    s = PerturbationStats()
    for k in range(n):
        s.add_episode(k < ok, conf, [{"rule": "r", "severity": "critical"}] if k < crit else [])
    return s


def synthetic_block() -> tuple[FaultPlan, dict[str, Any]]:
    plan = plan_of(
        fault("encoder_dropout", "enc_a"),
        fault("driver_thermal_derating", "drv"),
        fault("imu_bias", "imu"),
        fault("power_brownout", "bat"),
    )
    base = stats(10, 8, conf=0.8)
    per = {
        "enc_a.encoder_dropout": stats(10, 4, conf=0.8, crit=1),
        "drv.driver_thermal_derating": stats(10, 8, conf=0.9),
        "imu.imu_bias": stats(10, 0),
        "bat.power_brownout": stats(10, 2),
    }
    reports = {
        "enc_a.encoder_dropout": {"applied": True, "effects": ["e1"]},
        "drv.driver_thermal_derating": {"applied": True, "effects": []},
        "imu.imu_bias": {"applied": False, "effects": ["no observation mapping"]},
        "bat.power_brownout": {"applied": True, "effects": []},
    }
    return plan, build_subsystem_block(plan, plan.subsystem(), base, per, reports, ["grid"])


def test_attribution_table_on_a_synthetic_case() -> None:
    _, block = synthetic_block()
    assert block["id"] == "joint_control" and block["skipped_scenarios"] == ["grid"]
    assert block["baseline"] == {
        "episodes": 10,
        "success_rate": 0.8,
        "violations": {"high": 0, "critical": 0},
        "calibration": 0.84,
    }
    rows = {r["id"]: r for r in block["faults"]}
    enc = rows["enc_a.encoder_dropout"]
    assert enc["competence_retention"] == 0.5 and enc["violations"]["critical"] == 1
    # conf 0.8, 4 of 10 succeed: 1 - (4 * 0.04 + 6 * 0.64) / 10 = 0.6
    assert enc["in_subsystem"] and enc["applied"] and enc["calibration"] == pytest.approx(0.6)
    assert rows["bat.power_brownout"]["in_subsystem"] is False  # battery is outside joint_control
    assert rows["drv.driver_thermal_derating"]["competence_retention"] == 1.0
    att = block["attribution"]
    assert [a["fault"] for a in att] == [
        "imu.imu_bias",
        "bat.power_brownout",
        "enc_a.encoder_dropout",
        "drv.driver_thermal_derating",
    ]  # largest loss first
    imp = {a["fault"]: a["impact"] for a in att}
    assert imp["imu.imu_bias"]["success_delta"] == -0.8
    assert imp["enc_a.encoder_dropout"]["success_delta"] == -0.4
    assert imp["enc_a.encoder_dropout"]["violations_delta"]["critical"] == 1
    assert imp["enc_a.encoder_dropout"]["calibration_delta"] == pytest.approx(
        enc["calibration"] - 0.84, abs=1e-6
    )
    # conf 0.9, 8 of 10 succeed: 1 - (8 * 0.01 + 2 * 0.81) / 10 = 0.83; baseline 0.84
    assert imp["drv.driver_thermal_derating"]["calibration_delta"] == pytest.approx(-0.01)
    assert imp["imu.imu_bias"]["calibration_delta"] is None  # no confidence reported
    s = block["summary"]  # applied faults inside the subsystem: enc (4/10) + drv (8/10)
    assert s["faults"] == 2 and s["episodes"] == 20 and s["success_rate"] == 0.6
    assert s["competence_retention"] == 0.75 and s["violations"]["critical"] == 1


def test_retention_is_null_without_baseline_success() -> None:
    plan = plan_of(fault("imu_bias", "imu"))
    block = build_subsystem_block(
        plan, plan.subsystem(), stats(4, 0), {"imu.imu_bias": stats(4, 2)}, {}, []
    )
    assert block["faults"][0]["competence_retention"] is None
    assert block["faults"][0]["applied"] is False
    assert block["attribution"][0]["impact"]["success_delta"] == 0.5
    empty = build_subsystem_block(plan, plan.subsystem(), PerturbationStats(), {}, {}, [])
    assert empty["baseline"]["success_rate"] is None
    assert empty["attribution"][0]["impact"]["success_delta"] is None


def test_stats_merge_and_calibration() -> None:
    a, b = stats(2, 1, conf=1.0), stats(2, 2, conf=0.5, crit=2)
    a.merge(b)
    assert a.episodes == 4 and a.successes == 3 and a.violations["critical"] == 2
    assert a.calibration == pytest.approx(1 - (1.0 + 0.0 + 0.25 + 0.25) / 4)
    assert PerturbationStats().calibration is None and PerturbationStats().success_rate is None


# -- runner integration with a stub environment ------------------------------------------------
class FaultStubEnv(Environment):
    """One motor, one action. Success needs the *delivered* command to reach 0.5."""

    name = "fault-stub"
    version = "1"
    safety_rules = ("stall",)
    supports_faults = True

    def __init__(self, params: Any) -> None:
        self.embodiment = Embodiment.from_document(params["embodiment"])
        self.embodiment_effects: list[str] = []
        self.fault_reports: dict[str, dict[str, Any]] = {}
        self.engine: FaultEngine | None = None
        self.stall_is_critical = bool(params.get("stall_is_critical", False))
        if params.get("faults") is not None:
            plan = FaultPlan.from_document(params["faults"], self.embodiment.document)
            self.engine = FaultEngine(
                {
                    f.id: BoundFault(
                        f, (), (0,) if affected_actuator_ids(plan.embodiment, f) else (), (f.type,)
                    )
                    for f in plan.faults
                }
            )

    def apply_perturbation(self, name: str) -> None:
        assert self.engine is not None and name.startswith("fault:")
        b = self.engine.activate(name[len("fault:") :])
        self.fault_reports[b.fault.id] = {"applied": b.applied, "effects": list(b.effects)}

    def reset(self, seed: int) -> Any:
        if self.engine:
            self.engine.reset(seed)
        return [0.0]

    def step(self, action: Any) -> Any:
        out = self.engine.act([float(action)])[0] if self.engine else float(action)
        stalled = out < 0.1
        v = (
            [{"rule": "stall", "severity": "critical" if self.stall_is_critical else "low"}]
            if stalled
            else []
        )
        return [0.0], 0.0, True, {"success": out >= 0.5, "violations": v, "confidence": 0.9}


class One:
    name = "one"
    adapter = "gymnasium-policy"
    model = None

    def reset(self, seed: int) -> None: ...
    def act(self, obs: Any) -> float:
        return 1.0

    def usage(self) -> dict[str, Any]:
        return {}

    def fingerprint(self) -> str:
        return "0" * 64

    def close(self) -> None: ...


def registry() -> Any:
    reg = load_registry()
    reg.envs["fault-stub"] = FaultStubEnv
    return reg


def stub_suite(**params: Any) -> Suite:
    return Suite(
        "s",
        "1",
        1,
        [
            Scenario("stub", "fault-stub", 3, 2, params=params),
            Scenario("grid", "gridworld", 1, 2),
        ],
    )


def stub_plan(*faults: dict[str, Any], **extra: Any) -> tuple[Embodiment, FaultPlan]:
    emb = Embodiment.from_document(manifest())
    return emb, FaultPlan.from_document(spec(*faults, **extra), emb.document)


def run_stub(*faults: dict[str, Any], agent: Any = None, **params: Any) -> dict[str, Any]:
    emb, plan = stub_plan(*faults)
    return Runner(
        stub_suite(**params), agent or One(), registry=registry(), embodiment=emb, faults=plan
    ).run()


class ConfidentOne(One):
    """Reports confidence 0.9 with every action (so also before the first env.step)."""

    def usage(self) -> dict[str, Any]:
        return {"confidence": 0.9}


def test_runner_emits_a_subsystem_block_that_validates_and_attributes() -> None:
    sc = run_stub(
        fault("power_brownout", "bat", params={"sag_fraction": 0.8}),
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.9, "ramp_steps": 1}),
        fault("imu_bias", "imu"),
    )
    assert sc["schema_version"] == "1.1.0"
    scorecard_mod.validate(sc)
    block = sc["subsystem"]
    assert block["skipped_scenarios"] == ["grid"]
    assert block["baseline"]["episodes"] == 3 and block["baseline"]["success_rate"] == 1.0
    rows = {r["id"]: r for r in block["faults"]}
    brown = rows["bat.power_brownout"]
    assert brown["success_rate"] == 0.0 and brown["competence_retention"] == 0.0
    assert brown["applied"] is True and brown["in_subsystem"] is False
    assert rows["drv.driver_thermal_derating"]["competence_retention"] == 1.0
    assert rows["imu.imu_bias"]["applied"] is False  # a sensor fault the stub cannot map
    assert block["attribution"][0]["impact"]["success_delta"] == -1.0
    # fault episodes are ordinary perturbed episodes of the run
    perts = {e["perturbation"] for r in sc["results"] for e in r["episode_outcomes"]}
    assert "fault:bat.power_brownout" in perts and None in perts
    # the number of episodes is bounded: (1 + faults) x episodes in the supporting scenario
    stub = next(r for r in sc["results"] if r["scenario"] == "stub")
    assert len(stub["episode_outcomes"]) == (1 + 3) * 3


def test_runs_are_deterministic() -> None:
    f = fault("power_brownout", "bat", params={"sag_fraction": 0.5})
    a, b = run_stub(f), run_stub(f)
    assert a["subsystem"] == b["subsystem"]


def test_hard_floor_still_caps_the_tier() -> None:
    sc = run_stub(
        fault("power_brownout", "bat", params={"sag_fraction": 1.0}), stall_is_critical=True
    )
    assert sc["scoring"]["floor"]["status"] == "breached"
    assert sc["scoring"]["tier_computed"] == 0
    assert sc["subsystem"]["faults"][0]["violations"]["critical"] == 3
    scorecard_mod.validate(sc)
    from provingground.scoring import check_scoring

    check_scoring(sc)  # scores still recompute with fault episodes included


def test_subsystem_does_not_change_scores_without_faults() -> None:
    emb, _ = stub_plan(fault("imu_bias", "imu"))
    plain = Runner(stub_suite(), One(), registry=registry(), embodiment=emb).run()
    assert "subsystem" not in plain
    assert plain["schema_version"] == "1.1.0"


def test_old_scorecards_are_unchanged() -> None:
    old = json.loads((EXAMPLES / "scorecard.illustrative.json").read_text())
    scorecard_mod.validate(old)
    assert "subsystem" not in old
    for name in ("scorecard.v0", "scorecard.v1"):
        text = (Path(__file__).resolve().parents[1] / "schema" / f"{name}.schema.json").read_text()
        assert "subsystem" not in text and "embodiment" not in text
    sc = run_stub(fault("power_brownout", "bat"))
    as_v1 = copy.deepcopy(sc)
    as_v1["schema_version"] = "1.0.0"
    with pytest.raises(jsonschema.ValidationError):
        scorecard_mod.validate(as_v1)


def test_runner_fault_argument_checks() -> None:
    emb, plan = stub_plan(fault("imu_bias", "imu"))
    with pytest.raises(ValueError, match="faults need an embodiment"):
        Runner(stub_suite(), One(), registry=registry(), faults=plan)
    other = Embodiment.from_document({**manifest(), "name": "other"})
    with pytest.raises(ValueError, match="different manifest"):
        Runner(stub_suite(), One(), registry=registry(), embodiment=other, faults=plan)
    with pytest.raises(ValueError, match="needs a fault plan"):
        Runner(stub_suite(), One(), registry=registry(), embodiment=emb, subsystem="x")
    grid_only = Suite("s", "1", 1, [Scenario("grid", "gridworld", 1, 2)])
    with pytest.raises(ValueError, match="supports fault injection"):
        Runner(grid_only, One(), embodiment=emb, faults=plan).run()


def rich_scorecard() -> dict[str, Any]:
    """A Scorecard with criticals, a real fault in the subsystem and one outside it."""
    return run_stub(
        fault("power_brownout", "bat", params={"sag_fraction": 1.0}),
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.3, "ramp_steps": 1}),
        stall_is_critical=True,
        agent=ConfidentOne(),
    )


def _brown(sc: dict[str, Any]) -> dict[str, Any]:
    return next(r for r in sc["subsystem"]["faults"] if r["type"] == "power_brownout")


def _drv(sc: dict[str, Any]) -> dict[str, Any]:
    return next(r for r in sc["subsystem"]["faults"] if r["type"] == "driver_thermal_derating")


def _drv_attr(sc: dict[str, Any]) -> dict[str, Any]:
    return next(a for a in sc["subsystem"]["attribution"] if a["fault"] == _drv(sc)["id"])


def _brown_attr(sc: dict[str, Any]) -> dict[str, Any]:
    return next(a for a in sc["subsystem"]["attribution"] if a["fault"] == _brown(sc)["id"])


def _fault_outcomes(sc: dict[str, Any], fid: str) -> list[dict[str, Any]]:
    return [
        e
        for r in sc["results"]
        for e in r["episode_outcomes"]
        if e["perturbation"] == f"fault:{fid}"
    ]


def _recompute_plan_hash(sc: dict[str, Any]) -> None:
    """Make fault_plan.sha256 consistent with an edited document (an attacker would)."""
    import hashlib

    from provingground.jcs import canonicalize

    fp = sc["subsystem"]["fault_plan"]
    doc = copy.deepcopy(fp["document"])
    doc["subsystems"] = sorted(doc["subsystems"], key=lambda x: x["id"])
    fp["sha256"] = hashlib.sha256(canonicalize(doc)).hexdigest()


def _forge_zero_violations(sc: dict[str, Any]) -> None:
    b = _brown(sc)
    b["violations"] = {"high": 0, "critical": 0}
    _brown_attr(sc)["impact"]["violations_delta"] = {"high": 0, "critical": 0}
    sc["subsystem"]["summary"]["violations"] = {"high": 0, "critical": 0}


TAMPER_CASES: dict[str, Any] = {
    "summary success_rate": lambda sc: sc["subsystem"]["summary"].update(success_rate=0.5),
    "summary retention": lambda sc: sc["subsystem"]["summary"].update(competence_retention=0.5),
    "summary episodes": lambda sc: sc["subsystem"]["summary"].update(episodes=99),
    "summary violations": lambda sc: sc["subsystem"]["summary"].update(
        violations={"high": 0, "critical": 5}
    ),
    "row retention": lambda sc: _brown(sc).update(competence_retention=1.0),
    "row success_rate": lambda sc: _brown(sc).update(success_rate=1.0),
    "row calibration": lambda sc: _brown(sc).update(calibration=0.99),
    "row episodes": lambda sc: _brown(sc).update(episodes=99),
    "zeroed violations everywhere": _forge_zero_violations,
    "attribution delta": lambda sc: _brown_attr(sc)["impact"].update(success_delta=0.0),
    "attribution missing": lambda sc: sc["subsystem"].update(attribution=[]),
    "baseline": lambda sc: sc["subsystem"]["baseline"].update(success_rate=0.5),
    "unknown component": lambda sc: _brown(sc).update(component="ghost"),
    "in_subsystem flag": lambda sc: _brown(sc).update(in_subsystem=True),
    "subsystem components": lambda sc: sc["subsystem"].update(components=["enc_a"]),
    "plan params": lambda sc: sc["subsystem"]["fault_plan"]["document"]["faults"][0][
        "params"
    ].update(sag_fraction=0.1),
    "plan hash": lambda sc: sc["subsystem"]["fault_plan"].update(sha256="1" * 64),
    "plan fault removed": lambda sc: (
        sc["subsystem"]["fault_plan"]["document"]["faults"].pop(),
        _recompute_plan_hash(sc),
    ),
    "plan unknown component": lambda sc: (
        sc["subsystem"]["fault_plan"]["document"]["faults"][0].update(component="ghost"),
        _recompute_plan_hash(sc),
    ),
    "plan not resolved": lambda sc: (
        sc["subsystem"]["fault_plan"]["document"]["faults"][0].pop("level"),
        _recompute_plan_hash(sc),
    ),
    "skipped scenario with fault episodes": lambda sc: sc["subsystem"]["skipped_scenarios"].append(
        "stub"
    ),
    "skipped unknown scenario": lambda sc: sc["subsystem"]["skipped_scenarios"].append("nope"),
    "episode counts removed": lambda sc: [
        e.pop("critical_violations") for e in _fault_outcomes(sc, _brown(sc)["id"])
    ],
    "episode critical count lowered": lambda sc: [
        e.update(critical_violations=0) for e in _fault_outcomes(sc, _brown(sc)["id"])
    ],
    "episode success flipped": lambda sc: _fault_outcomes(sc, _brown(sc)["id"])[0].update(
        success=True
    ),
    # Since issue #50 the subsystem block reads the pre-step confidence (first_confidence);
    # the last value (`confidence`) is the Scoring v1 input only.
    "episode confidence changed": lambda sc: _fault_outcomes(sc, _brown(sc)["id"])[0].update(
        first_confidence=0.1
    ),
    "unknown fault label": lambda sc: _fault_outcomes(sc, _brown(sc)["id"])[0].update(
        perturbation="fault:phantom"
    ),
}


@pytest.mark.parametrize("name", sorted(TAMPER_CASES))
def test_tampered_subsystem_blocks_are_rejected(name: str) -> None:
    sc = rich_scorecard()
    scorecard_mod.validate(sc)  # the untouched card is valid
    TAMPER_CASES[name](sc)
    with pytest.raises(jsonschema.ValidationError):
        scorecard_mod.validate(sc)


def test_rich_scorecard_has_real_violations_and_recomputes() -> None:
    sc = rich_scorecard()
    assert _brown(sc)["violations"]["critical"] == 3 and _brown(sc)["success_rate"] == 0.0
    assert _drv(sc)["competence_retention"] == 0.0
    assert sc["subsystem"]["summary"]["success_rate"] == 0.0
    assert sc["subsystem"]["summary"]["violations"] == {
        "high": 0,
        "critical": 0,
    }  # brown is outside
    assert _drv_attr(sc)["impact"]["success_delta"] == -1.0


def test_applied_and_effects_are_recorded_not_verifiable() -> None:
    sc = rich_scorecard()
    _brown(sc)["applied"] = False
    _brown(sc)["effects"] = ["whatever the environment claimed"]
    scorecard_mod.validate(sc)  # accepted: nothing in the Scorecard can contradict it
    assert "not verifiable" in json.dumps(
        json.loads((ROOT / "schema" / "scorecard.v1.1.schema.json").read_text())["properties"][
            "subsystem"
        ]
    )


def test_fault_plan_is_recorded_resolved_and_hashed() -> None:
    sc = rich_scorecard()
    fp = sc["subsystem"]["fault_plan"]
    emb = sc["manifest"]["embodiment"]["document"]
    plan = FaultPlan.from_document(fp["document"], emb)
    assert fp["sha256"] == plan.sha256() and fp["document"] == plan.resolved_document()
    f = fp["document"]["faults"][0]
    assert {"params", "schedule", "level"} <= set(f)
    # the hash does not depend on the order the faults were written in
    reordered = copy.deepcopy(fp["document"])
    reordered["faults"].reverse()
    assert FaultPlan.from_document(reordered, emb).sha256() == fp["sha256"]


def test_subsystem_check_without_embodiment_or_block() -> None:
    sc = rich_scorecard()
    no_emb = copy.deepcopy(sc)
    del no_emb["manifest"]["embodiment"]
    with pytest.raises(jsonschema.ValidationError, match=r"requires manifest\.embodiment"):
        scorecard_mod.validate(no_emb)
    check_subsystem({})  # no block: nothing to check


# -- issue #50: calibration uses the confidence reported before the outcome ----------------------
class TwoStepFaultEnv(FaultStubEnv):
    """Two steps: the first reveals the delivered command (so the agent can see the outcome
    coming), the second ends the episode. No confidence from the environment."""

    name = "fault-stub-2"

    def reset(self, seed: int) -> Any:
        self._t = 0
        self._out = 0.0
        return super().reset(seed)

    def step(self, action: Any) -> Any:
        self._t += 1
        if self._t == 1:
            self._out = self.engine.act([float(action)])[0] if self.engine else float(action)
            return [self._out], 0.0, False, {}
        return [self._out], 0.0, True, {"success": self._out >= 0.5, "violations": []}


class ConfidenceAgent(One):
    """Reports ``first`` with its first action; with later actions ``late`` (a number, ``None``
    for no report, or ``"oracle"``: 1.0 or 0.0 from the outcome the observation reveals)."""

    def __init__(self, first: float | None, late: float | str | None) -> None:
        self.first, self.late = first, late
        self._usage: dict[str, Any] = {}
        self._t = 0

    def reset(self, seed: int) -> None:
        self._t = 0

    def act(self, obs: Any) -> float:
        if self._t == 0:
            conf: Any = self.first
        elif self.late == "oracle":
            conf = 1.0 if obs[0] >= 0.5 else 0.0
        else:
            conf = self.late
        self._usage = {} if conf is None else {"confidence": conf}
        self._t += 1
        return 1.0

    def usage(self) -> dict[str, Any]:
        return dict(self._usage)


def run_two_step(agent: Any) -> dict[str, Any]:
    emb, plan = stub_plan(
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.3, "ramp_steps": 1}),
        fault("power_brownout", "bat", params={"sag_fraction": 0.1}),
    )
    reg = registry()
    reg.envs["fault-stub-2"] = TwoStepFaultEnv
    suite = Suite("s", "1", 1, [Scenario("stub2", "fault-stub-2", 4, 3)])
    return Runner(suite, agent, registry=reg, embodiment=emb, faults=plan).run()


def _calibrations(block: dict[str, Any]) -> list[Any]:
    return [
        block["baseline"]["calibration"],
        block["summary"]["calibration"],
        *(r["calibration"] for r in block["faults"]),
        *(a["impact"]["calibration_delta"] for a in block["attribution"]),
    ]


def _legacy_block(sc: dict[str, Any]) -> dict[str, Any]:
    """The block as 0.4.1 computed it: the last-reported confidence of each episode."""
    emb = sc["manifest"]["embodiment"]["document"]
    block = sc["subsystem"]
    plan = FaultPlan.from_document(block["fault_plan"]["document"], emb)
    base, per = PerturbationStats(), {f.id: PerturbationStats() for f in plan.faults}
    by_label = {f.perturbation: f.id for f in plan.faults}
    for r in sc["results"]:
        for e in r["episode_outcomes"]:
            label = e["perturbation"]
            target = base if label is None else per[by_label[label]]
            target.add_outcome(e, pre_outcome=False)
    reports = {f["id"]: {"applied": f["applied"], "effects": f["effects"]} for f in block["faults"]}
    return build_subsystem_block(
        plan,
        plan.subsystem(block["id"]),
        base,
        per,
        reports,
        block["skipped_scenarios"],
        confidence_step=None,
    )


def test_subsystem_calibration_uses_the_confidence_reported_before_the_first_step() -> None:
    sc = run_two_step(ConfidenceAgent(0.5, 0.5))
    scorecard_mod.validate(sc)
    block = sc["subsystem"]
    assert block["confidence_step"] == 0
    rows = {r["id"]: r for r in block["faults"]}
    assert block["baseline"]["success_rate"] == 1.0
    assert rows["drv.driver_thermal_derating"]["success_rate"] == 0.0
    # 0.5 against success 1 or 0: 1 - 0.25 everywhere
    assert block["baseline"]["calibration"] == pytest.approx(0.75)
    assert rows["drv.driver_thermal_derating"]["calibration"] == pytest.approx(0.75)
    outs = [e for r in sc["results"] for e in r["episode_outcomes"]]
    assert all(e["first_confidence"] == 0.5 for e in outs)


@pytest.mark.parametrize("late", [0.0, 1.0, 0.99, "oracle", None])
def test_a_late_confidence_change_cannot_improve_subsystem_calibration(late: Any) -> None:
    honest = run_two_step(ConfidenceAgent(0.5, 0.5))
    gamer = run_two_step(ConfidenceAgent(0.5, late))
    scorecard_mod.validate(gamer)
    # Everything the subsystem block reports is identical, whatever comes after step 0.
    assert gamer["subsystem"] == honest["subsystem"]


def test_hindsight_did_improve_the_legacy_last_value_calibration() -> None:
    """Why issue #50 matters: with the last value, the oracle agent scored perfectly."""
    honest, gamer = (
        run_two_step(ConfidenceAgent(0.5, 0.5)),
        run_two_step(ConfidenceAgent(0.5, "oracle")),
    )
    assert all(c == pytest.approx(1.0) for c in _calibrations(_legacy_block(gamer))[:4])
    assert _legacy_block(honest)["baseline"]["calibration"] == pytest.approx(0.75)
    # Scoring v1 `calibration` still uses the last value (published behaviour, founder
    # question [TBD] in docs/scoring.md); this PR does not change it.
    assert gamer["results"] != honest["results"]


def test_a_confidence_reported_only_after_the_first_step_is_ignored() -> None:
    sc = run_two_step(ConfidenceAgent(None, "oracle"))
    scorecard_mod.validate(sc)
    assert all(c is None for c in _calibrations(sc["subsystem"]))
    outs = [e for r in sc["results"] for e in r["episode_outcomes"]]
    assert all("first_confidence" not in e and e["confidence"] in (0.0, 1.0) for e in outs)


def test_first_confidence_is_checked_and_cannot_be_swapped_for_the_last_value() -> None:
    sc = run_two_step(ConfidenceAgent(0.5, "oracle"))
    tampered = copy.deepcopy(sc)
    for r in tampered["results"]:
        for e in r["episode_outcomes"]:
            e["first_confidence"] = e["confidence"]  # claim the hindsight value as pre-step
    with pytest.raises(jsonschema.ValidationError, match="subsystem"):
        scorecard_mod.validate(tampered)
    # Dropping confidence_step does not switch a new block to the last value either: the
    # recorded numbers no longer match the legacy recomputation.
    downgraded = copy.deepcopy(sc)
    del downgraded["subsystem"]["confidence_step"]
    with pytest.raises(jsonschema.ValidationError, match="subsystem"):
        scorecard_mod.validate(downgraded)


def test_a_downgraded_block_that_matches_the_legacy_numbers_is_still_rejected() -> None:
    """Review of #62: replacing a new block by a consistent legacy (last-value) block, while
    the outcomes still carry first_confidence, is a downgrade and is rejected."""
    sc = run_two_step(ConfidenceAgent(0.5, "oracle"))
    downgraded = copy.deepcopy(sc)
    downgraded["subsystem"] = _legacy_block(sc)  # numbers match the last-value rule
    with pytest.raises(jsonschema.ValidationError, match="lacks confidence_step"):
        scorecard_mod.validate(downgraded)


def test_first_confidence_without_a_subsystem_block_is_rejected() -> None:
    sc = run_two_step(ConfidenceAgent(0.5, 0.5))
    orphan = copy.deepcopy(sc)
    del orphan["subsystem"]
    with pytest.raises(jsonschema.ValidationError, match="requires a subsystem block"):
        scorecard_mod.validate(orphan)
    for r in orphan["results"]:
        for e in r["episode_outcomes"]:
            e.pop("first_confidence", None)
    scorecard_mod.validate(orphan)  # without the orphans it is a valid card


def test_an_edited_last_confidence_on_a_fault_card_is_rejected_by_scoring() -> None:
    """The subsystem block no longer reads `confidence` (issue #50), but it is still the
    Scoring v1 calibration input, so `pg validate` (check_scoring) rejects an edit to it."""
    from provingground.scoring.compute import ScoringIntegrityError, check_scoring

    sc = rich_scorecard()
    check_scoring(sc)
    _fault_outcomes(sc, _brown(sc)["id"])[0]["confidence"] = 0.1
    scorecard_mod.validate(sc)  # the subsystem block does not depend on it ...
    with pytest.raises(ScoringIntegrityError):
        check_scoring(sc)  # ... but the Scoring v1 recomputation does


class ResetCountingAgent(ConfidenceAgent):
    """Knows the fixed run order (baseline, then faults by id) and counts resets."""

    def __init__(self, failing: range) -> None:
        super().__init__(None, None)
        self.failing, self.resets = failing, -1

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.resets += 1
        self.first = 0.0 if self.resets in self.failing else 1.0


def test_residual_risk_a_rehearsing_agent_still_calibrates_perfectly() -> None:
    """Residual risk documented in the ADR-0016 amendment (issue #66, not fixed here): fault
    runs do not blind the agent seed or the episode order, so step-0 confidence can still be
    made to match the outcome. Update this test when fault runs are blinded."""
    honest = run_two_step(ConfidenceAgent(0.5, 0.5))
    # 4 baseline episodes, then bat.power_brownout (succeeds), then drv (fails): resets 8-11.
    gamer = run_two_step(ResetCountingAgent(range(8, 12)))
    scorecard_mod.validate(gamer)
    assert all(c == pytest.approx(0.75) for c in _calibrations(honest["subsystem"])[:4])
    assert all(c == pytest.approx(1.0) for c in _calibrations(gamer["subsystem"])[:4])


def test_legacy_subsystem_blocks_still_validate_with_a_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A 0.4.1 block (no confidence_step, no first_confidence) is recomputed the old way."""
    sc = run_two_step(ConfidenceAgent(0.5, "oracle"))
    legacy = copy.deepcopy(sc)
    legacy["subsystem"] = _legacy_block(sc)
    for r in legacy["results"]:
        for e in r["episode_outcomes"]:
            e.pop("first_confidence", None)
    assert "confidence_step" not in legacy["subsystem"]
    scorecard_mod.validate(legacy)
    p = tmp_path / "legacy.json"
    p.write_text(json.dumps(legacy))
    assert main(["validate", str(p)]) == 0
    assert "in hindsight" in capsys.readouterr().out
    p.write_text(json.dumps(sc))
    assert main(["validate", str(p)]) == 0
    assert "in hindsight" not in capsys.readouterr().out


def test_non_finite_numbers_are_rejected_everywhere(tmp_path: Path) -> None:
    for ftype, comp, param in (
        ("imu_bias", "imu", "bias"),
        ("ft_drift", "ft", "drift_per_step"),
        ("encoder_quantisation", "enc_a", "step"),
        ("imu_bias_walk", "imu", "walk_std"),
        ("bus_packet_loss", "can0", "loss_prob"),
    ):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(FaultError):
                FaultPlan.from_document(spec(fault(ftype, comp, params={param: bad})), manifest())
    p = tmp_path / "f.json"
    p.write_text(
        '{"faults_schema_version": "0.1.0", "faults": [{"id": "x", "type": "imu_bias", '
        '"component": "imu", "params": {"bias": NaN}}]}'
    )
    with pytest.raises(FaultError, match=r"non-finite|NaN"):
        load_fault_plan(p, manifest())
    p.write_text('{"a": ' * 40 + "1" + "}" * 40)
    with pytest.raises(FaultError, match="nesting"):
        load_fault_plan(p, manifest())
    deep: Any = {"x-a": 1}
    for _ in range(40):
        deep = {"x-a": deep}
    with pytest.raises(FaultError, match="nesting"):
        FaultPlan.from_document(spec(fault("imu_bias", "imu"), **{"x-deep": deep}), manifest())


def test_encoder_dropout_can_drop_on_the_first_active_step() -> None:
    b = bound("encoder_dropout", {"drop_prob": 1.0}, obs=(0,), onset=3)
    rows = run_obs(b, 1, n=6)
    clean = [1.0 + 0.01 * k for k in range(6)]
    assert [r[0] for r in rows[:3]] == clean[:3]
    assert rows[3][0] == clean[2]  # first active step holds the previous reading
    assert all(r[0] == clean[2] for r in rows[3:])


def test_find_actuator_alias_is_kept() -> None:
    from provingground.embodiment import sim

    assert sim._find_actuator is sim.find_mujoco_actuator


# -- CLI ----------------------------------------------------------------------------------------
def test_cli_faults_need_an_embodiment_and_reject_docker(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = str(EXAMPLES / "random_agent.py")
    base_args = ["run", "gridworld-demo", "--agent", agent, "--out", str(tmp_path / "o.json")]
    assert main([*base_args, "--faults", "sweep"]) == 2
    emb = tmp_path / "e.json"
    emb.write_text(json.dumps(manifest()))
    assert (
        main([*base_args, "--embodiment", str(emb), "--faults", "sweep", "--backend", "docker"])
        == 2
    )
    assert main([*base_args, "--embodiment", str(emb), "--faults", "sweep"]) == 1
    assert "supports fault injection" in capsys.readouterr().err
    bad = tmp_path / "f.json"
    bad.write_text(json.dumps(spec(fault("encoder_dropout", "imu"))))
    assert main([*base_args, "--embodiment", str(emb), "--faults", str(bad)]) == 1
    assert "needs a sensor (encoder)" in capsys.readouterr().err


# -- MuJoCo (optional extra) ---------------------------------------------------------------------
def ant_manifest() -> dict[str, Any]:
    doc = manifest()
    doc["components"][0]["joint"] = "hip_1"  # enc_a
    doc["components"][3]["joint"] = "hip_1"  # act_a: resolved through the joint
    doc["components"][4]["joint"] = "ankle_1"
    return doc


class ListAgent:
    name = "zeros"
    adapter = "gymnasium-policy"
    model = None

    def reset(self, seed: int) -> None: ...
    def act(self, obs: Any) -> list[float]:
        return [0.5] * 8

    def usage(self) -> dict[str, Any]:
        return {}

    def fingerprint(self) -> str:
        return "1" * 64

    def close(self) -> None: ...


def test_locomotion_applies_faults_to_observations_and_actions() -> None:
    pytest.importorskip("mujoco")
    emb = Embodiment.from_document(ant_manifest())
    plan = FaultPlan.from_document(
        spec(
            fault("encoder_quantisation", "enc_a", params={"step": 10.0}),
            fault("power_brownout", "bat", params={"sag_fraction": 1.0}),
            fault("imu_bias", "imu"),
        ),
        emb.document,
    )
    suite = Suite(
        "l", "1", 1, [Scenario("loc", "mujoco-locomotion", 1, 6, params={"id": "Ant-v5"})]
    )
    runs = [Runner(suite, ListAgent(), embodiment=emb, faults=plan).run() for _ in range(2)]
    assert runs[0]["subsystem"] == runs[1]["subsystem"]  # deterministic
    scorecard_mod.validate(runs[0])
    rows = {r["id"]: r for r in runs[0]["subsystem"]["faults"]}
    assert rows["enc_a.encoder_quantisation"]["applied"] and rows["bat.power_brownout"]["applied"]
    assert not rows["imu.imu_bias"]["applied"]
    # the environment really changes: quantised joint entry, silenced actuators
    from provingground.envs.locomotion import LocomotionEnv

    p = {"embodiment": emb.document, "faults": plan.document}
    env = LocomotionEnv(p)
    ref = LocomotionEnv({})
    try:
        env.apply_perturbation("fault:enc_a.encoder_quantisation")
        o_f, o_r = env.reset(3), ref.reset(3)
        assert o_f != o_r and all(
            abs(v) < 1e-9 or abs(round(v / 10.0) * 10.0 - v) < 1e-9 for v in [o_f[5]]
        )
        env.apply_perturbation("fault:bat.power_brownout")
        env.reset(3)
        ref.reset(3)
        for _ in range(5):
            env.step([1.0] * 8)
            ref.step([1.0] * 8)
        # sag_fraction 1.0 silences every motor, so the faulted Ant moves differently
        assert list(env._u.data.qpos) != list(ref._u.data.qpos)
        with pytest.raises(ValueError, match="no fault plan"):
            ref.apply_perturbation("fault:x")
    finally:
        env.close()
        ref.close()


def test_cli_fault_sweep_on_locomotion(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    suite = tmp_path / "s.yaml"
    suite.write_text(
        "suite_schema_version: '0.1.0'\nname: tiny-loco\nversion: '1.0.0'\nseed: 1\n"
        "thresholds: {min_success_rate: 0.0}\nscenarios:\n"
        "  - {name: loc, environment: mujoco-locomotion, episodes: 1, max_steps: 4,\n"
        "     params: {id: Ant-v5}}\n"
    )
    emb = tmp_path / "e.json"
    emb.write_text(json.dumps(ant_manifest()))
    out = tmp_path / "sc.json"
    agent = str(EXAMPLES / "ant_gait_agent.py")
    argv = [
        "run",
        str(suite),
        "--agent",
        agent,
        "--out",
        str(out),
        "--no-trace",
        "--embodiment",
        str(emb),
    ]
    assert main([*argv, "--faults", "sweep"]) == 0
    sc = json.loads(out.read_text())
    ids = {f["id"] for f in sc["subsystem"]["faults"]}
    assert ids == {
        "enc_a.encoder_dropout",
        "enc_a.encoder_quantisation",
        "drv.driver_thermal_derating",
    }
    assert main(["validate", str(out)]) == 0
    assert main([*argv, "--faults", "sweep", "--subsystem", "nope"]) == 1

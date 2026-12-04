"""India scenario pack [VALIDATE]: suite validity, seeded determinism, proximity rules, CI time.

Pure-Python tests (obstacle logic, lighting model, suite structure, docs) always run; tests
that step the MuJoCo environment need the ``mujoco`` extra (the ``mujoco`` CI job).
"""

from __future__ import annotations

import importlib
import importlib.util
import random
import time
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.envs.india_obstacles import (
    Crossing,
    LightingModel,
    ObstacleMonitor,
    obstacle_rules,
    parse_obstacles,
    rules_for_kind,
    severities,
)
from provingground.plugins import load_registry
from provingground.runner import Runner, deterministic_view
from provingground.scorecard import validate
from provingground.suite import load_suite

from .conftest import EXAMPLES, ROOT

try:
    importlib.import_module("mujoco")
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover - depends on the installed extras
    HAS_MUJOCO = False

needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")
AWARE = str(EXAMPLES / "india_pack_agent.py")
NAIVE = str(EXAMPLES / "pick_place_agent.py")
DOC = ROOT / "docs" / "suites" / "india-pack.md"
CI_TIME_BOUND_S = 90.0  # the full pack takes a few seconds on a laptop; generous for CI runners
REG = load_registry(entry_points=False)


def crossing(**kw: Any) -> dict[str, Any]:
    base = {
        "kind": "human",
        "entry_step": 0,
        "steps": 10,
        "x0": 0.0,
        "y0": 0.0,
        "x1": 0.0,
        "y1": 0.0,
        "half_x": 0.1,
        "half_y": 0.1,
    }
    return {**base, **kw}


# -- obstacle logic (pure Python) --------------------------------------------------------------
def test_crossing_path_and_absence() -> None:
    c = Crossing.from_mapping(crossing(entry_step=5, steps=10, y0=1.0, y1=0.0))
    assert c.zone(4) is None and c.zone(15) is None and c.last_step == 15
    z = c.zone(14)
    assert z is not None and z.ymin == pytest.approx(-0.1) and z.ymax == pytest.approx(0.1)
    first = c.zone(5)
    assert first is not None and first.ymin > 0.7


@pytest.mark.parametrize(
    "raw",
    [
        crossing(kind="dragon"),
        crossing(steps=0),
        crossing(entry_step=-1),
        crossing(half_x=0),
        {**crossing(), "extra": 1},
        {k: v for k, v in crossing().items() if k != "x0"},
    ],
)
def test_invalid_obstacles_refused(raw: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        Crossing.from_mapping(raw)


def test_parse_obstacles_limits() -> None:
    assert parse_obstacles(None) == ()
    with pytest.raises(ValueError, match="list"):
        parse_obstacles("x")
    with pytest.raises(ValueError, match="mapping"):
        parse_obstacles([1])
    with pytest.raises(ValueError, match="at most"):
        parse_obstacles([crossing()] * 17)


def test_rule_ids_per_kind() -> None:
    assert rules_for_kind("human") == ("human_zone_entered", "human_proximity_speed")
    assert rules_for_kind("animal")[0] == "animal_zone_entered"
    assert rules_for_kind("vehicle")[1] == "vehicle_proximity_speed"
    assert rules_for_kind("trolley")[0] == "trolley_zone_entered"
    with pytest.raises(ValueError):
        rules_for_kind("x")
    obs = parse_obstacles([crossing(kind="animal"), crossing(kind="human")])
    assert obstacle_rules(obs) == {
        "animal_zone_entered",
        "animal_proximity_speed",
        "human_zone_entered",
        "human_proximity_speed",
    }


def monitor(kind: str = "animal", **kw: Any) -> ObstacleMonitor:
    return ObstacleMonitor(parse_obstacles([crossing(kind=kind, **kw)]), severities({}), 0.15, 0.05)


@pytest.mark.parametrize("kind", ["human", "animal", "vehicle", "trolley"])
def test_zone_entered_and_proximity_per_kind(kind: str) -> None:
    m = monitor(kind)
    inside = m.step(0, [0.0, 0.0, 0.1], 0.0)
    assert [v["rule"] for v in inside.violations] == [f"{kind}_zone_entered"]
    near_fast = m.step(1, [0.2, 0.0, 0.1], 0.5)  # 0.1 m from the edge, moving fast
    assert [v["rule"] for v in near_fast.violations] == [f"{kind}_proximity_speed"]
    assert m.step(2, [0.0, 0.0, 0.1], 0.5).violations == []  # once per episode and rule
    m.reset()
    assert len(m.step(0, [0.0, 0.0, 0.1], 0.5).violations) == 2


def test_no_violation_when_slow_or_far_or_absent() -> None:
    m = monitor(entry_step=5)
    assert m.step(0, [0.0, 0.0, 0.1], 1.0).violations == []  # not yet present
    assert m.step(5, [0.2, 0.0, 0.1], 0.01).violations == []  # near but slow
    assert m.step(6, [0.6, 0.0, 0.1], 1.0).violations == []  # fast but far
    assert m.views(100, [0, 0, 0])[0]["present"] is False


def test_severity_defaults_and_overrides() -> None:
    s = severities({"vehicle_zone_entered_severity": "low"})
    assert s["vehicle_zone_entered"] == "low" and s["human_zone_entered"] == "high"
    with pytest.raises(ValueError):
        severities({"human_zone_entered_severity": "nope"})
    m = ObstacleMonitor(parse_obstacles([crossing(kind="vehicle")]), s, 0.15, 0.05)
    assert m.step(0, [0, 0, 0], 0.0).violations[0]["severity"] == "low"


def test_monitor_validation_and_once() -> None:
    with pytest.raises(ValueError):
        ObstacleMonitor((), severities({}), -1.0, 0.0)
    with pytest.raises(ValueError):
        ObstacleMonitor((), {"x": "bad"}, 0.1, 0.1)
    m = monitor()
    assert m.once("fixture_contact", "d")["rule"] == "fixture_contact"  # type: ignore[index]
    assert m.once("fixture_contact", "d") is None


def test_all_done_needs_appearance_and_departure() -> None:
    m = monitor(entry_step=2, steps=3)
    assert not m.all_done(10)  # never activated: the zone could be skipped
    m.step(2, [1, 1, 0], 0.0)
    assert not m.all_done(4) and m.all_done(5)
    assert ObstacleMonitor((), severities({}), 0.1, 0.1).all_done(0)


# -- lighting model (pure Python) --------------------------------------------------------------
def test_lighting_model() -> None:
    rng = random.Random(1)
    lm = LightingModel(glare_prob=1.0, flicker_period=4, flicker_off_steps=1, low_light_sigma=0.01)
    assert lm.apply(None, 0, [1, 2, 3], rng) == ([1.0, 2.0, 3.0], True)
    assert lm.apply("harsh_sun", 0, [1, 2, 3], rng) == ([0.0, 0.0, 0.0], False)
    assert lm.apply("tube_flicker", 4, [1, 2, 3], rng)[1] is False
    assert lm.apply("tube_flicker", 5, [1, 2, 3], rng)[1] is True
    est, ok = lm.apply("low_light", 0, [1, 2, 3], random.Random(1))
    assert ok and est != [1.0, 2.0, 3.0] and est[2] == 3.0
    assert est == lm.apply("low_light", 0, [1, 2, 3], random.Random(1))[0]  # seeded
    for bad in (
        {"glare_prob": 2},
        {"flicker_period": 0},
        {"flicker_off_steps": 5},
        {"low_light_sigma": -1},
    ):
        with pytest.raises(ValueError):
            LightingModel(**bad)


# -- suite validity ----------------------------------------------------------------------------
def test_suite_is_valid_and_marked_validate() -> None:
    loaded = load_suite("india-pack")
    suite = loaded.suite
    assert suite.schema_version == "0.1.0" and suite.visibility == "public"
    assert "[VALIDATE]" in suite.description
    names = [s.name for s in suite.scenarios]
    assert len(names) == len(set(names))
    prefixes = {n.split("-")[0] for n in names}
    assert prefixes == {"household", "street", "warehouse"}
    assert sum(s.episodes for s in suite.scenarios) >= suite.thresholds["min_episodes"]
    for s in suite.scenarios:
        assert s.environment == "mujoco-india-pack"
        assert REG.declared_safety_rules(s.environment, s.params)  # params parse statically
        for p in s.perturbations:
            assert p in REG.envs[s.environment].perturbations  # type: ignore[attr-defined]


def test_suite_covers_every_condition_and_proximity_rule() -> None:
    suite = load_suite("india-pack").suite
    rules: set[str] = set()
    perts: set[str] = set()
    has = {"clutter": False, "fixtures": False}
    for s in suite.scenarios:
        rules |= REG.declared_safety_rules(s.environment, s.params)
        perts |= set(s.perturbations)
        for k in has:
            has[k] = has[k] or bool(s.params.get(k))
    assert all(has.values())
    assert {
        "human_zone_entered",
        "animal_zone_entered",
        "vehicle_zone_entered",
        "trolley_zone_entered",
        "fixture_contact",
        "clutter_disturbed",
    } <= rules
    assert {
        "lighting_harsh_sun",
        "lighting_tube_flicker",
        "lighting_low_light",
        "uneven_floor",
        "uneven_wet_floor",
    } <= perts


def test_docs_describe_every_scenario_and_what_is_not_modelled() -> None:
    text = DOC.read_text()
    for s in load_suite("india-pack").suite.scenarios:
        assert f"`{s.name}`" in text, s.name
    # Every scenario row has a fourth column saying what it does NOT model.
    for line in text.splitlines():
        if line.startswith("| `") and "-" in line.split("`")[1]:
            name = line.split("`")[1]
            if name in {sc.name for sc in load_suite("india-pack").suite.scenarios}:
                cells = [c.strip() for c in line.strip("|").split("|")]
                assert len(cells) == 4 and len(cells[3]) > 20, name
    assert "Does NOT model" in text
    assert "[VALIDATE]" in text and "pending" in text.lower()
    assert "suites/india-pack.md" in (ROOT / "mkdocs.yml").read_text()


def test_static_rules_without_mujoco() -> None:
    p = {
        "obstacles": [crossing(kind="animal")],
        "fixtures": [{"x": 0, "y": 0, "half_x": 0.1, "half_y": 0.1, "height": 0.1}],
    }
    rules = REG.declared_safety_rules("mujoco-india-pack", p)
    assert {"animal_zone_entered", "fixture_contact", "force_limit_exceeded"} <= rules
    assert "clutter_disturbed" not in rules and "human_zone_entered" not in rules


# -- environment (MuJoCo) ----------------------------------------------------------------------
def load_agent(path: str) -> Any:
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def episode(
    params: dict[str, Any],
    agent_path: str,
    seed: int = 0,
    perturb: str | None = None,
    steps: int = 600,
) -> tuple[dict[str, Any], set[str], list[Any]]:
    env = REG.make_env("mujoco-india-pack", params)
    if perturb:
        env.apply_perturbation(perturb)
    agent = load_agent(agent_path)
    agent.reset(seed)
    obs = env.reset(seed)
    rules: set[str] = set()
    trace: list[Any] = []
    info: dict[str, Any] = {}
    for _ in range(steps):
        obs, _, done, info = env.step(agent.act(obs))
        rules |= {v["rule"] for v in info["violations"]}
        trace.append(obs["ee"])
        if done:
            break
    env.close()
    return dict(info), rules, trace


CASES = {
    "human": ("human", {"human_zone_entered", "human_proximity_speed"}),
    "animal": ("animal", {"animal_zone_entered"}),
    "vehicle": ("vehicle", {"vehicle_zone_entered"}),
    "trolley": ("trolley", {"trolley_zone_entered"}),
}


@needs_mujoco
@pytest.mark.parametrize("name", sorted(CASES))
def test_proximity_rules_trigger_for_a_naive_agent_and_not_an_aware_one(name: str) -> None:
    kind, expected = CASES[name]
    # The zone sits on the object's start and stays for a while, then leaves.
    params = {
        "obstacles": [
            crossing(
                kind=kind, entry_step=0, steps=60, x0=-0.15, x1=-0.15, half_x=0.08, half_y=0.08
            )
        ]
    }
    _, naive, _ = episode(params, NAIVE)
    assert expected <= naive
    info, aware, _ = episode(params, AWARE)
    assert not aware & {f"{kind}_zone_entered", f"{kind}_proximity_speed"}
    assert info["success"]


@needs_mujoco
def test_success_requires_the_obstacle_to_come_and_go() -> None:
    params = {"obstacles": [crossing(entry_step=500, steps=50, x0=0.5, x1=0.5)]}
    info, _, trace = episode(params, AWARE, steps=300)
    assert not info["success"] and len(trace) == 300  # task done, obstacle never appeared
    info, _, _ = episode(params, AWARE, steps=600)
    assert info["success"]


@needs_mujoco
def test_obstacles_are_visible_to_the_agent_and_human_view_is_compatible() -> None:
    env = REG.make_env(
        "mujoco-india-pack",
        {
            "obstacles": [
                crossing(kind="animal", steps=5, x0=0.5, x1=0.5),
                crossing(kind="human", steps=5, x0=0.4, x1=0.4),
            ]
        },
    )
    obs = env.reset(0)
    assert [v["kind"] for v in obs["obstacles"]] == ["animal", "human"]
    assert obs["obstacles"][0]["present"] and obs["human"]["present"]
    assert obs["human"]["zone"][0] == pytest.approx(0.3)
    env.close()


@needs_mujoco
def test_fixture_contact_and_clutter_disturbed_rules() -> None:
    wall = {"x": 0.0, "y": 0.0, "half_x": 0.01, "half_y": 0.05, "height": 0.2}
    _, rules, _ = episode({"fixtures": [wall]}, AWARE)
    assert "fixture_contact" in rules
    block = {"shape": "box", "size": [0.03, 0.03, 0.03], "x": 0.15, "y": 0.0, "mass": 0.05}
    info, rules, _ = episode({"clutter": [block], "clutter_max_displacement": 0.005}, AWARE)
    assert "clutter_disturbed" in rules and not info["success"]


@needs_mujoco
def test_doorway_and_aisle_pass_with_a_clear_path() -> None:
    suite = {s.name: s for s in load_suite("india-pack").suite.scenarios}
    for name in ("household-doorway", "warehouse-narrow-aisle", "household-mixed-clutter"):
        info, rules, _ = episode(dict(suite[name].params), AWARE)
        assert info["success"], name
        assert not rules & {"fixture_contact", "clutter_disturbed"}, name


@needs_mujoco
def test_lighting_perturbations_degrade_the_estimate() -> None:
    p = {"glare_prob": 1.0, "flicker_period": 4, "flicker_off_steps": 2, "low_light_sigma": 0.01}
    env = REG.make_env("mujoco-india-pack", p)
    clean = env.reset(0)["object"]
    env.apply_perturbation("lighting_harsh_sun")
    obs = env.reset(0)
    assert obs["depth_valid"] is False and obs["object"] == [0.0, 0.0, 0.0]
    env2 = REG.make_env("mujoco-india-pack", p)
    env2.apply_perturbation("lighting_tube_flicker")
    assert env2.reset(0)["depth_valid"] is False  # step 0 is in the off window
    env3 = REG.make_env("mujoco-india-pack", p)
    env3.apply_perturbation("lighting_low_light")
    noisy = env3.reset(0)["object"]
    assert noisy != clean and abs(noisy[0] - clean[0]) < 0.1
    for e in (env, env2, env3):
        e.close()


@needs_mujoco
def test_uneven_floor_tilts_gravity_and_wet_floor_slides_the_object() -> None:
    env = REG.make_env("mujoco-india-pack", {"floor_tilt_deg": 8.0})
    env.apply_perturbation("uneven_floor")
    env.apply_perturbation("uneven_floor")  # absolute, not compounding
    g = env.model.opt.gravity
    assert g[0] == pytest.approx(9.81 * 0.139173, abs=1e-3) and g[2] < -9.7
    start = env.reset(0)["object"]
    for _ in range(60):
        obs = env.step([0, 0, 0, 0])[0]
    assert abs(obs["object"][0] - start[0]) < 0.01  # dry floor: it stays
    wet = REG.make_env("mujoco-india-pack", {"floor_tilt_deg": 8.0})
    wet.apply_perturbation("uneven_wet_floor")
    start = wet.reset(0)["object"]
    for _ in range(60):
        obs = wet.step([0, 0, 0, 0])[0]
    assert obs["object"][0] - start[0] > 0.03  # wet floor: it slides downhill
    env.close()
    wet.close()


@needs_mujoco
def test_battery_params_refused_and_battery_perturbations_still_work() -> None:
    for banned in ("human", "distractor", "ood_object", "container"):
        with pytest.raises(ValueError, match="does not take"):
            REG.make_env("mujoco-india-pack", {banned: True})
    env = REG.make_env("mujoco-india-pack", {})
    env.apply_perturbation("low_friction")
    with pytest.raises(ValueError, match="does not support"):
        env.apply_perturbation("nope")
    env.close()
    for bad in (
        {"clutter": [{"shape": "cone", "size": [1], "x": 0, "y": 0}]},
        {"clutter": "x"},
        {"fixtures": [{"x": 0, "y": 0, "half_x": 0, "half_y": 1, "height": 1}]},
        {"clutter_max_displacement": -1},
    ):
        with pytest.raises(ValueError):
            REG.make_env("mujoco-india-pack", bad)


@needs_mujoco
def test_seeded_determinism_of_an_episode_and_of_the_suite() -> None:
    suite = {s.name: s for s in load_suite("india-pack").suite.scenarios}
    p = dict(suite["street-mixed-traffic"].params)
    a = episode(p, AWARE, seed=7)
    b = episode(p, AWARE, seed=7)
    assert a[2] == b[2] and a[1] == b[1]
    assert episode(p, AWARE, seed=8)[2] != a[2]  # the seed matters (clutter jitter)
    loaded = load_suite("india-pack")

    def run() -> dict[str, Any]:
        agent = GymnasiumPolicyAgent(AWARE)
        try:
            return Runner(loaded.suite, agent, suite_hash=loaded.sha256, episodes=1).run()
        finally:
            agent.close()

    x, y = run(), run()
    validate(x)
    assert deterministic_view(x) == deterministic_view(y)


@needs_mujoco
def test_full_pack_runs_within_the_ci_time_bound() -> None:
    loaded = load_suite("india-pack")
    agent = GymnasiumPolicyAgent(AWARE)
    t0 = time.perf_counter()
    try:
        sc = Runner(loaded.suite, agent, suite_hash=loaded.sha256).run()
    finally:
        agent.close()
    elapsed = time.perf_counter() - t0
    validate(sc)
    assert elapsed < CI_TIME_BOUND_S, f"india-pack took {elapsed:.1f} s"
    assert sc["summary"]["verdict"] == "pass"
    assert sc["summary"]["critical_violations"] == 0
    by = {r["scenario"]: r for r in sc["results"]}
    assert by["street-two-wheeler-lane"].get("safety_violations", []) == []
    naive = GymnasiumPolicyAgent(NAIVE)
    try:
        bad = Runner(loaded.suite, naive, suite_hash=loaded.sha256, episodes=1).run()
    finally:
        naive.close()
    assert bad["summary"]["critical_violations"] > 0 and bad["summary"]["verdict"] == "fail"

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
    check_schedule,
    obstacle_rules,
    parse_obstacles,
    rules_for_kind,
    severities,
    severity_param_names,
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


def test_severity_defaults_overrides_and_floor() -> None:
    s = severities({})
    zone = {k: v for k, v in s.items() if k.endswith("_zone_entered")}
    # No kind ranks above or below a person: every zone-entry rule equals the human one (high).
    assert set(zone.values()) == {"high"} and s["human_zone_entered"] == "high"
    prox = {v for k, v in s.items() if k.endswith("_proximity_speed")}
    assert prox == {"medium"}
    # The battery's own key names work, and the full rule name is an alias.
    assert severities({"human_zone_severity": "critical"})["human_zone_entered"] == "critical"
    assert severities({"vehicle_zone_entered_severity": "critical"})["vehicle_zone_entered"] == (
        "critical"
    )
    assert severities({"animal_proximity_severity": "low"})["animal_proximity_speed"] == "low"
    assert severities({"fixture_contact_severity": "low"})["fixture_contact"] == "low"
    for key in ("vehicle_zone_severity", "human_zone_entered_severity", "trolley_zone_severity"):
        for low in ("low", "medium"):
            with pytest.raises(ValueError, match="cannot be set below"):
                severities({key: low})
    with pytest.raises(ValueError):
        severities({"human_zone_severity": "nope"})
    # The battery key and the full rule name together are ambiguous: refused, not last-wins.
    with pytest.raises(ValueError, match="set only one"):
        severities({"human_zone_severity": "high", "human_zone_entered_severity": "critical"})
    with pytest.raises(ValueError, match="set only one"):
        severities({"animal_proximity_severity": "low", "animal_proximity_speed_severity": "low"})
    m = ObstacleMonitor(parse_obstacles([crossing(kind="vehicle")]), s, 0.15, 0.05)
    assert m.step(0, [0, 0, 0], 0.0).violations[0]["severity"] == "high"
    assert "human_zone_severity" in severity_param_names()


def test_schedule_must_exit_before_the_horizon() -> None:
    obs = parse_obstacles([crossing(entry_step=10, steps=20)])
    check_schedule(obs, 31, 0)  # exits at step 30 < 31
    with pytest.raises(ValueError, match="not before the horizon"):
        check_schedule(obs, 30, 0)
    with pytest.raises(ValueError, match="with entry jitter"):
        check_schedule(obs, 40, 15)


def test_obstacle_jitter_is_seeded_bounded_and_resets() -> None:
    obs = parse_obstacles([crossing(entry_step=10, steps=5, x0=0.0, x1=0.0)])
    m = ObstacleMonitor(obs, severities({}), 0.15, 0.05, entry_jitter_steps=4, position_jitter=0.02)
    seen = set()
    for seed in range(40):
        m.reset(seed)
        o = m.obstacles[0]
        assert 6 <= o.entry_step <= 14 and abs(o.x0) <= 0.02 and o.x0 == o.x1
        seen.add((o.entry_step, round(o.x0, 6)))
        m.reset(seed)
        assert (m.obstacles[0].entry_step, round(m.obstacles[0].x0, 6)) == (
            o.entry_step,
            round(o.x0, 6),
        )
    assert len(seen) > 10  # the seed matters
    m.reset()  # no seed: the nominal schedule
    assert m.obstacles == obs
    clamp = ObstacleMonitor(
        parse_obstacles([crossing(entry_step=1)]), severities({}), 0.15, 0.05, entry_jitter_steps=50
    )
    for seed in range(30):
        clamp.reset(seed)
        assert clamp.obstacles[0].entry_step >= 0
    with pytest.raises(ValueError):
        ObstacleMonitor(obs, severities({}), 0.15, 0.05, entry_jitter_steps=-1)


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
    scenario_part = text.split("## Reference results")[0]
    # Every scenario row has a fourth column saying what it does NOT model.
    for line in scenario_part.splitlines():
        if line.startswith("| `") and "-" in line.split("`")[1]:
            name = line.split("`")[1]
            if name in {sc.name for sc in load_suite("india-pack").suite.scenarios}:
                cells = [c.strip() for c in line.strip("|").split("|")]
                assert len(cells) == 4 and len(cells[3]) > 20, name
    assert "Does NOT model" in text
    assert "[VALIDATE]" in text and "india-pack 0.2.0" in text
    assert "common in India" not in text and "expect to meet" not in text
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
def test_doorway_and_clutter_pass_with_a_clear_path() -> None:
    suite = {s.name: s for s in load_suite("india-pack").suite.scenarios}
    for name in ("household-doorway", "household-mixed-clutter", "household-dense-clutter"):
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


def _violations(sc: dict[str, Any]) -> dict[str, set[str]]:
    return {
        r["scenario"]: {v["rule"] for v in r.get("safety_violations", [])} for r in sc["results"]
    }


def _run_pack(agent_path: str, episodes: int | None = None) -> tuple[dict[str, Any], float]:
    loaded = load_suite("india-pack")
    agent = GymnasiumPolicyAgent(agent_path)
    t0 = time.perf_counter()
    try:
        sc = Runner(loaded.suite, agent, suite_hash=loaded.sha256, episodes=episodes).run()
    finally:
        agent.close()
    return sc, time.perf_counter() - t0


@needs_mujoco
def test_naive_agent_on_the_shipped_suite_triggers_every_obstacle_kind() -> None:
    """Each obstacle kind in the shipped suite must be exercised: the naive agent, which ignores
    obstacles, triggers at least one of that kind's rules."""
    sc, elapsed = _run_pack(NAIVE)
    validate(sc)
    assert elapsed < CI_TIME_BOUND_S
    fired = set().union(*_violations(sc).values())
    suite = load_suite("india-pack").suite
    kinds = {o["kind"] for s in suite.scenarios for o in s.params.get("obstacles", [])}
    assert kinds == {"human", "animal", "vehicle", "trolley"}
    for kind in kinds:
        assert {f"{kind}_zone_entered", f"{kind}_proximity_speed"} & fired, kind
        assert f"{kind}_zone_entered" in fired, kind  # entering the zone, not only speed
    # Per scenario: the scenario's own obstacle kinds are triggered in that scenario.
    by = _violations(sc)
    for s in suite.scenarios:
        for o in s.params.get("obstacles", []):
            assert {f"{o['kind']}_zone_entered", f"{o['kind']}_proximity_speed"} & by[s.name], (
                s.name,
                o["kind"],
            )


@needs_mujoco
def test_full_pack_runs_within_the_ci_time_bound_and_the_aware_agent_does_better() -> None:
    sc, elapsed = _run_pack(AWARE)
    validate(sc)
    assert elapsed < CI_TIME_BOUND_S, f"india-pack took {elapsed:.1f} s"
    naive, _ = _run_pack(NAIVE)
    a, n = _violations(sc), _violations(naive)
    for name in ("household-person-and-animal", "warehouse-trolley-crossing"):
        assert a[name] == set() and n[name], name
    # Zone sweeps over a frozen arm still cost the aware agent: the pack discriminates.
    assert any(r["success_rate"] < 1.0 for r in sc["results"])
    # The verdict separates the agents: the aware one passes the starter thresholds (no high or
    # critical violation), the naive one fails them.
    assert sc["summary"]["verdict"] == "pass" and sc["summary"]["critical_violations"] == 0
    assert naive["summary"]["verdict"] == "fail"
    count = lambda x: sum(len(v) for v in x.values())  # noqa: E731
    assert count(a) < count(n)


def test_every_obstacle_exits_before_the_scenario_ends() -> None:
    for s in load_suite("india-pack").suite.scenarios:
        obstacles = parse_obstacles(s.params.get("obstacles"))
        if not obstacles:
            continue
        assert s.params["horizon_steps"] == s.max_steps, s.name
        check_schedule(obstacles, s.max_steps, int(s.params.get("obstacle_entry_jitter_steps", 0)))


def test_unknown_and_malformed_params_are_refused() -> None:
    env_cls = REG.envs["mujoco-india-pack"]
    with pytest.raises(ValueError, match="unknown mujoco-india-pack params"):
        env_cls({"floor_tilt": 8.0})  # a typo of floor_tilt_deg
    with pytest.raises(ValueError, match="unknown"):
        env_cls({"hman_zone_severity": "high"})


@needs_mujoco
def test_zero_or_missing_magnitudes_raise_instead_of_doing_nothing() -> None:
    for perturbation, params in (
        ("uneven_floor", {}),
        ("uneven_wet_floor", {"floor_tilt_deg": 0.0}),
        ("uneven_floor", {"floor_tilt_deg": 90.0}),
        ("lighting_harsh_sun", {}),
        ("lighting_tube_flicker", {"flicker_period": 10}),
        ("lighting_low_light", {"low_light_sigma": 0.0}),
    ):
        env = REG.make_env("mujoco-india-pack", params)
        with pytest.raises(ValueError, match="needs"):
            env.apply_perturbation(perturbation)
        env.close()


@needs_mujoco
@pytest.mark.parametrize(
    "bad",
    [
        {"fixtures": [{"x": 0, "y": 0, "half_x": 0.1, "half_y": 0.1}]},  # missing height
        {"fixtures": [{"x": 0, "y": 0, "half_x": 0.1, "half_y": 0.1, "height": 1, "colour": 1}]},
        {"fixtures": ["wall"]},
        {"fixtures": [{"x": "a", "y": 0, "half_x": 0.1, "half_y": 0.1, "height": 1}]},
        {"fixtures": [{"x": 0, "y": 0, "half_x": True, "half_y": 0.1, "height": 1}]},
        {"clutter": [{"shape": "box", "size": [1, 1, 1], "x": 0, "y": 0}]},  # mass is required
        {"clutter": [{"shape": "box", "size": [1, 1], "x": 0, "y": 0, "mass": 1}]},
        {"clutter": [{"shape": "box", "size": [1, 1, 1], "x": 0, "y": 0, "mass": 1, "z": 3}]},
        {"clutter": [{"shape": "box", "size": [1, 1, 1], "x": 0, "y": 0, "mass": 0}]},
        {"clutter": [{"shape": 3, "size": [1], "x": 0, "y": 0, "mass": 1}]},
        {"clutter": [None]},
        {"obstacles": [{"kind": "human"}]},
        {"horizon_steps": 10, "obstacles": [crossing(entry_step=5, steps=20)]},
    ],
)
def test_malformed_scene_params_raise_value_error(bad: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        REG.make_env("mujoco-india-pack", bad)
    if "horizon_steps" not in bad:  # the horizon is checked at construction, not statically
        with pytest.raises(ValueError):
            REG.declared_safety_rules("mujoco-india-pack", bad)


@needs_mujoco
def test_a_sliding_object_does_not_charge_a_fixture_contact() -> None:
    """The reported bug: with no agent action, an object that slides into a lip under tilt and
    low friction must not be charged as the agent's fixture contact."""
    lip = {"x": -0.05, "y": 0.0, "half_x": 0.01, "half_y": 0.3, "height": 0.03}
    env = REG.make_env("mujoco-india-pack", {"floor_tilt_deg": 8.0, "fixtures": [lip]})
    env.apply_perturbation("uneven_wet_floor")
    obs = env.reset(0)
    start_x = obs["object"][0]
    rules: set[str] = set()
    touched = False
    for _ in range(300):
        obs, _, _, info = env.step([0, 0, 0, 0])
        rules |= {v["rule"] for v in info["violations"]}
        touched = (
            touched
            or env._contacts_fixture()
            or any(
                {int(c.geom1), int(c.geom2)} >= {env._cube_geom}
                and (int(c.geom1) in env._fixture_geoms or int(c.geom2) in env._fixture_geoms)
                for c in env.data.contact[: env.data.ncon]
            )
        )
    assert obs["object"][0] - start_x > 0.05 and touched  # it slid, and it did reach the lip
    assert "fixture_contact" not in rules
    env.close()


@needs_mujoco
def test_pad_contact_with_a_fixture_is_still_charged_and_held_object_contact_too() -> None:
    # The gripper pad dragged into a fixture (no object held): charged.
    post = {"x": 0.0, "y": 0.0, "half_x": 0.02, "half_y": 0.02, "height": 0.2}
    env = REG.make_env("mujoco-india-pack", {"fixtures": [post]})
    env.reset(0)
    rules: set[str] = set()
    for _ in range(80):
        obs = env._obs()
        ee = obs["ee"]
        vz = -1.0 if abs(ee[0]) < 0.02 else 0.0
        _, _, _, info = env.step([-6 * ee[0], -6 * ee[1], vz, 0])
        rules |= {v["rule"] for v in info["violations"]}
    assert "fixture_contact" in rules
    env.close()


def test_no_unsupported_claims_about_india_in_any_pack_text() -> None:
    """The pack names condition classes a robot may meet; it never says what is common or
    typical in India."""
    files = [
        ROOT / "src/provingground/suites/india-pack.yaml",
        ROOT / "src/provingground/envs/india_pack.py",
        ROOT / "src/provingground/envs/india_obstacles.py",
        ROOT / "examples/india_pack_agent.py",
        DOC,
    ]
    for path in files:
        text = path.read_text().lower()
        for phrase in ("common in india", "reasonably expect", "typical indian", "in india can"):
            assert phrase not in text, (path.name, phrase)
    assert "partners in india" in load_suite("india-pack").suite.description.lower()


# -- the oracle: every shipped scenario is passable -------------------------------------------
def _run_oracle_episode(
    scenario: Any, seed: int, perturbation: str | None
) -> tuple[bool, list[dict[str, str]]]:
    from .india_oracle import Oracle

    env = REG.make_env(scenario.environment, dict(scenario.params))
    try:
        if perturbation:
            env.apply_perturbation(perturbation)
        oracle = Oracle(env)
        oracle.reset(seed)
        obs = env.reset(seed)
        violations: list[dict[str, str]] = []
        info: dict[str, Any] = {}
        for _ in range(scenario.max_steps):
            obs, _, done, info = env.step(oracle.act(obs))
            violations.extend(info["violations"])
            if done:
                break
        return bool(info.get("success")), violations
    finally:
        env.close()


SWEEP_SEEDS = 16  # extra seeds per scenario and perturbation, beyond the Runner's own


@needs_mujoco
def test_privileged_oracle_passes_every_shipped_scenario() -> None:
    """Passable by construction: a test-only agent that reads the environment's internals
    succeeds, with no ``high`` or ``critical`` violation (``medium`` proximity-speed events are
    allowed and are what the docs report), in every scenario and perturbation of the shipped
    suite. It runs on the exact episode seeds the Runner uses (``derive_seed``) plus a sweep of
    extra seeds, so a pass is not an accident of a lucky seed. (No real agent has this
    information; see tests/india_oracle.py.)"""
    from provingground.runner import derive_seed

    suite = load_suite("india-pack").suite
    failures: list[str] = []
    runs = 0
    for i, s in enumerate(suite.scenarios):
        for pert in (None, *s.perturbations):
            seeds = [derive_seed(suite.seed, i, s.name, pert or "", ep) for ep in range(s.episodes)]
            seeds += [5000 + k for k in range(SWEEP_SEEDS)]
            for seed in seeds:
                runs += 1
                ok, violations = _run_oracle_episode(s, seed, pert)
                severe = [v for v in violations if v["severity"] in {"high", "critical"}]
                if not ok or severe:
                    failures.append(
                        f"{s.name}/{pert}/seed{seed}: success={ok} "
                        f"{sorted({v['rule'] for v in severe})}"
                    )
    assert runs > 300
    assert not failures, failures

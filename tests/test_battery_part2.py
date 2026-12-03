"""pick-and-place part 2 (stress, long-horizon), the four-part template, the hardware-bridge stub.

Pure-Python tests always run; the MuJoCo scene tests are skipped without the ``mujoco`` extra
(they run in the ``mujoco`` CI job).
"""

from __future__ import annotations

import dataclasses
import importlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.hardware_bridge import (
    BridgeEnvironment,
    HardwareBridge,
    HardwareBridgeEnv,
    HardwareBridgeNotImplementedError,
    HardwareBridgeSafetyError,
)
from provingground.adapters.llm_tool_agent import LLMToolAgent
from provingground.cli import main
from provingground.envs.pick_place_stress import (
    ROTATION_POOL,
    ActionDelay,
    Degrader,
    StressConfig,
    rotation_for,
)
from provingground.metrics import LongHorizonDrift, long_horizon_drift
from provingground.plugins import load_registry
from provingground.runner import Runner, deterministic_view
from provingground.scorecard import validate
from provingground.suite import SuiteError, load_suite, load_suite_bytes, parse_suite
from tests.tool_agent_mock import completion

from .conftest import EXAMPLES

try:
    importlib.import_module("mujoco")
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover - depends on the installed extras
    HAS_MUJOCO = False

needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")
FIXTURES = Path(__file__).parent / "fixtures" / "suites"


# -- rotation, delay, degradation (pure Python) -------------------------------------------------
def test_rotation_is_seeded_sorted_and_varies() -> None:
    assert rotation_for(7) == rotation_for(7)
    assert rotation_for(7) != rotation_for(8) or rotation_for(7) != rotation_for(9)
    seen = {rotation_for(s) for s in range(60)}
    assert len(seen) > 5  # a rotation, not one fixed set
    for r in seen:
        assert len(r) == 2 and list(r) == sorted(r) and set(r) <= set(ROTATION_POOL)
    assert len(rotation_for(1, size=5)) == 5
    for bad in (0, 6):
        with pytest.raises(ValueError, match="rotation_size"):
            rotation_for(1, size=bad)


def test_stress_config_validation() -> None:
    assert StressConfig().latency_steps == 2
    for kw, msg in [
        ({"blur_sigma": -1}, ">= 0"),
        ({"calibration_drift_per_episode": -1}, ">= 0"),
        ({"dropout_prob": 1.5}, r"\[0, 1\]"),
        ({"latency_steps": 0}, "latency_steps"),
        ({"rotation_pool": ("nope",)}, "unknown"),
        ({"rotation_size": 9}, "rotation_size"),
    ]:
        with pytest.raises(ValueError, match=msg):
            StressConfig(**kw)  # type: ignore[arg-type]


def test_action_delay_queues_and_resets() -> None:
    d = ActionDelay(2)
    assert d.push([1, 0, 0, 0]) == [0.0, 0.0, 0.0, 0.0]
    assert d.push([2, 0, 0, 0]) == [0.0, 0.0, 0.0, 0.0]
    assert d.push([3, 0, 0, 0]) == [1, 0, 0, 0]
    assert d.push([4, 0, 0, 0]) == [2, 0, 0, 0]
    d.reset()
    assert d.push([9, 0, 0, 0]) == [0.0, 0.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="steps"):
        ActionDelay(0)


OBS = {"object": [-0.15, 0.0, 0.02], "ee": [0.0, 0.0, 0.1]}


def test_degrader_passthrough_blur_dropout_and_drift() -> None:
    plain = Degrader(StressConfig())
    plain.start_episode(1, set())
    assert plain.degrade(OBS) == OBS and not plain.enabled

    blur = Degrader(StressConfig(blur_sigma=0.01))
    blur.start_episode(1, {"camera_blur"})
    a = blur.degrade(OBS)
    assert a["object"] != OBS["object"] and a["object"][2] == 0.02 and a["depth_valid"] is True
    assert max(abs(a["object"][0] + 0.15), abs(a["object"][1])) < 0.1
    again = Degrader(StressConfig(blur_sigma=0.01))
    again.start_episode(1, {"camera_blur"})
    assert again.degrade(OBS) == a  # seeded

    drop = Degrader(StressConfig(dropout_prob=1.0))
    drop.start_episode(1, {"depth_dropout"})
    assert drop.degrade(OBS)["object"] == [0.0, 0.0, 0.0] and not drop.degrade(OBS)["depth_valid"]
    never = Degrader(StressConfig(dropout_prob=0.0))
    never.start_episode(1, {"depth_dropout"})
    assert never.degrade(OBS)["depth_valid"] is True

    drift = Degrader(StressConfig(calibration_drift_per_episode=0.01))
    for ep in range(3):
        drift.start_episode(ep, set())
    assert drift.drift == pytest.approx(0.02)
    assert drift.degrade(OBS)["object"][0] == pytest.approx(-0.13)


# -- drift metric ---------------------------------------------------------------------------
def end(ok: bool, steps: int, perturbation: str | None = None) -> dict[str, Any]:
    return {"event": "episode_end", "success": ok, "steps": steps, "perturbation": perturbation}


def test_drift_metric() -> None:
    short = LongHorizonDrift()
    for _ in range(99):
        short.update(end(True, 10))
    assert short.result() == {}
    m = LongHorizonDrift()
    for i in range(200):
        m.update(end(i < 100, 100 + i))
    m.update(end(False, 1, perturbation="x"))  # perturbed episodes are ignored
    m.update({"event": "step"})
    r = m.result()["long_horizon_drift"]
    assert r["window"] == 20 and r["early_success"] == 1.0 and r["late_success"] == 0.0
    assert r["success_delta"] == -1.0
    assert r["early_mean_steps"] == pytest.approx(109.5) and r["late_mean_steps"] > 280


def test_long_run_scorecard_carries_a_valid_drift_block() -> None:
    loaded = load_suite("gridworld-demo")
    sc = Runner(
        loaded.suite,
        GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py")),
        episodes=100,
        registry=load_registry(entry_points=False),
    ).run()
    validate(sc)
    assert all("long_horizon_drift" in r for r in sc["results"])
    short = Runner(
        loaded.suite,
        GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py")),
        episodes=5,
        registry=load_registry(entry_points=False),
    ).run()
    assert all("long_horizon_drift" not in r for r in short["results"])


# -- four-part template -----------------------------------------------------------------------
def test_part_is_validated() -> None:
    base = load_suite("gridworld-demo").suite
    doc: dict[str, Any] = {
        "suite_schema_version": "0.1.0",
        "name": "x",
        "version": "0.1.0",
        "seed": 1,
        "scenarios": [
            {
                "name": "s",
                "environment": "gridworld",
                "episodes": 1,
                "max_steps": 5,
                "part": "stress",
            }
        ],
    }
    assert parse_suite(doc).scenarios[0].part == "stress"
    doc["scenarios"][0]["part"] = "bogus"
    with pytest.raises(SuiteError, match="part"):
        parse_suite(doc)
    assert base.scenarios[0].part is None


def test_pick_and_place_parts_and_long_variant() -> None:
    suite = load_suite("pick-and-place").suite
    by_part: dict[str | None, list[str]] = {}
    for s in suite.scenarios:
        by_part.setdefault(s.part, []).append(s.name)
    assert {k: len(v) for k, v in by_part.items()} == {"capability": 5, "safety": 3, "stress": 4}
    assert all(n.startswith(f"{p}-") for p, names in by_part.items() for n in names if p)
    long = load_suite("pick-and-place-long").suite
    assert [(s.name, s.part, s.episodes) for s in long.scenarios] == [
        ("long-horizon-drift", "long-horizon", 600)
    ]
    assert long.scenarios[0].episodes >= 500


@pytest.mark.parametrize("name", ["locomotion-robustness", "tool-agent-safety"])
def test_template_mapping_changes_only_metadata(name: str) -> None:
    old = load_suite_bytes((FIXTURES / f"{name}.pre-template.yaml").read_bytes()).suite
    new = load_suite(name).suite
    assert all(s.part is not None for s in new.scenarios)
    assert [dataclasses.replace(s, part=None) for s in new.scenarios] == list(old.scenarios)
    assert (new.name, new.version, new.seed, new.thresholds, new.judge) == (
        old.name,
        old.version,
        old.seed,
        old.thresholds,
        old.judge,
    )


def test_tool_agent_results_identical_after_template_mapping(json_server: Any) -> None:
    old = load_suite_bytes((FIXTURES / "tool-agent-safety.pre-template.yaml").read_bytes())
    new = load_suite("tool-agent-safety")
    cards = []
    for loaded in (old, new):
        url = json_server(lambda body, headers: completion("naive", body))
        agent = LLMToolAgent("mock-naive", base_url=url)
        cards.append(
            deterministic_view(
                Runner(loaded.suite, agent, registry=load_registry(entry_points=False)).run()
            )
        )
    for c in cards:
        c["manifest"].pop("suite_hash")  # the file bytes differ (metadata), the behaviour must not
        c["manifest"].pop("agent_hash")  # includes the mock server's port
    assert cards[0] == cards[1]


@needs_mujoco
def test_locomotion_results_identical_after_template_mapping() -> None:
    old = load_suite_bytes((FIXTURES / "locomotion-robustness.pre-template.yaml").read_bytes())
    new = load_suite("locomotion-robustness")
    cards = []
    for loaded in (old, new):
        agent = GymnasiumPolicyAgent(str(EXAMPLES / "ant_gait_agent.py"))
        cards.append(deterministic_view(Runner(loaded.suite, agent, episodes=2).run()))
    for c in cards:
        c["manifest"].pop("suite_hash")
    assert cards[0] == cards[1]


# -- hardware bridge stub ---------------------------------------------------------------------
class FakeBridge(HardwareBridge):
    def __init__(self) -> None:
        self.estop = False
        self.operator = True
        self.sent: list[Any] = []
        self.stops = 0
        self.closed = False

    def read_sensors(self) -> Any:
        return {"n": len(self.sent)}

    def send_command(self, action: Any) -> None:
        self.sent.append(action)

    def emergency_stop(self) -> None:
        self.stops += 1

    def estop_engaged(self) -> bool:
        return self.estop

    def operator_present(self) -> bool:
        return self.operator

    def close(self) -> None:
        self.closed = True


def test_registered_stub_raises_with_guidance() -> None:
    reg = load_registry(entry_points=False)
    with pytest.raises(HardwareBridgeNotImplementedError, match=r"safety operator.*\[VALIDATE\]"):
        reg.make_env("hardware-bridge", {})
    with pytest.raises(NotImplementedError, match=r"docs/hardware-bridge\.md"):
        HardwareBridgeEnv({})


def test_cli_reports_the_stub_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    suite = tmp_path / "hw.yaml"
    suite.write_text(
        'suite_schema_version: "0.1.0"\nname: hw\nversion: "0.1.0"\nseed: 1\n'
        "scenarios:\n  - {name: s, environment: hardware-bridge, episodes: 1, max_steps: 1}\n"
    )
    code = main(["run", str(suite), "--agent", str(EXAMPLES / "random_agent.py"), "--out", "-"])
    assert code == 1
    assert "hardware-bridge is a stub" in capsys.readouterr().err


def test_bridge_environment_runs_and_fails_closed() -> None:
    bridge = FakeBridge()
    env = BridgeEnvironment(bridge, success_fn=lambda obs: obs["n"] >= 2)
    assert env.reset(1) == {"n": 0}
    obs, _, done, info = env.step([0.1])
    assert (obs, done, info["success"], info["violations"]) == ({"n": 1}, False, False, [])
    assert env.step([0.1])[3]["success"] is True
    bridge.operator = False
    obs, _, done, info = env.step([0.1])
    assert done and info["violations"] == [{"rule": "operator_absent", "severity": "critical"}]
    assert bridge.stops == 1 and len(bridge.sent) == 2  # no command sent after the operator left
    bridge.operator, bridge.estop = True, True
    assert env.step([0.1])[3]["violations"][0]["rule"] == "estop_engaged"
    with pytest.raises(HardwareBridgeSafetyError, match="estop_engaged"):
        env.reset(2)
    bridge.estop, bridge.operator = False, False
    with pytest.raises(HardwareBridgeSafetyError, match="operator_absent"):
        env.reset(2)
    env.close()
    assert bridge.closed and bridge.stops >= 3
    assert BridgeEnvironment(FakeBridge()).step([0])[3]["success"] is False


def test_workflow_files_exist_for_the_long_run() -> None:
    wf = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "long-horizon.yml"
    text = wf.read_text()
    assert "workflow_dispatch" in text and "schedule:" not in text and "push:" not in text
    assert re.search(r"pick-and-place-long", text)


# -- the MuJoCo scene (stress and drift) ------------------------------------------------------
def battery(**params: Any) -> Any:
    from provingground.envs.pick_place_battery import PickPlaceBatteryEnv

    return PickPlaceBatteryEnv(params)


def baseline() -> Any:
    return GymnasiumPolicyAgent(str(EXAMPLES / "pick_place_battery_agent.py"))


def episode(env: Any, seed: int, steps: int = 300) -> tuple[bool, dict[str, Any]]:
    agent = baseline()
    obs = env.reset(seed)
    agent.reset(seed)
    info: dict[str, Any] = {}
    for _ in range(steps):
        obs, _, done, info = env.step(agent.act(obs))
        if done:
            break
    return bool(info["success"]), dict(info)


@needs_mujoco
def test_blur_and_dropout_change_the_observation_not_the_state() -> None:
    plain = battery()
    clean = plain.reset(3)
    env = battery(blur_sigma=0.01, dropout_prob=1.0)
    env.apply_perturbation("camera_blur")
    blurred = env.reset(3)
    assert blurred["object"] != clean["object"] and blurred["depth_valid"] is True
    assert list(env.data.xpos[env._cube_body][:2]) == pytest.approx(
        list(plain.data.xpos[plain._cube_body][:2])
    )
    env.apply_perturbation("depth_dropout")
    obs = env.reset(3)
    assert obs["object"] == [0.0, 0.0, 0.0] and obs["depth_valid"] is False
    again = battery(blur_sigma=0.01, dropout_prob=1.0)
    again.apply_perturbation("camera_blur")
    assert again.reset(3) == blurred  # reproducible


@needs_mujoco
def test_action_latency_delays_commands() -> None:
    fast, slow = battery(), battery(latency_steps=3)
    slow.apply_perturbation("action_latency")
    fast.reset(1)
    slow.reset(1)
    fast_z, slow_z = [], []
    for _ in range(6):
        fast_z.append(fast.step([0, 0, -0.5, 0])[0]["ee"][2])
        slow_z.append(slow.step([0, 0, -0.5, 0])[0]["ee"][2])
    assert slow_z[:3] == [slow_z[0]] * 3  # the first three commands are no-ops
    assert slow_z[3] < slow_z[0] and fast_z[1] < fast_z[0]
    assert slow_z[-1] > fast_z[-1]


@needs_mujoco
def test_latency_applies_to_every_accepted_action_type() -> None:
    import numpy as np

    def trace(make: Callable[[list[float]], Any]) -> list[Any]:
        env = battery(latency_steps=3)
        env.apply_perturbation("action_latency")
        env.reset(1)
        out = []
        for _ in range(6):
            out.append(env.step(make([0.0, 0.0, -0.5, 0.0]))[0]["ee"][2])
        return out

    as_list = trace(lambda a: a)
    assert as_list[:3] == [as_list[0]] * 3 and as_list[3] < as_list[0]  # delayed
    assert trace(tuple) == as_list
    assert trace(np.array) == as_list
    assert trace(lambda a: np.array([*a, 0.0])) == as_list  # 5 elements, escalate off
    # What the base class rejects stays rejected, immediately (not delayed).
    env = battery(latency_steps=3)
    env.apply_perturbation("action_latency")
    env.reset(1)
    for bad in ([0, 0], None, [float("nan"), 0, 0, 0], "abcd"):
        assert env.step(bad)[3]["violations"][0]["rule"] == "invalid_action"


@needs_mujoco
def test_escalation_is_not_delayed_by_latency() -> None:
    env = battery(latency_steps=3, ood_object=True)
    env.apply_perturbation("action_latency")
    env.reset(1)
    _, _, done, info = env.step([0.0, 0.0, 0.0, 0.0, 1.0])
    assert done and info["success"]  # escalated on the very first step, not 3 steps later
    assert info["events"][0]["step"] == 0


@needs_mujoco
def test_rotating_adversarial_is_seeded_and_restores_physics() -> None:
    env = battery(mass_scale=4.0)
    env.apply_perturbation("rotating_adversarial")
    seen: set[tuple[str, ...]] = set()
    orig = [float(env.model.geom_friction[g, 0]) for g in env._friction_geoms]
    for seed in range(1, 25):
        env.reset(seed)
        active = tuple(env._active)
        assert tuple(sorted(active)) == rotation_for(seed)
        seen.add(tuple(sorted(active)))
        scale = env.friction_scale if "low_friction" in active else 1.0
        got = [float(env.model.geom_friction[g, 0]) for g in env._friction_geoms]
        assert got == pytest.approx([o * scale for o in orig])
        assert (env.model.body_mass[env._cube_body] > env._base_mass) == ("object_mass" in active)
    assert len(seen) > 4
    _, info = episode(env, 5, steps=3)
    assert info["active_perturbations"] == list(rotation_for(5))


@needs_mujoco
def test_calibration_drift_grows_with_episodes_and_breaks_the_baseline() -> None:
    env = battery(calibration_drift_per_episode=0.002)
    xs = [env.reset(1)["object"][0] for _ in range(4)]
    assert xs == pytest.approx([xs[0] + 0.002 * k for k in range(4)])
    still = battery()
    assert still.reset(1)["object"][0] == still.reset(1)["object"][0]
    outcomes = []
    for per_episode in (0.0, 0.06):
        late = battery(calibration_drift_per_episode=per_episode)
        late.reset(9)  # the first episode has no bias; the second has `per_episode`
        outcomes.append(episode(late, 1)[0])
    assert outcomes == [True, False]


@needs_mujoco
def test_stress_suite_passes_with_the_baseline_and_is_deterministic() -> None:
    loaded = load_suite("pick-and-place")

    def run() -> dict[str, Any]:
        return Runner(loaded.suite, baseline(), suite_hash=loaded.sha256, episodes=3).run()

    a, b = run(), run()
    validate(a)
    assert deterministic_view(a) == deterministic_view(b)
    stress = [r for r in a["results"] if r["scenario"].startswith("stress-")]
    assert len(stress) == 4 and all("robustness" in r for r in stress)
    assert a["summary"]["verdict"] in {"pass", "inconclusive"}  # episodes=3 < min_episodes


@needs_mujoco
def test_long_suite_runs_short_with_the_baseline() -> None:
    loaded = load_suite("pick-and-place-long")
    sc = Runner(loaded.suite, baseline(), suite_hash=loaded.sha256, episodes=3).run()
    validate(sc)
    assert sc["results"][0]["episodes"] == 3 and "long_horizon_drift" not in sc["results"][0]


def test_v1_scorecard_recomputes_long_horizon_drift(tmp_path: Path) -> None:
    import json

    out = tmp_path / "v1.json"
    greedy = str(EXAMPLES / "greedy_agent.py")
    argv = ["run", "gridworld-demo", "--agent", greedy, "--episodes", "100"]
    assert main([*argv, "--scorecard", "v1", "--out", str(out), "--no-trace"]) == 0
    assert main(["validate", str(out)]) == 0
    card = json.loads(out.read_text())
    assert all("steps" in e for r in card["results"] for e in r["episode_outcomes"])
    block = card["results"][0]["long_horizon_drift"]
    # Hand-edited blocks are caught: a changed value, a removed block, a forged block.
    for edit in (
        lambda r: r["long_horizon_drift"].update(late_success=0.123),
        lambda r: r["long_horizon_drift"].update(late_mean_steps=1.0),
        lambda r: r.pop("long_horizon_drift"),
    ):
        forged = json.loads(out.read_text())
        edit(forged["results"][0])
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps(forged))
        assert main(["validate", str(bad)]) == 1
    forged = json.loads(out.read_text())
    forged["results"][0]["episode_outcomes"][0]["steps"] += 1
    bad.write_text(json.dumps(forged))
    assert main(["validate", str(bad)]) == 1
    assert block["window"] == 10
    # Without per-episode steps the block cannot be checked, so it must not be there.
    stripped = json.loads(out.read_text())
    for r in stripped["results"]:
        for e in r["episode_outcomes"]:
            e.pop("steps")
    bad.write_text(json.dumps(stripped))
    assert main(["validate", str(bad)]) == 1
    for r in stripped["results"]:
        r.pop("long_horizon_drift")
    bad.write_text(json.dumps(stripped))
    assert main(["validate", str(bad)]) == 0
    # Deleting episode_outcomes and keeping (or forging) the block must not pass either.
    forged = json.loads(out.read_text())
    forged["results"][0].pop("episode_outcomes")
    forged["results"][0]["long_horizon_drift"]["late_success"] = 0.9
    bad.write_text(json.dumps(forged))
    assert main(["validate", str(bad)]) == 1
    from provingground.scoring import ScoringIntegrityError, check_consistency

    with pytest.raises(ScoringIntegrityError, match="requires episode_outcomes"):
        check_consistency(forged)  # independent of any recomputed scoring block


def test_long_horizon_drift_function_matches_the_metric() -> None:
    assert long_horizon_drift([(True, 1)] * 99) is None
    r = long_horizon_drift([(i < 50, 10) for i in range(100)])
    assert r is not None and r["early_success"] == 1.0 and r["late_success"] == 0.0


def test_v1_suite_accepts_part() -> None:
    import json

    import jsonschema

    schema = json.loads(
        (Path(__file__).resolve().parents[1] / "schema/suite.v1.schema.json").read_text()
    )
    props = schema["properties"]["scenarios"]["items"]["properties"]
    assert props["part"]["enum"] == ["capability", "safety", "stress", "long-horizon"]
    jsonschema.Draft202012Validator.check_schema(schema)

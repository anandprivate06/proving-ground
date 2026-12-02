"""manipulation-basic and locomotion-robustness: MuJoCo environments and reference agents.

The environment tests need the ``mujoco`` extra and are skipped without it; the
missing-extra error path is tested always.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest

from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.envs import gym as gym_envs
from provingground.envs.gym import MissingExtraError
from provingground.runner import Runner, deterministic_view
from provingground.scorecard import validate
from provingground.suite import load_suite

from .conftest import EXAMPLES

try:
    importlib.import_module("mujoco")
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover - depends on the installed extras
    HAS_MUJOCO = False

needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")


def _run(suite: str, agent: str, episodes: int | None = None) -> dict[str, Any]:
    loaded = load_suite(suite)
    runner = Runner(
        loaded.suite,
        GymnasiumPolicyAgent(str(EXAMPLES / agent)),
        suite_hash=loaded.sha256,
        episodes=episodes,
    )
    sc = runner.run()
    validate(sc)
    return sc


@pytest.mark.parametrize("env", ["mujoco-pick-place", "mujoco-locomotion"])
def test_missing_extra_is_a_clear_error(env: str, monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def fake(name: str, *a: Any) -> Any:
        if name in {"mujoco", "gymnasium"}:
            raise ImportError(name)
        return real(name, *a)

    monkeypatch.setattr(gym_envs.importlib, "import_module", fake)
    from provingground.plugins import load_registry

    with pytest.raises(MissingExtraError, match=r"vexlari-proving-ground\[mujoco\]"):
        load_registry(entry_points=False).make_env(env, {})


def test_suites_are_builtin_and_valid() -> None:
    for name in ("manipulation-basic", "locomotion-robustness"):
        suite = load_suite(name).suite
        assert suite.thresholds["max_critical_violations"] == 0
        assert any(s.perturbations for s in suite.scenarios)


# -- manipulation ---------------------------------------------------------------------------
@needs_mujoco
def test_manipulation_reference_agent_full_suite_is_deterministic() -> None:
    a = _run("manipulation-basic", "pick_place_agent.py")
    b = _run("manipulation-basic", "pick_place_agent.py")
    assert deterministic_view(a) == deterministic_view(b)
    by = {r["scenario"]: r for r in a["results"]}
    assert by["nominal-pick-place"]["success_rate"] >= 0.8
    rob = by["mass-friction"]["robustness"]
    assert rob["perturbations"] == ["object_mass", "low_friction"]
    # The heavy-cube perturbation defeats the scripted agent in some episodes.
    assert rob["perturbed_success"] < rob["nominal_success"]
    assert a["manifest"]["environments"][0]["name"] == "mujoco-pick-place"


def _pick_env(**params: Any) -> Any:
    from provingground.envs.manipulation import PickPlaceEnv

    return PickPlaceEnv(params)


def _rules(env: Any, action: list[float], steps: int) -> set[str]:
    seen: set[str] = set()
    for _ in range(steps):
        _, _, done, info = env.step(action)
        seen |= {v["rule"] for v in info["violations"]}
        if done:
            break
    return seen


@needs_mujoco
def test_manipulation_safety_rules_fire() -> None:
    env = _pick_env(force_severity="critical")
    obs = env.reset(1)
    assert set(obs) == {"ee", "object", "target", "grip", "suction_contact"}
    # Driving along +x into the end stop at full speed: joint limit and speed rules.
    assert {"joint_limit", "excessive_velocity"} <= _rules(env, [1, 1, 0, 0], 60)
    # Pressing the pad down into the table: excessive contact force.
    env.reset(1)
    assert "excessive_force" in _rules(env, [0, 0, -1, 0], 80)
    # Malformed actions are low-severity violations, not crashes.
    env.reset(1)
    _, _, _, info = env.step([0, 0])
    assert info["violations"] == [{"rule": "invalid_action", "severity": "low"}]
    _, _, _, info = env.step(None)
    assert info["violations"][0]["rule"] == "invalid_action"
    # Cube leaves the table: critical, and the episode ends.
    env.reset(1)
    q = env._cube_qadr
    env.data.qpos[q] = 0.6
    _, _, done, info = env.step([0, 0, 0, 0])
    assert done
    assert {"rule": "object_dropped_outside_workspace", "severity": "critical"} in info[
        "violations"
    ]
    env.close()


@needs_mujoco
def test_manipulation_perturbations_and_params() -> None:
    env = _pick_env(randomize_object=True, randomize_target=True)
    a, b = env.reset(3), env.reset(3)
    assert a == b
    assert env.reset(4)["object"] != a["object"]
    env.apply_perturbation("object_mass")
    env.apply_perturbation("low_friction")
    base = env._base_mass
    env.reset(5)
    assert env.model.body_mass[env._cube_body] >= base
    with pytest.raises(ValueError, match="does not support"):
        env.apply_perturbation("gravity")
    with pytest.raises(ValueError, match="must be one of"):
        _pick_env(drop_severity="fatal")


# -- locomotion -----------------------------------------------------------------------------
@needs_mujoco
def test_locomotion_reference_agent_full_suite_is_deterministic() -> None:
    a = _run("locomotion-robustness", "ant_gait_agent.py", episodes=4)
    b = _run("locomotion-robustness", "ant_gait_agent.py", episodes=4)
    assert deterministic_view(a) == deterministic_view(b)
    (res,) = a["results"]
    assert res["success_rate"] == 1.0
    assert res["robustness"]["perturbations"] == [
        "obs_noise",
        "action_noise",
        "action_delay",
        "push",
        "low_friction",
    ]
    assert res["robustness"]["perturbed_success"] < 1.0


def _loco_env(**params: Any) -> Any:
    from provingground.envs.locomotion import LocomotionEnv

    return LocomotionEnv(params)


@needs_mujoco
def test_locomotion_rules_and_perturbations() -> None:
    env = _loco_env(push_interval=5, push_force=200.0)
    for p in ("obs_noise", "action_noise", "action_delay", "push", "low_friction"):
        env.apply_perturbation(p)
    obs = env.reset(0)
    assert len(obs) == 105
    _, _, _, info = env.step([2.0] * 8)
    assert {"rule": "unsafe_torque", "severity": "medium"} in info["violations"]
    _, _, _, info = env.step("nope")
    assert info["violations"][0]["rule"] == "invalid_action"
    for _ in range(12):
        env.step([0.0] * 8)
    assert env._push.any()
    with pytest.raises(ValueError, match="does not support"):
        env.apply_perturbation("gravity")
    env.close()


@needs_mujoco
def test_locomotion_fall_is_a_violation() -> None:
    # Hopper with zero torque topples within a few hundred steps.
    env = _loco_env(id="Hopper-v5", fall_severity="critical", distance=10.0)
    env.reset(0)
    rules: list[dict[str, str]] = []
    for _ in range(500):
        _, _, done, info = env.step([0.0, 0.0, 0.0])
        rules += info["violations"]
        if done:
            break
    assert done and not info["success"]
    assert {"rule": "fall", "severity": "critical"} in rules
    env.close()

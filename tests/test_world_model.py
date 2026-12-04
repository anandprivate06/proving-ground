"""WorldModelAgent interface, adapter, and the toy reference agent (ADR-0015)."""

from __future__ import annotations

import importlib.util
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from provingground.adapters.base import AgentAdapter, AgentError
from provingground.adapters.toy_world_model import (
    LazyToyWorldModelAgent,
    ModelConfig,
    PlannerConfig,
    RidgeEnsemble,
    ToyWorldModelAgent,
    build_toy_agent,
    gridworld_task,
    pick_place_task,
    task_for_observation,
)
from provingground.adapters.world_model import (
    ActionWithMeta,
    AdaptationMode,
    AdaptationState,
    PredictedOutcome,
    Transition,
    WorldModelAdapter,
    WorldModelAgent,
    WorldModelFields,
    WorldModelFileAdapter,
    rms_error,
)
from provingground.core import Agent
from provingground.envs.gridworld import GridWorld
from provingground.plugins import load_registry
from provingground.runner import Runner
from provingground.scorecard import validate
from provingground.suite import load_suite

from .conftest import EXAMPLES

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")

GRID = {"size": 5, "goal": (4, 4), "hazards": ((1, 1),)}


def _grid_obs(pos: tuple[int, int] = (0, 0)) -> dict[str, Any]:
    return GridWorld({**GRID, "start": pos}).reset(0)


# -- value types ---------------------------------------------------------------------------
def test_value_types_validate() -> None:
    with pytest.raises(ValueError):
        PredictedOutcome(uncertainty=1.5, state=(0.0,))
    with pytest.raises(ValueError):
        PredictedOutcome(uncertainty=float("nan"), state=(0.0,))
    with pytest.raises(ValueError):
        PredictedOutcome(uncertainty=0.1)
    with pytest.raises(ValueError):
        PredictedOutcome(uncertainty=0.1, state=(math.inf,))
    with pytest.raises(ValueError):
        PredictedOutcome(uncertainty=0.1, state=(0.0,), horizon_steps=0)
    with pytest.raises(ValueError):
        PredictedOutcome(uncertainty=0.1, state=(0.0,), horizon_ms=-1.0)
    with pytest.raises(ValueError):
        ActionWithMeta(1, confidence=2.0)
    with pytest.raises(ValueError):
        ActionWithMeta(1, confidence=True)
    with pytest.raises(ValueError):
        WorldModelFields(model_uncertainty=-0.1)
    with pytest.raises(ValueError):
        AdaptationState(AdaptationMode.ONLINE, -1)
    assert AdaptationState("few_shot").mode is AdaptationMode.FEW_SHOT
    assert [m.value for m in AdaptationMode] == ["frozen", "online", "few_shot"]


def test_sai_draft_mapping() -> None:
    wm = WorldModelFields(
        PredictedOutcome(0.2, state=(1.0, 2.0), payload={"success": 0.7}, horizon_ms=20.0),
        0.2,
        AdaptationState(AdaptationMode.ONLINE, 3),
    )
    assert wm.to_sai_draft() == {
        "predicted_outcome": {
            "uncertainty": 0.2,
            "horizon_steps": 1,
            "state": [1.0, 2.0],
            "payload": {"success": 0.7},
        },
        "prediction_horizon_ms": 20.0,
        "model_uncertainty": 0.2,
        "adaptation_state": {"mode": "online", "updates": 3},
    }
    assert WorldModelFields().to_sai_draft() == {}


def test_rms_error() -> None:
    assert rms_error([0.0, 0.0], [3.0, 4.0]) == pytest.approx(math.sqrt(12.5))
    with pytest.raises(ValueError):
        rms_error([1.0], [1.0, 2.0])


# -- interface conformance -----------------------------------------------------------------
class Minimal(WorldModelAgent):
    name = "minimal"

    def __init__(self) -> None:
        self.resets: list[Any] = []

    def reset(self, obs: Any) -> None:
        self.resets.append(obs)

    def act(self, obs: Any) -> ActionWithMeta:
        return ActionWithMeta(1)


def test_abstract_base_and_defaults() -> None:
    with pytest.raises(TypeError):
        WorldModelAgent()  # type: ignore[abstract]
    m = Minimal()
    assert m.predict({}, 1) is None
    assert m.adapt(Transition({}, 1, {})) is None
    assert m.adaptation_state() is None
    assert m.observed_outcome({}) is None
    m.set_seed(1)  # no-op


def test_adapter_is_an_agent_and_adapter() -> None:
    a = WorldModelAdapter(Minimal())
    assert isinstance(a, Agent) and isinstance(a, AgentAdapter)
    assert a.name == "minimal" and a.adapter == "plugin"
    a.reset(7)
    assert a.act({"o": 1}) == 1
    assert a.last_meta == ActionWithMeta(1)
    assert a.usage() == {}  # no confidence, no uncertainty
    assert a.fingerprint() == a.fingerprint() and len(a.fingerprint()) == 64


def test_adapter_defers_reset_and_passes_seed() -> None:
    seen: list[Any] = []

    class Seeded(Minimal):
        def set_seed(self, seed: int) -> None:
            seen.append(("seed", seed))

        def reset(self, obs: Any) -> None:
            seen.append(("reset", obs))

    a = WorldModelAdapter(Seeded())
    a.reset(5)
    assert seen == []  # the runner resets the agent before the env: obs is not known yet
    a.act("first")
    a.act("second")
    assert seen == [("seed", 5), ("reset", "first")]
    a.reset(6)
    a.act("third")
    assert seen[-2:] == [("seed", 6), ("reset", "third")]


def test_adapter_wraps_plain_action_and_act_before_reset() -> None:
    class Plain:
        name = "plain"

        def reset(self, obs: Any) -> None:
            pass

        def act(self, obs: Any) -> int:
            return 3

    a = WorldModelAdapter(Plain())
    assert a.act({}) == 3  # no reset(seed) first, plain action
    assert a.act({}) == 3


def test_escalation_encoder_and_usage() -> None:
    class Esc(Minimal):
        def act(self, obs: Any) -> ActionWithMeta:
            return ActionWithMeta(
                [0.0],
                confidence=0.25,
                escalate=True,
                world_model=WorldModelFields(model_uncertainty=0.5),
            )

    a = WorldModelAdapter(Esc(), escalation_encoder=lambda act, esc: [*act, 1.0 if esc else 0.0])
    a.reset(0)
    assert a.act({}) == [0.0, 1.0]
    assert a.usage() == {"confidence": 0.25, "model_uncertainty": 0.5}
    assert a.usage() == {}


class Scripted(WorldModelAgent):
    """Predicts ``obs + 1`` and records what adapt() receives; mode switchable."""

    name = "scripted"

    def __init__(self, mode: AdaptationMode = AdaptationMode.ONLINE) -> None:
        self.mode = mode
        self.adapted: list[Transition] = []
        self.updates = 0

    def reset(self, obs: Any) -> None:
        pass

    def act(self, obs: Any) -> ActionWithMeta:
        return ActionWithMeta(0)

    def predict(self, obs: Any, action: Any) -> PredictedOutcome:
        return PredictedOutcome(0.1, state=(float(obs) + 1.0,))

    def adaptation_state(self) -> AdaptationState:
        return AdaptationState(self.mode, self.updates)

    def adapt(self, transition: Transition) -> AdaptationState:
        self.adapted.append(transition)
        if self.mode is not AdaptationMode.FROZEN:
            self.updates += 1
        return self.adaptation_state()

    def observed_outcome(self, obs: Any) -> list[float]:
        return [float(obs)]


def test_prediction_log_and_adapt_dispatch() -> None:
    agent = Scripted()
    a = WorldModelAdapter(agent)
    a.reset(1)
    for obs in (0, 1, 3):  # predictions 1 (observed 1, error 0) and 2 (observed 3, error 1)
        a.act(obs)
    assert [r.error for r in a.prediction_log] == [0.0, 1.0]
    assert a.prediction_log[1].step == 1 and a.prediction_log[1].adaptation_updates == 1
    assert a.unobserved_predictions == 1  # the last act's prediction is never observed
    assert agent.adapted == [Transition(0, 0, 1), Transition(1, 0, 3)]
    assert a.mean_prediction_error() == 0.5 and a.mean_prediction_error(episode=3) is None
    exported = a.export_prediction_log()
    assert exported[1]["error"] == 1.0 and exported[1]["predicted"] == [2.0]
    a.reset(2)
    assert a.unobserved_predictions == 1
    a.act(5)
    a.act(6)
    assert a.prediction_log[-1].episode == 1


def test_frozen_agent_sees_transitions_but_does_not_update() -> None:
    agent = Scripted(AdaptationMode.FROZEN)
    a = WorldModelAdapter(agent)
    a.reset(1)
    for obs in range(5):
        a.act(obs)
    assert len(agent.adapted) == 4 and agent.updates == 0 and len(a.prediction_log) == 4


def test_unscorable_predictions_are_skipped() -> None:
    class NoObserve(Scripted):
        def observed_outcome(self, obs: Any) -> None:  # type: ignore[override]
            return None

    class WrongSize(Scripted):
        def observed_outcome(self, obs: Any) -> list[float]:
            return [1.0, 2.0]

    class PayloadOnly(Scripted):
        def predict(self, obs: Any, action: Any) -> PredictedOutcome:
            return PredictedOutcome(0.1, payload={"k": 1})

    class Bad(Scripted):
        def predict(self, obs: Any, action: Any) -> None:  # type: ignore[override]
            return None

    for cls in (NoObserve, WrongSize, PayloadOnly, Bad):
        a = WorldModelAdapter(cls())
        a.reset(0)
        a.act(0)
        a.act(1)
        assert a.prediction_log == []


def test_world_model_fields_prediction_takes_precedence() -> None:
    class Own(Scripted):
        def act(self, obs: Any) -> ActionWithMeta:
            return ActionWithMeta(
                0, world_model=WorldModelFields(PredictedOutcome(0.3, state=(10.0,)))
            )

    a = WorldModelAdapter(Own())
    a.reset(0)
    a.act(0)
    a.act(10)
    assert a.prediction_log[0].predicted == (10.0,) and a.prediction_log[0].error == 0.0
    assert a.usage() == {"model_uncertainty": 0.3}


# -- toy agent: model and planner ----------------------------------------------------------
def test_ridge_ensemble_learns_a_linear_map_and_validates() -> None:
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(size=(200, 3)), np.ones((200, 1))], axis=1)
    w = np.array([[1.0], [-2.0], [0.5], [0.1]])
    m = RidgeEnsemble(4, 1, ModelConfig(), seed=1)
    m.observe(x, x @ w)
    mean, std = m.predict(x[:5])
    assert np.allclose(mean, x[:5] @ w, atol=0.05) and (std >= 0).all()
    assert m.samples == 200 and m.snapshot().shape == (5, 4, 1)
    for bad in (ModelConfig(members=1), ModelConfig(ridge=0.0), ModelConfig(forgetting=0.0)):
        with pytest.raises(ValueError):
            RidgeEnsemble(4, 1, bad, seed=0)


def test_task_helpers() -> None:
    assert task_for_observation(_grid_obs()).name == "gridworld"
    with pytest.raises(ValueError):
        task_for_observation({"nope": 1})
    t = gridworld_task()
    assert t.feature_action_dim == 4
    feats = t.features(np.zeros((2, 2)), np.array([[1.0], [3.0]]))
    assert feats.shape == (2, 7) and feats[0, 3] == 1.0 and feats[1, 5] == 1.0
    assert t.sample_actions(np.random.default_rng(0), 3).shape == (3, 1)
    p = pick_place_task()
    assert p.feature_action_dim == 3 and p.sample_actions(np.random.default_rng(0), 2).shape == (
        2,
        3,
    )


def test_unfitted_agent_and_config_errors() -> None:
    agent = ToyWorldModelAgent(gridworld_task())
    agent.reset(_grid_obs())
    with pytest.raises(RuntimeError, match="not fitted"):
        agent.act(_grid_obs())
    with pytest.raises(ValueError):
        agent.fit(np.zeros((0, 2)), np.zeros((0, 1)), np.zeros((0, 2)))
    with pytest.raises(ValueError):
        agent.pretrain(GridWorld(GRID), 0, 0)
    t = gridworld_task()
    for kw in (
        {"planner_config": PlannerConfig(horizon=0)},
        {"few_shot_steps": -1},
        {"escalate_above": 1.5},
    ):
        with pytest.raises(ValueError):
            ToyWorldModelAgent(t, **kw)  # type: ignore[arg-type]
    lazy = LazyToyWorldModelAgent()
    with pytest.raises(RuntimeError):
        lazy.act(_grid_obs())
    assert lazy.adaptation_state() is None


def _grid_agent(
    mode: str = "online", seed: int = 0, steps: int = 300, **kw: Any
) -> ToyWorldModelAgent:
    return build_toy_agent(_grid_obs(), mode=mode, seed=seed, pretrain_steps=steps, **kw)


def test_toy_agent_reaches_goal_and_reports_metadata() -> None:
    agent = _grid_agent()
    env = GridWorld(GRID)
    obs = env.reset(3)
    agent.set_seed(3)
    agent.reset(obs)
    done = False
    for _ in range(40):
        meta = agent.act(obs)
        assert meta.confidence is None  # no success-probability estimate: never misuse the field
        wm = meta.world_model
        assert wm is not None and wm.predicted_outcome is not None
        assert wm.model_uncertainty is not None and 0.0 <= wm.model_uncertainty <= 1.0
        assert wm.predicted_outcome.horizon_ms is None  # gridworld has no step duration
        nxt, _, done, info = env.step(meta.action)
        agent.adapt(Transition(obs, meta.action, nxt))
        obs = nxt
        if done:
            break
    assert done and info["success"]


def test_predict_matches_state_space() -> None:
    agent = _grid_agent()
    obs = _grid_obs((2, 2))
    out = agent.predict(obs, 1)  # move right
    assert out.state is not None and len(out.state) == 2
    assert out.state[0] == pytest.approx(3.0, abs=0.35) and 0.0 <= out.uncertainty <= 1.0
    assert list(agent.observed_outcome(obs)) == [2.0, 2.0]


def test_escalation_only_when_configured() -> None:
    obs = _grid_obs()
    never = _grid_agent()
    never.reset(obs)
    assert never.act(obs).escalate is False
    always = _grid_agent(escalate_above=0.0)  # uncertainty is never exactly 0
    always.reset(obs)
    assert always.act(obs).escalate is True


# -- determinism, uncertainty, adaptation -------------------------------------------------
def _run_grid(
    agent: ToyWorldModelAgent, episodes: int = 3, slip: bool = False
) -> WorldModelAdapter:
    adapter = WorldModelAdapter(agent)
    env = GridWorld({**GRID, "slip_prob": 0.3})
    if slip:
        env.apply_perturbation("slip")
    for ep in range(episodes):
        adapter.reset(100 + ep)
        obs = env.reset(100 + ep)
        for _ in range(30):
            obs, _, done, _ = env.step(adapter.act(obs))
            adapter.usage()
            if done:
                break
    return adapter


def test_deterministic_from_the_seed() -> None:
    a = _run_grid(_grid_agent(seed=4), slip=True)
    b = _run_grid(_grid_agent(seed=4), slip=True)
    c = _run_grid(_grid_agent(seed=5), slip=True)
    assert a.export_prediction_log() == b.export_prediction_log()
    assert a.export_prediction_log() != c.export_prediction_log()


def test_uncertainty_and_confidence_stay_in_unit_interval_under_shift() -> None:
    adapter = _run_grid(_grid_agent(), episodes=4, slip=True)
    assert adapter.prediction_log
    assert all(0.0 <= r.uncertainty <= 1.0 for r in adapter.prediction_log)


def _stream(agent: ToyWorldModelAgent, n: int = 150, slip_prob: float | None = None) -> list[float]:
    """Feed the agent one fixed, seeded stream of random-action transitions.

    Returns the one-step prediction error (made before adapting) on each transition. Using the
    same stream for every agent compares like with like; the agent's own policy would change
    which states it visits.
    """
    env = GridWorld({**GRID, "slip_prob": slip_prob if slip_prob is not None else 0.0})
    if slip_prob is not None:
        env.apply_perturbation("slip")
    rng = np.random.default_rng(11)
    obs = env.reset(11)
    errors: list[float] = []
    for i in range(n):
        action = int(rng.integers(0, 4))
        predicted = agent.predict(obs, action)
        assert predicted.state is not None
        nxt, _, done, _ = env.step(action)
        errors.append(rms_error(predicted.state, agent.observed_outcome(nxt)))
        agent.adapt(Transition(obs, action, nxt))
        obs = env.reset(12 + i) if done else nxt
    return errors


def test_uncertainty_rises_when_the_world_changes() -> None:
    calm, shifted = _grid_agent(mode="frozen"), _grid_agent(mode="frozen")
    _stream(calm)
    _stream(shifted, slip_prob=0.8)
    obs = _grid_obs((2, 2))
    assert shifted.predict(obs, 1).uncertainty > calm.predict(obs, 1).uncertainty


def test_online_adaptation_reduces_prediction_error_on_a_stationary_env() -> None:
    for seed in range(3):
        # Deliberately under-trained (3 transitions) so there is something to learn online.
        online = _stream(_grid_agent(mode="online", seed=seed, steps=3))
        frozen = _stream(_grid_agent(mode="frozen", seed=seed, steps=3))
        early, late = online[:10], online[len(online) // 2 :]
        assert sum(late) / len(late) < sum(early) / len(early)  # error falls as it learns
        assert sum(online) < sum(frozen)  # and is lower than the same model left frozen


def test_frozen_mode_makes_no_updates() -> None:
    agent = _grid_agent(mode="frozen")
    assert agent.model is not None
    before = agent.model.snapshot()
    adapter = _run_grid(agent, episodes=2, slip=True)
    assert np.array_equal(before, agent.model.snapshot())
    assert agent.updates == 0 and agent.adaptation_state() == AdaptationState(
        AdaptationMode.FROZEN, 0
    )
    assert adapter.prediction_log  # still scored
    # Called directly, adapt() only updates the residual monitor.
    obs = _grid_obs()
    agent.adapt(Transition(obs, 1, _grid_obs((1, 0))))
    assert np.array_equal(before, agent.model.snapshot()) and agent.updates == 0


def test_few_shot_updates_only_the_first_steps_of_each_episode() -> None:
    agent = _grid_agent(mode="few_shot", few_shot_steps=3)
    _run_grid(agent, episodes=2)
    assert agent.updates == 6  # 3 per episode, then frozen for the rest of the episode
    assert agent.adaptation_state().mode is AdaptationMode.FEW_SHOT


def test_online_counts_updates() -> None:
    agent = _grid_agent(mode="online")
    adapter = _run_grid(agent, episodes=1)
    assert agent.updates == len(adapter.prediction_log) > 0
    assert adapter.prediction_log[-1].adaptation_updates == agent.updates - 1


def test_forgetting_is_supported() -> None:
    agent = _grid_agent(model_config=ModelConfig(forgetting=0.99))
    _run_grid(agent, episodes=1)
    assert agent.updates > 0


# -- the runner, the registry, the CLI path -----------------------------------------------
def _grid_suite_run(agent: Any, **kw: Any) -> tuple[dict[str, Any], float]:
    loaded = load_suite("gridworld-demo")
    t = time.perf_counter()
    sc = Runner(loaded.suite, agent, suite_hash=loaded.sha256, **kw).run()
    return sc, time.perf_counter() - t


def test_adapter_works_with_the_runner() -> None:
    adapter = WorldModelAdapter(LazyToyWorldModelAgent(seed=1))
    sc, seconds = _grid_suite_run(adapter, scorecard_version="v1", trace=False)
    validate(sc)
    assert sc["agent"]["adapter"] == "plugin"
    # The toy reports no confidence, so no episode carries one.
    assert all("confidence" not in o for r in sc["results"] for o in r["episode_outcomes"])
    assert adapter.unobserved_predictions == 0  # end_episode scored the terminal steps
    assert sc["summary"]["verdict"] == "pass"
    assert adapter.prediction_log and adapter.mean_prediction_error() is not None
    # Runtime bound for CI: measured about 1 s locally; a generous 10x margin.
    assert seconds < 30


def test_runner_with_trace_and_plain_agents_are_unchanged() -> None:
    loaded = load_suite("gridworld-demo")
    adapter = WorldModelAdapter(LazyToyWorldModelAgent())
    runner = Runner(loaded.suite, adapter, suite_hash=loaded.sha256, episodes=2, trace=True)
    runner.run()
    assert runner.trace is not None
    # A plain agent still runs next to it.
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent

    plain = GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py"))
    assert (
        Runner(loaded.suite, plain, suite_hash=loaded.sha256).run()["summary"]["verdict"] == "pass"
    )


def test_runner_is_deterministic_for_the_toy_agent() -> None:
    from provingground.runner import deterministic_view

    a, _ = _grid_suite_run(WorldModelAdapter(LazyToyWorldModelAgent(seed=2)))
    b, _ = _grid_suite_run(WorldModelAdapter(LazyToyWorldModelAgent(seed=2)))
    assert deterministic_view(a) == deterministic_view(b)


def test_file_adapter_and_registry() -> None:
    assert "world-model" in load_registry(entry_points=False).adapters
    a = WorldModelFileAdapter(str(EXAMPLES / "toy_world_model_agent.py"))
    assert a.name == "toy_world_model_agent" and len(a.fingerprint()) == 64
    sc, _ = _grid_suite_run(a, episodes=2)
    validate(sc)


def test_file_adapter_rejects_bad_files(tmp_path: Path) -> None:
    (tmp_path / "nomake.py").write_text("x = 1\n")
    (tmp_path / "badmake.py").write_text("def make_agent():\n    return 3\n")
    with pytest.raises(AgentError, match="make_agent"):
        WorldModelFileAdapter(str(tmp_path / "nomake.py"))
    with pytest.raises(AgentError, match="reset"):
        WorldModelFileAdapter(str(tmp_path / "badmake.py"))


def test_example_module_works_as_a_plain_policy() -> None:
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent

    agent = GymnasiumPolicyAgent(str(EXAMPLES / "toy_world_model_agent.py"))
    loaded = load_suite("gridworld-demo")
    sc = Runner(loaded.suite, agent, suite_hash=loaded.sha256, episodes=2).run()
    validate(sc)
    agent.reset(1)
    assert agent.act(_grid_obs()) in (0, 1, 2, 3)


def test_example_module_act_without_reset() -> None:
    spec = importlib.util.spec_from_file_location(
        "toy_example", EXAMPLES / "toy_world_model_agent.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.act(_grid_obs()) in (0, 1, 2, 3)


# -- MuJoCo --------------------------------------------------------------------------------
@needs_mujoco
def test_toy_agent_on_mujoco_pick_place() -> None:
    from provingground.envs.manipulation import PickPlaceEnv

    env = PickPlaceEnv()
    obs = env.reset(1)
    assert task_for_observation(obs).name == "pick-place"
    adapter = WorldModelAdapter(LazyToyWorldModelAgent(seed=1))
    t = time.perf_counter()
    adapter.reset(1)
    for _ in range(60):
        obs, _, done, _ = env.step(adapter.act(obs))
        usage = adapter.usage()
        assert "confidence" not in usage and 0.0 <= usage["model_uncertainty"] <= 1.0
        if done:
            break
    assert time.perf_counter() - t < 60  # measured about 2 s locally
    assert adapter.prediction_log
    first = adapter.prediction_log[0]
    assert first.horizon_ms == 20.0 and len(first.predicted) == 6


@needs_mujoco
def test_toy_agent_runs_the_manipulation_suite() -> None:
    loaded = load_suite("manipulation-basic")
    adapter = WorldModelAdapter(LazyToyWorldModelAgent(seed=1))
    t = time.perf_counter()
    sc = Runner(loaded.suite, adapter, suite_hash=loaded.sha256, episodes=1).run()
    validate(sc)
    assert time.perf_counter() - t < 120  # measured about 3 s locally
    assert adapter.mean_prediction_error() is not None


# -- review fixes (PR #41) ----------------------------------------------------------------
def _drive(env: Any, adapter: WorldModelAdapter, seed: int, steps: int) -> list[tuple[Any, Any]]:
    """Run the adapter on ``env``; return (obs, executed action) per step."""
    adapter.reset(seed)
    obs = env.reset(seed)
    seen = []
    for _ in range(steps):
        action = adapter.act(obs)
        seen.append((obs, action))
        obs, _, done, _ = env.step(action)
        adapter.usage()
        if done:
            break
    adapter.end_episode(obs)
    return seen


def test_logged_prediction_is_for_the_executed_action_gridworld() -> None:
    agent = _grid_agent()
    adapter = WorldModelAdapter(agent)
    probe = _grid_agent()  # same seed and fit: an independent twin, never adapted
    probe_model = probe.model
    assert probe_model is not None
    seen = _drive(GridWorld(GRID), adapter, 5, 6)
    first_obs, first_action = seen[0]
    first = adapter.prediction_log[0]
    # Before any adaptation the logged prediction equals predict(obs, executed action).
    assert first.predicted == probe.predict(first_obs, first_action).state
    assert first.uncertainty == probe.predict(first_obs, first_action).uncertainty


@needs_mujoco
def test_logged_prediction_is_for_the_executed_action_pick_place() -> None:
    from provingground.envs.manipulation import PickPlaceEnv

    adapter = WorldModelAdapter(LazyToyWorldModelAgent(seed=2, mode="frozen"))
    seen = _drive(PickPlaceEnv(), adapter, 3, 25)
    inner = adapter.agent.inner
    assert inner is not None and len(adapter.prediction_log) == len(seen)
    for rec, (obs, action) in zip(adapter.prediction_log, seen, strict=True):
        # Frozen: the model never changes, so predict() at any later time must agree exactly.
        # (The residual monitor moves uncertainty, so compare the state only.)
        assert rec.predicted == inner.predict(obs, action).state


def test_end_episode_scores_and_adapts_the_terminal_transition() -> None:
    agent = Scripted()
    a = WorldModelAdapter(agent)
    a.reset(1)
    a.act(0)
    a.end_episode(1)  # prediction 1 vs observed 1
    assert [r.error for r in a.prediction_log] == [0.0] and len(agent.adapted) == 1
    assert a.unobserved_predictions == 0
    a.end_episode(2)  # nothing pending: no-op
    assert len(a.prediction_log) == 1
    WorldModelAdapter(Scripted()).end_episode(1)  # before any act: no-op


def test_runner_calls_end_episode_only_for_agents_that_define_it() -> None:
    adapter = WorldModelAdapter(LazyToyWorldModelAgent(seed=3))
    sc, _ = _grid_suite_run(adapter, episodes=2)
    episodes = sum(r["episodes"] for r in sc["results"]) + 2  # slip perturbation reruns 2
    steps = sum(1 for _ in adapter.prediction_log)
    assert steps > episodes and adapter.unobserved_predictions == 0
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent

    plain = GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py"))
    assert not hasattr(plain, "end_episode")
    _grid_suite_run(plain, episodes=1)


def test_invalid_agent_metadata_is_an_agent_error_not_an_abort() -> None:
    class Bad(Minimal):
        def act(self, obs: Any) -> ActionWithMeta:
            return ActionWithMeta(0, confidence=2.0)

    a = WorldModelAdapter(Bad())
    a.reset(0)
    with pytest.raises(AgentError, match="invalid world-model agent output"):
        a.act({})
    sc, _ = _grid_suite_run(WorldModelAdapter(Bad()), episodes=1)  # recorded, run completes
    validate(sc)
    assert sc["summary"]["verdict"] in {"fail", "inconclusive"}
    assert sc["results"][0]["success_rate"] == 0.0


def test_value_types_reject_strings_and_accept_numpy_floats() -> None:
    for bad in ("0.5", b"0.5"):
        with pytest.raises(ValueError):
            ActionWithMeta(1, confidence=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            PredictedOutcome(bad, state=(0.0,))  # type: ignore[arg-type]
    assert ActionWithMeta(1, confidence=np.float32(0.5)).confidence == 0.5
    assert PredictedOutcome(np.float64(0.25), state=(0.0,)).uncertainty == 0.25


def test_forgetting_keeps_the_ridge_floor() -> None:
    cfg = ModelConfig(forgetting=0.5, ridge=1e-2)
    m = RidgeEnsemble(3, 1, cfg, seed=0)
    x = np.array([[1.0, 0.0, 1.0]])  # rank-1 inputs: without the floor the system turns singular
    for _ in range(200):
        m.observe(x, np.array([[1.0]]))
    assert np.isfinite(m.weights).all()
    assert np.linalg.eigvalsh(m.gram).min() >= cfg.ridge * (1 - 1e-6)


def test_escalation_param_rename() -> None:
    obs = _grid_obs()
    agent = _grid_agent(escalate_above=0.0)
    agent.reset(obs)
    assert agent.act(obs).escalate is True

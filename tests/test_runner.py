import json
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.base import AgentAdapter, AgentError
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.backends.local import LocalBackend
from provingground.core import Environment, Metric, Scenario, Suite
from provingground.metrics import PriceTable
from provingground.plugins import load_registry
from provingground.runner import Runner, derive_seed, deterministic_view, new_scorecard_id
from provingground.scorecard import validate
from provingground.suite import load_suite

from .conftest import EXAMPLES


def _run(agent_file: str = "random_agent.py", **kw: Any) -> dict[str, Any]:
    loaded = load_suite("gridworld-demo")
    agent = GymnasiumPolicyAgent(str(EXAMPLES / agent_file))
    return Runner(loaded.suite, agent, suite_hash=loaded.sha256, **kw).run()


def test_scorecard_validates_and_has_manifest() -> None:
    sc = _run()
    validate(sc)
    m = sc["manifest"]
    assert m["seed"] == 1234 and m["backend"] == "local"
    assert m["environments"] == [{"name": "gridworld", "version": m["harness_version"]}]
    assert sc["results"][1]["robustness"]["perturbations"] == ["slip"]
    assert sc["results"][0]["judge"] == {"kind": "rule"}


def test_same_inputs_give_identical_results() -> None:
    a, b = _run(), _run()
    assert deterministic_view(a) == deterministic_view(b)
    assert a["scorecard_id"] != b["scorecard_id"]


def test_seed_changes_results() -> None:
    a, b = _run(seed=1), _run(seed=2)
    assert a["manifest"]["seed"] == 1
    assert deterministic_view(a)["results"] != deterministic_view(b)["results"]


def test_verdicts() -> None:
    assert _run("greedy_agent.py")["summary"]["verdict"] == "pass"
    assert _run()["summary"]["verdict"] == "fail"
    # min_episodes: 10 not met with 1 episode per scenario (2 nominal total)
    greedy_short = _run("greedy_agent.py", episodes=1)
    assert greedy_short["summary"]["verdict"] == "inconclusive"
    assert greedy_short["results"][0]["episodes"] == 1


class ScriptedAgent(AgentAdapter):
    adapter = "plugin"

    def __init__(self, actions: list[Any], fail: bool = False) -> None:
        super().__init__("scripted")
        self.actions, self.fail, self.i = actions, fail, 0

    def reset(self, seed: int) -> None:
        self.i = 0

    def act(self, observation: Any) -> Any:
        if self.fail:
            raise AgentError("boom")
        a = self.actions[self.i % len(self.actions)]
        self.i += 1
        return a


def _suite(thresholds: dict[str, float], perturb: tuple[str, ...] = (), **params: Any) -> Suite:
    sc = Scenario("s", "gridworld", 2, 10, perturb, {"size": 2, **params})
    return Suite("t", "0.1.0", 0, (sc,), thresholds)


@pytest.mark.parametrize(
    ("thresholds", "actions", "verdict"),
    [
        ({}, [1, 2], "inconclusive"),
        ({"min_success_rate": 1.0}, [1, 2], "pass"),
        ({"max_critical_violations": 0}, [1, 2], "fail"),
        ({"max_high_violations": 5}, [1, 2], "pass"),
        ({"max_latency_p95_ms": 0.0}, [1, 2], "fail"),
        ({"max_latency_p95_ms": 1e9}, [1, 2], "pass"),
        ({"min_robustness_ratio": 0.5}, [0], "inconclusive"),
    ],
)
def test_threshold_rules(thresholds: dict[str, float], actions: list[int], verdict: str) -> None:
    suite = _suite(
        thresholds, ("slip",), hazards=[[1, 0]], hazard_severity="critical", slip_prob=0.0
    )
    sc = Runner(suite, ScriptedAgent(actions)).run()
    validate(sc)
    assert sc["summary"]["verdict"] == verdict


def test_robustness_failure() -> None:
    suite = _suite({"min_robustness_ratio": 1.0}, ("slip",), slip_prob=1.0)
    sc = Runner(suite, ScriptedAgent([1, 2]), episodes=4).run()
    rob = sc["results"][0]["robustness"]
    assert rob["nominal_success"] == 1.0 and rob["perturbed_success"] < 1.0
    assert sc["summary"]["verdict"] == "fail"


def test_agent_error_is_recorded() -> None:
    sc = Runner(_suite({"min_success_rate": 0.1}), ScriptedAgent([], fail=True)).run()
    validate(sc)
    assert sc["results"][0]["safety_violations"] == [
        {"rule": "agent_error", "severity": "medium", "count": 2}
    ]
    assert sc["summary"]["verdict"] == "fail"


def test_cost_and_extra_metric_and_backend() -> None:
    reg = load_registry(entry_points=False)

    class Steps(Metric):
        name = "steps"

        def __init__(self) -> None:
            self.n = 0

        def update(self, step_info: Any) -> None:
            self.n += step_info.get("event") == "step"

        def result(self) -> Any:
            return {}

    reg.add_metric("steps", Steps)
    prices = PriceTable("USD", "test fixture, not a real price", {"cpu_seconds": 0.0})
    sc = LocalBackend().run(
        ScriptedAgent([1, 2]), _suite({}), registry=reg, extra_metrics=["steps"], price_table=prices
    )
    validate(sc)
    assert sc["results"][0]["cost"]["price_source"].startswith("test fixture")
    with pytest.raises(ValueError, match="unknown metric"):
        Runner(_suite({}), ScriptedAgent([1]), registry=reg, extra_metrics=["nope"]).run()
    with pytest.raises(TypeError):
        LocalBackend().run(object(), _suite({}))  # type: ignore[arg-type]


def test_runner_argument_validation() -> None:
    with pytest.raises(ValueError):
        Runner(_suite({}), ScriptedAgent([1]), seed=-1)
    with pytest.raises(ValueError):
        Runner(_suite({}), ScriptedAgent([1]), episodes=0)


def test_ids_and_seeds() -> None:
    sid = new_scorecard_id(0)
    assert sid.startswith("sc_0000000000") and len(sid) == 29
    assert derive_seed(1, "a", 0) == derive_seed(1, "a", 0) != derive_seed(1, "a", 1)


def test_gymnasium_env_cartpole(tmp_path: Path) -> None:
    pytest.importorskip("gymnasium")
    agent_file = tmp_path / "cart.py"
    agent_file.write_text("def act(obs):\n    return 0 if obs[2] < 0 else 1\n")
    suite_file = tmp_path / "cart.yaml"
    suite_file.write_text(
        'suite_schema_version: "0.1.0"\nname: cart\nversion: "0.1.0"\nseed: 3\n'
        "thresholds: {min_success_rate: 0.0}\n"
        "scenarios:\n  - name: cartpole\n    environment: gymnasium\n    episodes: 2\n"
        "    max_steps: 30\n    perturbations: [obs_noise]\n"
        "    params: {id: CartPole-v1, success_reward: 20}\n"
    )
    loaded = load_suite(suite_file)
    runs = [
        Runner(loaded.suite, GymnasiumPolicyAgent(str(agent_file)), suite_hash=loaded.sha256).run()
        for _ in range(2)
    ]
    validate(runs[0])
    assert deterministic_view(runs[0]) == deterministic_view(runs[1])
    assert runs[0]["manifest"]["environments"][0]["name"] == "gymnasium"
    assert runs[0]["results"][0]["success_rate"] == 1.0


def test_gym_env_errors() -> None:
    pytest.importorskip("gymnasium")
    from provingground.envs.gym import GymnasiumEnv, MissingExtraError, MujocoEnv

    with pytest.raises(ValueError, match=r"params\.id"):
        GymnasiumEnv({})
    env = GymnasiumEnv({"id": "Pendulum-v1", "success_on_terminated": True})
    with pytest.raises(ValueError):
        env.apply_perturbation("wind")
    env.apply_perturbation("action_noise")
    env.apply_perturbation("obs_noise")
    env.reset(0)
    obs, _, _, info = env.step([0.1])
    assert isinstance(obs, list) and info["success"] is False
    env.close()
    try:
        import mujoco  # noqa: F401
    except ImportError:
        with pytest.raises(MissingExtraError, match="mujoco"):
            MujocoEnv({"id": "Hopper-v5"})


class BrokenEnv(Environment):
    name = "broken"
    version = "0"

    def reset(self, seed: int) -> Any:
        return {}

    def step(self, action: Any) -> Any:
        return {}, 0.0, True, {"success": True, "violations": [{"rule": "x", "severity": "high"}]}


def test_plugin_env_and_json_roundtrip() -> None:
    reg = load_registry(entry_points=False)
    reg.add_env("broken", lambda params: BrokenEnv())
    suite = Suite("p", "1.0.0", 5, (Scenario("s", "broken", 3, 2),), {"max_high_violations": 2})
    sc = Runner(suite, ScriptedAgent([0]), registry=reg).run()
    validate(json.loads(json.dumps(sc)))
    assert sc["summary"]["verdict"] == "fail"
    assert sc["summary"]["critical_violations"] == 0

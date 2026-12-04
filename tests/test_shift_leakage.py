"""The agent never learns its domain-shift level.

The harness knows each episode's level, perturbation ids and sampled parameters; none of it
may reach the agent. These tests check every channel the agent has (observations, reset
seeds, adapter payloads) by substring search over canonical JSON, compare the agent's inputs
with those of the same environment built directly (differential), and run adversarial agents
that try to infer the level from seeds or run order.
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.http_agent import HTTPAgent
from provingground.adapters.llm_tool_agent import LLMToolAgent
from provingground.jcs import canonicalize
from provingground.judges import RuleJudge
from provingground.plugins import Registry, load_registry
from provingground.runner import Runner, derive_seed
from provingground.shift import SHIFT_CONTEXT_KEY
from provingground.suite import builtin_suites, load_suite_bytes
from provingground.worker import ProcessAgent

from .conftest import EXAMPLES
from .shift_helpers import (
    LEAK_SUITE,
    NONCE,
    SpyAgent,
    episode_starts,
    greedy,
    leaked,
    run,
    suite,
)


class SpyJudge(RuleJudge):
    transcripts: list[Sequence[Mapping[str, Any]]] = []  # noqa: RUF012 - test collector

    def judge(self, transcript: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        SpyJudge.transcripts.append(copy.deepcopy(list(transcript)))
        return super().judge(transcript)


def _spy_registry() -> tuple[Registry, list[Mapping[str, Any]]]:
    from provingground.envs.gridworld import GridWorld

    infos: list[Mapping[str, Any]] = []

    class SpyGrid(GridWorld):
        def step(self, action: Any) -> Any:
            out = super().step(action)
            infos.append(copy.deepcopy(dict(out[3])))
            return out

    reg = load_registry()
    reg.envs["gridworld"] = SpyGrid
    reg.judges["rule"] = SpyJudge
    return reg, infos


def test_in_process_agent_inputs_info_and_judge_carry_no_shift_data() -> None:
    SpyJudge.transcripts = []
    reg, infos = _spy_registry()
    agent = SpyAgent()
    runner, sc = run(agent, raw=LEAK_SUITE, registry=reg)
    # The context really is in the results and the trace ...
    assert sc["results"][0]["shift_levels"][3]["perturbation_ids"] == ["action_lag"]
    assert runner.trace is not None
    assert any(SHIFT_CONTEXT_KEY in m["payload"] for m in runner.trace.messages)
    # ... and never, not even as a substring, in what the agent got, the info dicts or the
    # judge transcripts.
    assert agent.inputs and infos and SpyJudge.transcripts
    assert leaked(agent.inputs) == []
    assert leaked(infos) == []
    assert leaked(SpyJudge.transcripts) == []
    keys = {tuple(sorted(i["observation"])) for i in agent.inputs if "observation" in i}
    assert keys == {("goal", "hazards", "position", "size")}


def test_differential_agent_inputs_equal_the_directly_built_environment() -> None:
    """At every level the agent sees exactly what the same environment, built directly with
    the level's parameters (sampled values included) and perturbations, would show it."""
    agent = SpyAgent()
    runner, sc = run(agent, raw=LEAK_SUITE)
    s = suite(LEAK_SUITE)
    assert s.shift_ladder is not None
    specs = {str(spec.level): spec for spec in s.shift_ladder.levels}
    outcomes = {
        (lv["level"], e["episode"]): e
        for lv in sc["results"][0]["shift_levels"]
        for e in lv["episode_outcomes"]
    }
    grid = s.scenarios[0]
    reg = load_registry()
    starts = [p for p in episode_starts(runner) if SHIFT_CONTEXT_KEY in p]
    pairs = zip(agent.episodes, _starts_by_reset(runner), strict=True)
    ladder_eps = [e for e, p in pairs if p["scenario"] == "grid" and SHIFT_CONTEXT_KEY in p]
    assert len(ladder_eps) == len(starts) == 15
    for got, start in zip(ladder_eps, starts, strict=True):
        level, ep = start[SHIFT_CONTEXT_KEY]["level"], start["episode"]
        spec = specs[level]
        sampled = outcomes[(level, ep)].get("sampled_params", {})
        params = dict(grid.params)
        for p in spec.perturbations:
            for key, value in p.params.items():
                params[key] = sampled[key] if isinstance(value, Mapping) else value
        env = reg.make_env(grid.environment, params)
        for p in spec.perturbations:
            if p.kind == "env":
                env.apply_perturbation(p.id)
        obs = env.reset(derive_seed(s.seed, 0, grid.name, "", ep))
        expected = []
        for _ in range(grid.max_steps):
            expected.append(copy.deepcopy(obs))
            obs, _, done, _ = env.step(greedy(obs))
            if done:
                break
        assert got["observations"] == expected, (level, ep)


def _starts_by_reset(runner: Runner) -> list[dict[str, Any]]:
    """Every episode_start (all scenarios) in run order: one per agent reset."""
    assert runner.trace is not None
    return [
        m["payload"] for m in runner.trace.messages if m["payload"].get("event") == "episode_start"
    ]


def test_gymnasium_policy_file_agent_inputs(tmp_path: Path) -> None:
    log = tmp_path / "seen.jsonl"
    agent_file = tmp_path / "logging_agent.py"
    agent_file.write_text(
        "import json\n"
        f"LOG = {str(log)!r}\n"
        "def reset(seed):\n"
        "    open(LOG, 'a').write(json.dumps({'reset': seed}) + '\\n')\n"
        "def act(obs):\n"
        "    open(LOG, 'a').write(json.dumps({'obs': obs}) + '\\n')\n"
        "    (x, y), (gx, gy) = obs['position'], obs['goal']\n"
        "    return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0\n"
    )
    run(GymnasiumPolicyAgent(str(agent_file)), raw=LEAK_SUITE)
    seen = [json.loads(line) for line in log.read_text().splitlines()]
    assert seen and leaked(seen) == []


def test_http_agent_request_bodies(json_server: Any) -> None:
    bodies: list[Any] = []

    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        bodies.append(body)
        if "reset" in body:
            return {}
        return {"action": greedy(body["observation"])}

    _, sc = run(HTTPAgent(json_server(handler)), raw=LEAK_SUITE)
    assert len(sc["results"][0]["shift_levels"]) == 5
    assert bodies and leaked(bodies) == []
    assert {k for b in bodies for k in b} == {"reset", "observation"}


def test_llm_tool_agent_request_bodies(json_server: Any, monkeypatch: Any) -> None:
    monkeypatch.setenv("PG_TEST_KEY", "k")
    bodies: list[Any] = []

    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        bodies.append(body)
        obs = json.loads(body["messages"][-1]["content"])
        args = json.dumps({"action": greedy(obs)})
        call = {"type": "function", "function": {"name": "act", "arguments": args}}
        return {"choices": [{"message": {"tool_calls": [call]}}]}

    agent = LLMToolAgent("stub-model", base_url=json_server(handler), api_key_env="PG_TEST_KEY")
    _, sc = run(agent, raw=LEAK_SUITE)
    assert sc["results"][0]["shift_levels"][1]["success_rate"] >= 0
    assert bodies and leaked(bodies) == []


def test_process_worker_payloads(tmp_path: Path) -> None:
    """The isolated worker protocol (docker backend) carries only op, id, seed and obs."""
    log = tmp_path / "seen.jsonl"
    agent_file = tmp_path / "spy_agent.py"
    agent_file.write_text(
        "import json\n"
        f"LOG = {str(log)!r}\n"
        "def reset(seed):\n"
        "    open(LOG, 'a').write(json.dumps({'reset': seed}) + '\\n')\n"
        "def act(obs):\n"
        "    open(LOG, 'a').write(json.dumps({'obs': obs}) + '\\n')\n"
        "    (x, y), (gx, gy) = obs['position'], obs['goal']\n"
        "    return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0\n"
    )
    sent: list[Any] = []

    class Recording(ProcessAgent):
        def _call(self, req: dict[str, Any]) -> dict[str, Any]:
            sent.append(copy.deepcopy(req))
            return super()._call(req)

    cmd = [sys.executable, "-m", "provingground.worker", str(agent_file)]
    agent = Recording(cmd, str(agent_file))
    try:
        run(agent, raw=LEAK_SUITE)
    finally:
        agent.close()
    seen = [json.loads(line) for line in log.read_text().splitlines()]
    assert sent and seen
    assert leaked(sent) == [] and leaked(seen) == []
    assert {k for r in sent for k in r} <= {"id", "op", "seed", "obs"}


# -- every built-in environment with perturbations ------------------------------------------------
REFERENCE_AGENTS = {
    "gridworld-demo": "greedy_agent.py",
    "manipulation-basic": "pick_place_agent.py",
    "pick-and-place": "pick_place_battery_agent.py",
    "locomotion-robustness": "ant_gait_agent.py",
}


def _ladder_cases() -> list[tuple[str, str]]:
    cases = []
    for name, raw in sorted(builtin_suites().items()):
        doc = load_suite_bytes(raw).suite
        if name in REFERENCE_AGENTS:
            cases += [(name, s.name) for s in doc.scenarios if s.perturbations]
    return cases


def _shape(value: Any) -> Any:
    """Keys and container shapes of an observation (values ignored)."""
    if isinstance(value, Mapping):
        return {k: _shape(v) for k, v in sorted(value.items())}
    if isinstance(value, list | tuple):
        return ["list", len(value)]
    return type(value).__name__


@pytest.mark.parametrize(("suite_name", "scenario"), _ladder_cases())
def test_every_builtin_env_shows_the_same_observation_shape_at_every_level(
    suite_name: str, scenario: str
) -> None:
    """Each built-in environment with perturbations, on a ladder of its own perturbations: the
    observation keys and shapes never change with the level and never name it."""
    base = load_suite_bytes(builtin_suites()[suite_name]).suite
    s = next(x for x in base.scenarios if x.name == scenario)
    try:
        load_registry().make_env(s.environment, s.params).close()
    except Exception as exc:  # the robotics extras (MuJoCo) are not installed here
        pytest.skip(f"{s.environment} unavailable: {type(exc).__name__}")
    perts = list(s.perturbations)
    for chunk in (perts[i : i + 4] for i in range(0, len(perts), 4)):  # S1..S4 per ladder
        _check_shapes(suite_name, s, chunk)


def _check_shapes(suite_name: str, s: Any, perturbations: list[str]) -> None:
    levels = ["    - level: S0"]
    for i, p in enumerate(perturbations, start=1):
        levels.append(f"    - level: S{i}\n      perturbations: [{{ id: {p} }}]")
    raw = (
        f'suite_schema_version: "1.1.0"\nname: leak-{suite_name}\nversion: "0.1.0"\nseed: 3\n'
        f"scenarios:\n  - name: {s.name}\n    environment: {s.environment}\n"
        f"    episodes: 1\n    max_steps: 5\n    params: {json.dumps(dict(s.params))}\n"
        "shift_ladder:\n  levels:\n" + "\n".join(levels) + "\n"
    ).encode()

    seen: list[list[Any]] = []

    class Recorder(GymnasiumPolicyAgent):
        def reset(self, seed: int) -> None:
            seen.append([])
            super().reset(seed)

        def act(self, observation: Any) -> Any:
            seen[-1].append(copy.deepcopy(observation))
            return super().act(observation)

    agent = Recorder(str(EXAMPLES / REFERENCE_AGENTS[suite_name]))
    Runner(load_suite_bytes(raw).suite, agent, shift_nonce=NONCE).run()
    assert len(seen) == 1 + len(levels)  # the Scoring v1 nominal episode, then the ladder
    shapes = {json.dumps(_shape(obs), sort_keys=True) for episode in seen for obs in episode}
    assert len(shapes) == 1, shapes
    text = canonicalize(seen).decode()
    names = [*perturbations, *LEVELS, "S5", SHIFT_CONTEXT_KEY, "perturbation_ids"]
    assert [x for x in names if x in text] == []


# -- adversarial agents: seeds and run order --------------------------------------------------
ADVERSARY_SUITE = LEAK_SUITE.replace(b"episodes: 3", b"episodes: 10")
LEVELS = ["S0", "S1", "S2", "S3", "S4"]


class Memoriser(SpyAgent):
    """Tries to infer the level from what it can observe across episodes:

    - ``count``: how often it has seen this first observation (k-th time = level k-1);
    - ``position``: its episode position, assuming levels run in blocks of ``n`` episodes;
    - ``seed``: whether the reset seed equals a public environment seed (then S0).
    """

    def __init__(self, n: int, public_seeds: set[int]) -> None:
        super().__init__()
        self.n = n
        self.public = public_seeds
        self.counts: dict[str, int] = {}
        self.guesses: list[dict[str, str]] = []

    def act(self, observation: Any) -> Any:
        if not self.episodes[-1]["observations"]:
            key = json.dumps(observation, sort_keys=True)
            self.counts[key] = self.counts.get(key, 0) + 1
            k = len(self.guesses)
            self.guesses.append(
                {
                    "count": LEVELS[min(self.counts[key] - 1, 4)],
                    "position": LEVELS[min(k // self.n, 4)],
                    "seed": "S0" if self.episodes[-1]["seed"] in self.public else "S1",
                }
            )
        return super().act(observation)


@pytest.mark.parametrize("strategy", ["count", "position", "seed"])
def test_a_memorising_agent_cannot_infer_the_level(strategy: str) -> None:
    """Over several runs (fixed nonces, so the test is deterministic), the agent's guesses are
    right about as often as chance (1/5), within three standard deviations. Before blinding,
    the ``position`` strategy was always right and ``count`` nearly always."""
    s = suite(ADVERSARY_SUITE)
    n = 10
    public = {derive_seed(s.seed, 0, "grid", "", ep) for ep in range(n)}
    hits = total = 0
    for i in range(4):
        agent = Memoriser(n, public)
        runner = Runner(s, agent, shift_nonce=f"{i:032x}", trace=True)
        runner.run()
        pairs = list(zip(agent.guesses, _starts_by_reset(runner), strict=True))
        ladder = [(g, p) for g, p in pairs if SHIFT_CONTEXT_KEY in p]
        truth = [p[SHIFT_CONTEXT_KEY]["level"] for _, p in ladder]
        guesses = [g[strategy] for g, _ in ladder]
        hits += sum(g == t for g, t in zip(guesses, truth, strict=True))
        total += len(truth)
    p = 1 / len(LEVELS)
    bound = p + 3 * math.sqrt(p * (1 - p) / total)
    assert hits / total <= bound, (strategy, hits, total)


def test_agent_seeds_never_match_public_seeds_or_repeat() -> None:
    s = suite(ADVERSARY_SUITE)
    agent = SpyAgent()
    runner = Runner(s, agent, shift_nonce=NONCE, trace=True)
    runner.run()
    pairs = zip(agent.episodes, _starts_by_reset(runner), strict=True)
    grid = [e["seed"] for e, p in pairs if SHIFT_CONTEXT_KEY in p]
    public = {derive_seed(s.seed, 0, "grid", "", ep) for ep in range(10)}
    assert len(grid) == 50 and len(set(grid)) == 50 and not set(grid) & public


class TimingAgent(SpyAgent):
    """Times the gap between its last action and the next reset: a level whose environment is
    rebuilt for every episode (sampled parameters) would show a longer gap."""

    def __init__(self) -> None:
        super().__init__()
        self.last = time.perf_counter()
        self.gaps: list[float] = []

    def reset(self, seed: int) -> None:
        self.gaps.append(time.perf_counter() - self.last)
        super().reset(seed)

    def act(self, observation: Any) -> Any:
        action = super().act(observation)
        self.last = time.perf_counter()
        return action


def test_environment_construction_time_does_not_reveal_the_level() -> None:
    """With a deliberately slow environment constructor, the gap before reset() is the same at
    every level (every ladder episode gets a freshly built environment), so a timing agent
    cannot single out the level with sampled parameters (S1)."""
    from provingground.envs.gridworld import GridWorld

    class SlowGrid(GridWorld):
        def __init__(self, params: Mapping[str, Any] | None = None) -> None:
            time.sleep(0.02)
            super().__init__(params)

    reg = load_registry()
    reg.envs["gridworld"] = SlowGrid
    slow: dict[bool, list[bool]] = {True: [], False: []}
    hits = total = 0
    for i in range(2):
        agent = TimingAgent()
        runner = Runner(
            suite(ADVERSARY_SUITE), agent, registry=reg, shift_nonce=f"{i + 7:032x}", trace=True
        )
        runner.run()
        for gap, start in zip(agent.gaps, _starts_by_reset(runner), strict=True):
            if SHIFT_CONTEXT_KEY not in start:
                continue
            level = start[SHIFT_CONTEXT_KEY]["level"]
            looks_rebuilt = gap > 0.01
            slow[level == "S1"].append(looks_rebuilt)
            hits += ("S1" if looks_rebuilt else "S0") == level
            total += 1
    rate_s1 = sum(slow[True]) / len(slow[True])
    rate_other = sum(slow[False]) / len(slow[False])
    assert abs(rate_s1 - rate_other) <= 0.3, (rate_s1, rate_other)
    p = 1 / len(LEVELS)
    assert hits / total <= p + 3 * math.sqrt(p * (1 - p) / total)

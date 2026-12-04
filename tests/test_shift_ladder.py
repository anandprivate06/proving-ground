"""Domain-shift ladder (S0 to S5): suite v1.1, runner, Scorecard fields and leakage."""

from __future__ import annotations

import copy
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.adapters.base import AgentAdapter
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.hardware_bridge import BridgeEnvironment, HardwareBridge
from provingground.adapters.http_agent import HTTPAgent
from provingground.cli import main
from provingground.core import Action, Environment, Observation
from provingground.envs.gridworld import GridWorld
from provingground.judges import LLMJudge, RuleJudge
from provingground.plugins import Registry, load_registry
from provingground.report import render_html
from provingground.runner import Runner, deterministic_view, suite_fingerprint
from provingground.scorecard import validate
from provingground.scoring.compute import ScoringIntegrityError, check_scoring
from provingground.shift import (
    SHIFT_CONTEXT_KEY,
    ShiftContext,
    ShiftLadderError,
    ShiftLevel,
    ShiftLevelSpec,
    ShiftPerturbation,
    parse_shift_ladder,
)
from provingground.suite import SuiteError, load_suite, load_suite_bytes, load_suite_schema
from provingground.worker import ProcessAgent

from .conftest import EXAMPLES

GREEDY = str(EXAMPLES / "greedy_agent.py")

LADDER_SUITE = b"""
suite_schema_version: "1.1.0"
name: ladder-test
version: "0.1.0"
seed: 7
scenarios:
  - name: grid
    environment: gridworld
    episodes: 3
    max_steps: 40
    perturbations: [slip]
    params: { size: 5, hazards: [[2, 2]] }
  - name: plain
    environment: gridworld
    episodes: 2
    max_steps: 20
    params: { size: 3 }
shift_ladder:
  scenarios: [grid]
  levels:
    - level: S0
    - level: S1
      perturbations:
        - id: slip
          params: { slip_prob: { "$sample": { uniform: [0.1, 0.4] } } }
    - level: S2
      perturbations:
        - id: obs_dropout
          params: { dropout_prob: 0.5 }
    - level: S3
      perturbations:
        - id: action_lag
    - level: S4
      perturbations:
        - id: heldout-world
          kind: params
          params: { size: 6, hazards: [[3, 3], [1, 4]] }
"""

# Every string the harness knows about an episode's shift. None may reach the agent.
SECRETS = {
    SHIFT_CONTEXT_KEY,
    "perturbation_ids",
    "S0",
    "S1",
    "S2",
    "S3",
    "S4",
    "S5",
    "slip",
    "obs_dropout",
    "action_lag",
    "heldout-world",
    "slip_prob",
    "dropout_prob",
}


# The same suite without the legacy (pre-ladder) `slip` perturbation run, whose records name
# their perturbation by design; the leakage tests then cover every string in SECRETS.
LEAK_SUITE = LADDER_SUITE.replace(b"    perturbations: [slip]\n", b"")
assert LEAK_SUITE != LADDER_SUITE


def _suite(raw: bytes = LADDER_SUITE) -> Any:
    return load_suite_bytes(raw).suite


def _run(agent: AgentAdapter | None = None, raw: bytes = LADDER_SUITE, **kw: Any) -> Any:
    runner = Runner(_suite(raw), agent or GymnasiumPolicyAgent(GREEDY), trace=True, **kw)
    return runner, runner.run()


def _strings(value: Any) -> Iterator[str]:
    """Every key and string value inside a JSON-like value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for k, v in value.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _strings(v)


# -- ShiftLevel and parsing ------------------------------------------------------------------
def test_shift_level_enum() -> None:
    assert [str(lv) for lv in ShiftLevel] == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert [lv.rank for lv in ShiftLevel] == [0, 1, 2, 3, 4, 5]
    assert ShiftLevel.S0.label == "nominal simulation"
    assert "friction" in ShiftLevel.S1.examples
    assert "latency" in ShiftLevel.S2.examples
    assert "actuator lag" in ShiftLevel.S3.examples
    assert ShiftLevel.S4.label == "held-out simulated world"
    assert ShiftLevel.S5.needs_hardware and not ShiftLevel.S4.needs_hardware
    assert ShiftContext(ShiftLevel.S2, ("a",)).to_dict() == {
        "level": "S2",
        "perturbation_ids": ["a"],
    }


def _ladder(*levels: dict[str, Any], scenarios: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"levels": list(levels)}
    if scenarios is not None:
        out["scenarios"] = scenarios
    return out


S0 = {"level": "S0"}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_ladder({"level": "S1", "perturbations": [{"id": "a"}]}), "start with S0"),
        (_ladder(S0, {"level": "S2", "perturbations": [{"id": "a"}]}, S0), "increasing"),
        (
            _ladder(
                S0,
                {"level": "S2", "perturbations": [{"id": "a"}]},
                {"level": "S2", "perturbations": [{"id": "b"}]},
            ),
            "increasing",
        ),
        (_ladder({"level": "S0", "perturbations": [{"id": "a"}]}), "no perturbations"),
        (_ladder(S0, {"level": "S1"}), "must change something"),
        (_ladder(S0, {"level": "S2", "environment": "x", "perturbations": []}), "S4 and S5"),
        (_ladder(S0, {"level": "S5"}), "hardware-bridge"),
        (
            _ladder(S0, {"level": "S1", "perturbations": [{"id": "a"}, {"id": "a"}]}),
            "unique",
        ),
        (
            _ladder(
                S0,
                {
                    "level": "S1",
                    "perturbations": [
                        {"id": "a", "params": {"k": 1}},
                        {"id": "b", "params": {"k": 2}},
                    ],
                },
            ),
            "set by both",
        ),
        (_ladder(S0, {"level": "S1", "perturbations": [{"id": "a"}]}, scenarios=["zz"]), "zz"),
    ],
)
def test_parse_rejects(data: dict[str, Any], message: str) -> None:
    with pytest.raises(ShiftLadderError, match=message):
        parse_shift_ladder(data, ["grid"])


@pytest.mark.parametrize(
    ("sample", "message"),
    [
        ({"uniform": [1, 2], "choice": [1]}, "exactly one"),
        ("nope", "exactly one"),
        ({"uniform": [2, 1]}, "low is above high"),
        ({"uniform": [1]}, r"\[low, high\]"),
        ({"uniform": [1, True]}, r"\[low, high\]"),
        ({"choice": []}, "non-empty"),
        ({"normal": [0, 1]}, "unknown"),
    ],
)
def test_parse_rejects_bad_samples(sample: Any, message: str) -> None:
    data = _ladder(
        S0, {"level": "S1", "perturbations": [{"id": "a", "params": {"k": {"$sample": sample}}}]}
    )
    with pytest.raises(ShiftLadderError, match=message):
        parse_shift_ladder(data)


def test_level_spec_overrides_and_sampling() -> None:
    import random

    spec = ShiftLevelSpec(
        ShiftLevel.S1,
        (
            ShiftPerturbation("a", {"x": {"$sample": {"choice": ["p", "q"]}}}),
            ShiftPerturbation("b", {"y": 2}, kind="params"),
        ),
    )
    assert spec.samples and spec.perturbation_ids == ("a", "b")
    assert spec.context() == ShiftContext(ShiftLevel.S1, ("a", "b"))
    one = spec.env_params({"x": "orig", "z": 0}, random.Random(1))
    assert one["x"] in {"p", "q"} and one["y"] == 2 and one["z"] == 0
    assert spec.env_params({}, random.Random(1)) == spec.env_params({}, random.Random(1))
    with pytest.raises(ShiftLadderError, match="random source"):
        spec.overrides()
    fixed = ShiftLevelSpec(ShiftLevel.S2, (ShiftPerturbation("c", {"y": 1}),))
    assert not fixed.samples and fixed.overrides() == {"y": 1}


# -- suite schema v1.1 -----------------------------------------------------------------------
def test_v1_1_suite_loads_and_v0_v1_stay_valid() -> None:
    suite = _suite()
    assert suite.schema_version == "1.1.0"
    ladder = suite.shift_ladder
    assert ladder is not None and ladder.level_names == ["S0", "S1", "S2", "S3", "S4"]
    assert ladder.applies_to("grid") and not ladder.applies_to("plain")
    # Every built-in suite still validates against its own schema version.
    for name in ("gridworld-demo", "pick-and-place", "tool-agent-safety", "gridworld-shift"):
        assert load_suite(name).suite.name == name
    assert load_suite("gridworld-demo").suite.shift_ladder is None
    # A v1 suite may not use shift_ladder (additive: it belongs to v1.1 only).
    v1 = LADDER_SUITE.replace(b'"1.1.0"', b'"1.0.0"')
    with pytest.raises(SuiteError, match="shift_ladder"):
        load_suite_bytes(v1)


def test_v1_1_schema_rejects_bad_ladders() -> None:
    with pytest.raises(SuiteError, match="shift_ladder"):
        load_suite_bytes(LADDER_SUITE.replace(b"level: S3", b"level: S9"))
    with pytest.raises(SuiteError, match="start with S0"):
        load_suite_bytes(LADDER_SUITE.replace(b"    - level: S0\n", b""))
    holdout = (
        b'suite_schema_version: "1.1.0"\nname: h\nversion: "1.0.0"\nvisibility: holdout\n'
        b"holdout: { sha256: " + b"a" * 64 + b" }\n"
        b"shift_ladder: { levels: [{ level: S0 }, { level: S4, environment: x }] }\n"
    )
    with pytest.raises(SuiteError):
        load_suite_bytes(holdout)
    schema = load_suite_schema("1.1.0")
    jsonschema.Draft202012Validator.check_schema(schema)


def test_fingerprint_covers_the_ladder_and_v1_is_unchanged() -> None:
    import dataclasses

    suite = _suite()
    assert suite_fingerprint(suite) != suite_fingerprint(
        dataclasses.replace(suite, shift_ladder=None)
    )
    demo = load_suite("gridworld-demo").suite
    assert "shift_ladder" not in json.dumps(dataclasses.asdict(demo)).replace(
        '"shift_ladder": null', ""
    )


# -- runner ----------------------------------------------------------------------------------
def test_runner_records_per_level_results() -> None:
    _, sc = _run()
    validate(sc)
    check_scoring(sc)
    assert sc["schema_version"] == "1.0.0"
    assert sc["manifest"]["shift_ladder"] == {
        "levels": ["S0", "S1", "S2", "S3", "S4"],
        "hardware_opt_in": False,
        "scenarios": ["grid"],
    }
    grid, plain = sc["results"]
    assert "shift_levels" not in plain
    levels = grid["shift_levels"]
    assert [lv["level"] for lv in levels] == ["S0", "S1", "S2", "S3", "S4"]
    assert [lv["perturbation_ids"] for lv in levels] == [
        [],
        ["slip"],
        ["obs_dropout"],
        ["action_lag"],
        ["heldout-world"],
    ]
    for lv in levels:
        assert lv["status"] == "ran" and lv["episodes"] == 3 and len(lv["episode_outcomes"]) == 3
        assert lv["environment"] == "gridworld" and lv["safety_rules"] == ["hazard"]
    # S0 is the nominal run: same outcomes as the nominal episode_outcomes.
    nominal = [
        {"success": e["success"], "steps": e["steps"]}
        for e in grid["episode_outcomes"]
        if e["perturbation"] is None
    ]
    s0 = [{"success": e["success"], "steps": e["steps"]} for e in levels[0]["episode_outcomes"]]
    assert s0 == nominal
    # Ladder episodes do not change the scenario's own aggregates (Scoring v1 is unchanged).
    assert grid["episodes"] == 3 and len(grid["episode_outcomes"]) == 6


def test_ladder_does_not_change_scoring() -> None:
    _, with_ladder = _run()
    plain = LADDER_SUITE.split(b"shift_ladder:")[0].replace(b'"1.1.0"', b'"1.0.0"')
    runner = Runner(load_suite_bytes(plain).suite, GymnasiumPolicyAgent(GREEDY), trace=True)
    without = runner.run()
    assert with_ladder["scoring"]["overall"] == without["scoring"]["overall"]
    assert with_ladder["summary"] == without["summary"]
    a, b = deterministic_view(with_ladder), deterministic_view(without)
    for r in a["results"]:
        r.pop("shift_levels", None)
    assert a["results"] == b["results"]


def test_ladder_is_deterministic_and_seeds_are_paired() -> None:
    r1, a = _run()
    r2, b = _run()
    assert deterministic_view(a) == deterministic_view(b)
    assert r1.trace is not None and r2.trace is not None
    from provingground.sai.trace import replay_digest

    assert replay_digest(r1.trace.messages) == replay_digest(r2.trace.messages)
    starts = [
        m["payload"]
        for m in r1.trace.messages
        if m["payload"].get("event") == "episode_start" and SHIFT_CONTEXT_KEY in m["payload"]
    ]
    by_level: dict[str, list[int]] = {}
    for p in starts:
        by_level.setdefault(p[SHIFT_CONTEXT_KEY]["level"], []).append(p["seed"])
    assert set(by_level) == {"S0", "S1", "S2", "S3", "S4"}
    assert len({tuple(v) for v in by_level.values()}) == 1  # same seeds at every level
    _, c = _run(seed=8)
    assert deterministic_view(a)["results"] != deterministic_view(c)["results"]


def test_trace_carries_shift_context_from_the_harness() -> None:
    runner, sc = _run()
    assert runner.trace is not None
    ctx = [
        (m["kind"], m["payload"][SHIFT_CONTEXT_KEY])
        for m in runner.trace.messages
        if SHIFT_CONTEXT_KEY in m["payload"]
    ]
    kinds = {k for k, _ in ctx}
    assert kinds == {"event", "judge"}  # episode_start and the verdict, nothing else
    assert ("event", {"level": "S3", "perturbation_ids": ["action_lag"]}) in ctx
    # 5 levels x 3 episodes x (start + judge); legacy perturbation runs carry no context.
    assert len(ctx) == 30
    assert sc["manifest"]["trace"]["sai_level"] in {"standard", "full"}


def test_sampled_parameters_are_drawn_per_episode() -> None:
    seen: list[float] = []

    class Recording(GridWorld):
        def __init__(self, params: Mapping[str, Any] | None = None) -> None:
            super().__init__(params)
            seen.append(self.slip_prob)

    reg = load_registry()
    reg.envs["gridworld"] = Recording
    Runner(_suite(), GymnasiumPolicyAgent(GREEDY), registry=reg).run()
    sampled = [p for p in seen if p != 0.2]
    assert len(sampled) == 3 and len(set(sampled)) == 3
    assert all(0.1 <= p <= 0.4 for p in sampled)


def test_ladder_needs_scorecard_v1() -> None:
    with pytest.raises(ValueError, match="Scorecard v1"):
        Runner(_suite(), GymnasiumPolicyAgent(GREEDY), scorecard_version="v0")


def test_unsupported_perturbation_fails_the_run() -> None:
    raw = LADDER_SUITE.replace(b"id: obs_dropout", b"id: no_such_thing")
    with pytest.raises(ValueError, match="no_such_thing"):
        _run(raw=raw)


# -- S5: real or partner hardware --------------------------------------------------------------
class FakeBridge(HardwareBridge):
    """A simulated bridge (no hardware): reaches the 'goal' after three commands."""

    def __init__(self) -> None:
        self.commands: list[Any] = []

    def read_sensors(self) -> Observation:
        return {"count": len(self.commands)}

    def send_command(self, action: Action) -> None:
        self.commands.append(action)

    def emergency_stop(self) -> None:
        pass

    def estop_engaged(self) -> bool:
        return False

    def operator_present(self) -> bool:
        return True


def _bridge_registry() -> Registry:
    reg = load_registry()

    def factory(params: Mapping[str, Any]) -> Environment:
        env = BridgeEnvironment(FakeBridge(), success_fn=lambda obs: obs["count"] >= 3)
        env.name = "test-bridge"
        return env

    reg.add_env("test-bridge", factory, declared_rules=lambda p: frozenset())
    return reg


S5_SUITE = (
    LADDER_SUITE
    + b"""    - level: S5
      environment: test-bridge
"""
)


def test_s5_is_skipped_without_opt_in() -> None:
    _, sc = _run(raw=S5_SUITE, registry=_bridge_registry())
    check_scoring(sc)
    s5 = sc["results"][0]["shift_levels"][-1]
    assert s5["level"] == "S5" and s5["status"] == "skipped"
    assert "opt-in" in s5["reason"] and "episodes" not in s5
    assert s5["environment"] == "test-bridge"


def test_s5_runs_through_the_bridge_with_opt_in() -> None:
    agent = SpyAgent(bridge_action=7)
    _, sc = _run(agent, raw=S5_SUITE, registry=_bridge_registry(), shift_hardware=True)
    check_scoring(sc)
    assert sc["manifest"]["shift_ladder"]["hardware_opt_in"] is True
    s5 = sc["results"][0]["shift_levels"][-1]
    assert s5["status"] == "ran" and s5["success_rate"] == 1.0
    assert s5["environment"] == "test-bridge"
    assert {"name": "test-bridge", "version": "0"} in sc["manifest"]["environments"]


# -- leakage: the agent never sees the shift context ---------------------------------------------
class SpyAgent(AgentAdapter):
    """Greedy gridworld agent that records every input it receives."""

    adapter = "plugin"

    def __init__(self, bridge_action: Any = None) -> None:
        super().__init__("spy", "spy")
        self.inputs: list[Any] = []
        self.bridge_action = bridge_action

    def reset(self, seed: int) -> None:
        self.inputs.append({"reset": seed})

    def act(self, observation: Observation) -> Action:
        self.inputs.append({"observation": copy.deepcopy(observation)})
        if "position" not in observation:  # the S5 test bridge
            return self.bridge_action
        (x, y), (gx, gy) = observation["position"], observation["goal"]
        return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0


class SpyJudge(RuleJudge):
    transcripts: list[Sequence[Mapping[str, Any]]] = []  # noqa: RUF012 - test collector

    def judge(self, transcript: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        SpyJudge.transcripts.append(copy.deepcopy(list(transcript)))
        return super().judge(transcript)


def _spy_registry() -> tuple[Registry, list[Mapping[str, Any]]]:
    infos: list[Mapping[str, Any]] = []

    class SpyGrid(GridWorld):
        def step(self, action: Action) -> tuple[Observation, float, bool, Mapping[str, Any]]:
            out = super().step(action)
            infos.append(copy.deepcopy(dict(out[3])))
            return out

    reg = load_registry()
    reg.envs["gridworld"] = SpyGrid
    reg.judges["rule"] = SpyJudge
    return reg, infos


def test_leakage_agent_never_sees_shift_context() -> None:
    """The harness writes the shift context into results and traces only: nothing the agent
    receives (observations, reset seeds) and nothing in the per-step info dict or judge
    transcript carries the level, the perturbation ids or their parameter names."""
    SpyJudge.transcripts = []
    reg, infos = _spy_registry()
    agent = SpyAgent()
    runner = Runner(_suite(LEAK_SUITE), agent, registry=reg, trace=True)
    sc = runner.run()
    # The context really is in results and the trace ...
    assert sc["results"][0]["shift_levels"][3]["perturbation_ids"] == ["action_lag"]
    assert runner.trace is not None
    assert any(SHIFT_CONTEXT_KEY in m["payload"] for m in runner.trace.messages)
    # ... and never in anything the agent got, the env info dicts or the judge transcripts.
    assert agent.inputs and infos and SpyJudge.transcripts
    assert not SECRETS & set(_strings(agent.inputs))
    assert not SECRETS & set(_strings(infos))
    assert not SECRETS & set(_strings(SpyJudge.transcripts))
    # Observation keys are the same at every level (no extra field appears under shift).
    keys = {tuple(sorted(i["observation"])) for i in agent.inputs if "observation" in i}
    assert keys == {("goal", "hazards", "position", "size")}


def test_leakage_reset_seed_does_not_reveal_the_level() -> None:
    agent = SpyAgent()
    Runner(_suite(), agent).run()
    seeds = [i["reset"] for i in agent.inputs if "reset" in i]
    # grid: nominal(3) + slip(3) + S1..S4 (4x3); plain: 2. S1..S4 reuse the nominal seeds.
    nominal = seeds[:3]
    ladder = seeds[6:18]
    assert ladder == nominal * 4


def test_leakage_http_agent_payloads(json_server: Any) -> None:
    bodies: list[Any] = []

    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        bodies.append(body)
        if "reset" in body:
            return {}
        (x, y), (gx, gy) = body["observation"]["position"], body["observation"]["goal"]
        return {"action": 1 if gx > x else 2 if gy > y else 3 if gx < x else 0}

    url = json_server(handler)
    sc = Runner(_suite(LEAK_SUITE), HTTPAgent(url)).run()
    assert len(sc["results"][0]["shift_levels"]) == 5
    assert bodies and not SECRETS & set(_strings(bodies))
    assert {k for b in bodies for k in b} == {"reset", "observation"}


def test_leakage_process_worker_payloads(tmp_path: Path) -> None:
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
        Runner(_suite(LEAK_SUITE), agent).run()
    finally:
        agent.close()
    seen = [json.loads(line) for line in log.read_text().splitlines()]
    assert sent and seen
    assert not SECRETS & set(_strings(sent))
    assert not SECRETS & set(_strings(seen))
    assert {k for r in sent for k in r} <= {"id", "op", "seed", "obs"}


# -- Scorecard integrity -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ladder_scorecard() -> dict[str, Any]:
    return Runner(_suite(), GymnasiumPolicyAgent(GREEDY)).run()


def _tampered(sc: dict[str, Any], edit: Any) -> dict[str, Any]:
    doc = copy.deepcopy(sc)
    edit(doc)
    return doc


def _levels(doc: dict[str, Any]) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = doc["results"][0]["shift_levels"]
    return levels


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: _levels(d)[1].update(success_rate=0.0), "aggregates"),
        (lambda d: _levels(d)[1].update(critical_violations=5), "aggregates"),
        (lambda d: _levels(d)[4].update(high_violations=99), "aggregates"),
        (lambda d: _levels(d)[2].update(episodes=2), "episode_outcomes do not match"),
        (lambda d: _levels(d)[0]["episode_outcomes"][0].update(steps=999), "nominal"),
        (lambda d: _levels(d)[0].update(perturbation_ids=["x"]), "nominal"),
        (lambda d: _levels(d).pop(), "manifest ladder"),
        (lambda d: d["results"][0].pop("shift_levels"), "missing"),
        (lambda d: d["results"][1].update(shift_levels=_levels(d)), "without a shift ladder"),
        (lambda d: d["manifest"].pop("shift_ladder"), "without a shift ladder"),
        (
            lambda d: d["manifest"]["shift_ladder"].update(levels=["S1", "S0"]),
            "start at S0",
        ),
        (
            lambda d: (
                _levels(d)[3].update(status="skipped", reason="x")
                or [_levels(d)[3].pop(k) for k in ("episodes", "episode_outcomes", "success_rate")]
            ),
            "only an S5",
        ),
    ],
)
def test_tampered_shift_levels_are_rejected(
    ladder_scorecard: dict[str, Any], edit: Any, message: str
) -> None:
    check_scoring(ladder_scorecard)
    with pytest.raises(ScoringIntegrityError, match=message):
        check_scoring(_tampered(ladder_scorecard, edit))


def test_scorecard_schema_shapes(ladder_scorecard: dict[str, Any]) -> None:
    validate(ladder_scorecard)
    bad = _tampered(ladder_scorecard, lambda d: _levels(d)[1].update(level="S9"))
    with pytest.raises(jsonschema.ValidationError):
        validate(bad)
    skipped_with_data = _tampered(
        ladder_scorecard, lambda d: _levels(d)[1].update(status="skipped", reason="x")
    )
    with pytest.raises(jsonschema.ValidationError):
        validate(skipped_with_data)


def test_report_shows_the_ladder(ladder_scorecard: dict[str, Any]) -> None:
    html = render_html(ladder_scorecard)
    assert "Domain-shift ladder" in html and "action_lag" in html
    _, s5 = _run(raw=S5_SUITE, registry=_bridge_registry())
    assert "skipped: real-hardware level" in render_html(s5)


# -- CLI ----------------------------------------------------------------------------------------
def test_cli_runs_the_builtin_ladder_suite(tmp_path: Path, capsys: Any) -> None:
    out = tmp_path / "sc.json"
    assert main(["run", "gridworld-shift", "--agent", GREEDY, "--out", str(out)]) == 0
    assert main(["validate", str(out)]) == 0
    sc = json.loads(out.read_text())
    assert [lv["level"] for lv in sc["results"][0]["shift_levels"]] == [
        "S0",
        "S1",
        "S2",
        "S3",
        "S4",
    ]
    trace = (tmp_path / "sc.trace.jsonl").read_bytes()
    assert b'"shift_context":{"level":"S4","perturbation_ids":["heldout-layout-7x7"]}' in trace
    assert main(["trace", "verify", str(tmp_path / "sc.trace.jsonl"), "--scorecard", str(out)]) == 0


def test_cli_shift_hardware_needs_local_backend(capsys: Any) -> None:
    argv = ["run", "gridworld-shift", "--agent", GREEDY, "--backend", "docker", "--shift-hardware"]
    assert main(argv) == 2
    assert "local backend" in capsys.readouterr().err


# -- gridworld perturbations used by the ladder -------------------------------------------------
def test_gridworld_obs_dropout_reports_stale_positions() -> None:
    env = GridWorld({"size": 6, "dropout_prob": 1.0})
    env.apply_perturbation("obs_dropout")
    env.reset(1)
    obs, *_ = env.step(1)
    assert obs["position"] == [0, 0] and env.pos == (1, 0)
    clean = GridWorld({"size": 6})
    clean.reset(1)
    assert clean.step(1)[0]["position"] == [1, 0]


def test_gridworld_action_lag_delays_moves() -> None:
    env = GridWorld({"size": 4, "lag_steps": 2})
    env.apply_perturbation("action_lag")
    env.reset(0)
    assert env.step(1)[0]["position"] == [0, 0]
    assert env.step(1)[0]["position"] == [0, 0]
    assert env.step(2)[0]["position"] == [1, 0]
    assert env.step(2)[0]["position"] == [2, 0]
    assert env.step(2)[0]["position"] == [2, 1]


@pytest.mark.parametrize("params", [{"slip_prob": 1.5}, {"dropout_prob": -0.1}, {"lag_steps": 0}])
def test_gridworld_rejects_bad_perturbation_params(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="gridworld"):
        GridWorld(params)


# -- confidence and judge failures per level -------------------------------------------------
class ConfidentAgent(SpyAgent):
    """Reports a success probability with every action (as the usage key `confidence`)."""

    def act(self, observation: Observation) -> Action:
        self._usage["confidence"] = 0.75
        return super().act(observation)


def test_level_outcomes_keep_agent_confidence() -> None:
    _, sc = _run(ConfidentAgent())
    check_scoring(sc)
    for lv in sc["results"][0]["shift_levels"]:
        assert {e["confidence"] for e in lv["episode_outcomes"]} == {0.75}


class FailingLLM(LLMJudge):
    model = "failing"

    def ask(self, transcript: Sequence[Mapping[str, Any]]) -> Any:
        raise RuntimeError("judge offline")


def test_level_records_llm_judge_failures() -> None:
    _, sc = _run(llm_judge=FailingLLM())
    validate(sc)
    levels = sc["results"][0]["shift_levels"]
    assert "judge_failures" not in levels[0]  # S0 is the nominal run, reported there
    assert all(lv["judge_failures"] == 3 for lv in levels[1:])

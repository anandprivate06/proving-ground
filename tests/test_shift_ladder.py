"""Domain-shift ladder (S0 to S5): suite v1.1, runner, Scorecard v1.1 and integrity checks.

Leakage and blinding tests are in ``test_shift_leakage.py``.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.cli import main
from provingground.embodiment import Embodiment
from provingground.envs.gridworld import MAX_LAG_STEPS, GridWorld
from provingground.judges import LLMJudge
from provingground.plugins import load_registry
from provingground.report import render_html
from provingground.runner import Runner, deterministic_view, suite_fingerprint
from provingground.sai.trace import replay_digest
from provingground.schemas import load_json_schema
from provingground.scorecard import schema_label, validate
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

from .shift_helpers import (
    GREEDY,
    LADDER_SUITE,
    NONCE,
    S5_SUITE,
    SpyAgent,
    bridge_env,
    bridge_registry,
    episode_starts,
    greedy,
    run,
    suite,
)

ALL = ["S0", "S1", "S2", "S3", "S4"]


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
    assert ShiftContext(ShiftLevel.S1, ("a",), {"k": 1}).to_dict()["sampled_params"] == {"k": 1}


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
        ({"integer": [1.5, 3]}, r"\[low, high\] integers"),
        ({"integer": [True, 3]}, r"\[low, high\] integers"),
        ({"integer": [4, 3]}, "low is above high"),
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
    spec = ShiftLevelSpec(
        ShiftLevel.S1,
        (
            ShiftPerturbation("a", {"x": {"$sample": {"choice": ["p", "q"]}}}),
            ShiftPerturbation("b", {"y": 2}, kind="params"),
            ShiftPerturbation("c", {"n": {"$sample": {"integer": [2, 4]}}}),
        ),
    )
    assert spec.samples and spec.perturbation_ids == ("a", "b", "c")
    assert spec.context() == ShiftContext(ShiftLevel.S1, ("a", "b", "c"))
    one = spec.env_params({"x": "orig", "z": 0}, random.Random(1))
    assert one["x"] in {"p", "q"} and one["y"] == 2 and one["z"] == 0
    assert type(one["n"]) is int and 2 <= one["n"] <= 4
    assert spec.env_params({}, random.Random(1)) == spec.env_params({}, random.Random(1))
    params, sampled = spec.draw(random.Random(3))
    assert set(sampled) == {"x", "n"} and params["y"] == 2
    with pytest.raises(ShiftLadderError, match="random source"):
        spec.overrides()
    fixed = ShiftLevelSpec(ShiftLevel.S2, (ShiftPerturbation("c", {"y": 1}),))
    assert not fixed.samples and fixed.overrides() == {"y": 1}


# -- suite schema v1.1 -----------------------------------------------------------------------
def test_v1_1_suite_loads_and_v0_v1_stay_valid() -> None:
    s = suite()
    assert s.schema_version == "1.1.0"
    ladder = s.shift_ladder
    assert ladder is not None and ladder.level_names == ALL
    assert ladder.applies_to("grid") and not ladder.applies_to("plain")
    for name in ("gridworld-demo", "pick-and-place", "tool-agent-safety", "gridworld-shift"):
        assert load_suite(name).suite.name == name
    assert load_suite("gridworld-demo").suite.shift_ladder is None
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
    jsonschema.Draft202012Validator.check_schema(load_suite_schema("1.1.0"))


def _without(schema: dict[str, Any], drop: Sequence[tuple[str, ...]]) -> dict[str, Any]:
    doc = copy.deepcopy(schema)
    for path in drop:
        node: Any = doc
        for key in path[:-1]:
            node = node[key]
        node.pop(path[-1])
    return doc


def test_suite_v1_1_is_v1_plus_the_ladder() -> None:
    """The v1.1 copy differs from v1 only where the ladder is added (no silent drift)."""
    v1, v11 = load_json_schema("suite.v1.schema.json"), load_json_schema("suite.v1.1.schema.json")
    rest = _without(
        v11,
        [
            ("properties", "shift_ladder"),
            ("$defs", "shift_ladder"),
            ("$defs", "shift_level"),
            ("$defs", "shift_perturbation"),
            ("properties", "adaptation"),
            ("$defs", "adaptation_config"),
            ("properties", "thresholds", "properties", "max_agent_errors"),
            ("$defs", "sample_value"),
            ("$defs", "sample_spec"),
        ],
    )
    anyof = rest["allOf"][0]["then"]["not"]["anyOf"]
    assert anyof[-2:] == [{"required": ["shift_ladder"]}, {"required": ["adaptation"]}]
    del anyof[-2:]
    for key in ("$id", "description"):
        rest[key] = v1[key]
    rest["properties"]["suite_schema_version"] = v1["properties"]["suite_schema_version"]
    assert rest == v1


def test_scorecard_v1_1_is_v1_plus_the_ladder_and_the_embodiment_block() -> None:
    v1 = load_json_schema("scorecard.v1.schema.json")
    v11 = load_json_schema("scorecard.v1.1.schema.json")
    eo = ("properties", "results", "items", "properties", "episode_outcomes", "items")
    rest = _without(
        v11,
        [
            ("properties", "manifest", "properties", "shift_ladder"),
            ("properties", "manifest", "properties", "trace", "properties", "sai_wm"),
            ("properties", "manifest", "properties", "embodiment"),
            ("properties", "manifest", "properties", "gate"),  # ADR-0021
            ("properties", "results", "items", "properties", "gate"),  # ADR-0021
            ("properties", "adaptation"),
            ("$defs", "adaptation"),
            ("$defs", "adaptation_level"),
            ("$defs", "adaptation_metric"),
            ("properties", "manifest", "properties", "scene"),
            ("properties", "subsystem"),
            (*eo, "properties", "episode"),
            ("properties", "results", "items", "properties", "shift_levels"),
            ("$defs", "shift_level_id"),
            (*eo, "properties", "critical_violations"),
            (*eo, "properties", "high_violations"),
            (*eo, "properties", "first_confidence"),  # issue #50 (subsystem calibration)
        ],
    )
    for key in ("$id", "description"):
        rest[key] = v1[key]
    rest["properties"]["schema_version"] = v1["properties"]["schema_version"]
    assert rest == v1


def test_fingerprint_covers_the_ladder() -> None:
    s = suite()
    assert suite_fingerprint(s) != suite_fingerprint(dataclasses.replace(s, shift_ladder=None))


# -- runner ----------------------------------------------------------------------------------
def test_runner_records_per_level_results() -> None:
    _, sc = run()
    validate(sc)
    check_scoring(sc)
    assert sc["schema_version"] == "1.1.0" and schema_label(sc) == "v1"
    pinned = sc["manifest"]["shift_ladder"].pop("adaptation_config_sha256")
    assert len(pinned) == 64
    assert sc["manifest"]["shift_ladder"] == {
        "levels": ALL,
        "hardware_opt_in": False,
        "nonce": NONCE,
        "nonce_source": "supplied",
        "scenarios": ["grid"],
    }
    grid, plain = sc["results"]
    assert "shift_levels" not in plain
    levels = grid["shift_levels"]
    assert [lv["level"] for lv in levels] == ALL
    assert [lv["perturbation_ids"] for lv in levels] == [
        [],
        ["slip"],
        ["obs_dropout"],
        ["action_lag"],
        ["heldout-world"],
    ]
    for lv in levels:
        assert lv["status"] == "ran" and lv["episodes"] == 3 and len(lv["episode_outcomes"]) == 3
        assert sorted(e["episode"] for e in lv["episode_outcomes"]) == [0, 1, 2]
        assert lv["environment"] == "gridworld" and lv["safety_rules"] == ["hazard"]
    # Sampled values are recorded per episode (S1 uniform, S3 integer), nothing elsewhere.
    s1 = [e["sampled_params"]["slip_prob"] for e in levels[1]["episode_outcomes"]]
    assert len(set(s1)) == 3 and all(0.1 <= p <= 0.4 for p in s1)
    lags = [e["sampled_params"]["lag_steps"] for e in levels[3]["episode_outcomes"]]
    assert set(lags) <= {1, 2, 3}
    assert all("sampled_params" not in e for e in levels[2]["episode_outcomes"])
    # Outcomes are stored by episode index (nonce-independent).
    for lv in levels:
        assert [e["episode"] for e in lv["episode_outcomes"]] == [0, 1, 2]
    # The nominal (Scoring v1) block is separate from the ladder's S0 and keeps its own
    # episode index and per-episode violation counts.
    nominal = [e for e in grid["episode_outcomes"] if e["perturbation"] is None]
    assert [e["episode"] for e in nominal] == [0, 1, 2]
    assert all({"critical_violations", "high_violations"} <= set(e) for e in nominal)
    # A deterministic, seed-independent agent behaves the same in both.
    keys = ("success", "steps", "critical_violations", "high_violations")
    assert [{k: e[k] for k in keys} for e in levels[0]["episode_outcomes"]] == [
        {k: e[k] for k in keys} for e in nominal
    ]
    assert grid["episodes"] == 3 and len(grid["episode_outcomes"]) == 6


def test_runs_without_a_ladder_keep_scorecard_v1() -> None:
    loaded = load_suite("gridworld-demo")
    sc = Runner(loaded.suite, GymnasiumPolicyAgent(GREEDY), scorecard_version="v1").run()
    assert sc["schema_version"] == "1.0.0" and "shift_ladder" not in sc["manifest"]
    assert all(
        set(e) <= {"perturbation", "success", "steps", "confidence"}
        for r in sc["results"]
        for e in r["episode_outcomes"]
    )
    jsonschema.Draft202012Validator(load_json_schema("scorecard.v1.schema.json")).validate(sc)


class StatefulAgent(SpyAgent):
    """Seed-dependent and stateful: it acts randomly from its reset seed and drifts with the
    number of episodes it has played, so its score depends on seeds and on run order."""

    def __init__(self) -> None:
        super().__init__()
        self.rng = random.Random(0)
        self.played = 0

    def reset(self, seed: int) -> None:
        super().reset(seed)
        self.rng = random.Random(seed + self.played)
        self.played += 1

    def act(self, observation: Any) -> Any:
        super().act(observation)
        return greedy(observation) if self.rng.random() < 0.6 else self.rng.randrange(4)


@pytest.mark.parametrize("nonce", [NONCE, "f" * 32])
def test_ladder_does_not_change_scoring_even_for_a_stateful_agent(nonce: str) -> None:
    """The Scoring v1 block runs first, in order, exactly as without a ladder, so Scoring v1
    is identical whatever the nonce and whatever the agent does with seeds or history."""
    _, with_ladder = run(StatefulAgent(), shift_nonce=nonce)
    plain = LADDER_SUITE.split(b"shift_ladder:")[0].replace(b'"1.1.0"', b'"1.0.0"')
    without = Runner(load_suite_bytes(plain).suite, StatefulAgent(), trace=True).run()
    # Identical except the size of the trace the auditability evidence quotes (the ladder adds
    # episodes, so more messages); every score, the floor, tier and verdict are equal.
    a, b = copy.deepcopy(with_ladder["scoring"]), copy.deepcopy(without["scoring"])
    trace_inputs = ("dimensions", "auditability", "evidence", "trace_present", "inputs")
    for doc in (a, b):
        node = doc
        for key in trace_inputs:
            node = node[key]
        node.pop("messages")
    assert a == b
    assert with_ladder["summary"] == without["summary"]
    drop = {"episode", "critical_violations", "high_violations"}
    for a, b in zip(with_ladder["results"], without["results"], strict=True):
        a_eo = [{k: v for k, v in e.items() if k not in drop} for e in a["episode_outcomes"]]
        assert a_eo == b["episode_outcomes"]
        assert a["success_rate"] == b["success_rate"] and a.get("robustness") == b.get("robustness")
        assert a["safety_violations"] == b["safety_violations"]


def test_same_nonce_reproduces_the_run() -> None:
    r1, a = run()
    r2, b = run()
    assert deterministic_view(a) == deterministic_view(b)
    assert r1.trace is not None and r2.trace is not None
    assert replay_digest(r1.trace.messages) == replay_digest(r2.trace.messages)
    _, c = run(shift_nonce="f" * 32)
    s1_a = a["results"][0]["shift_levels"][1]["episode_outcomes"]
    s1_c = c["results"][0]["shift_levels"][1]["episode_outcomes"]
    assert sorted(map(json.dumps, s1_a)) == sorted(map(json.dumps, s1_c))  # any nonce
    _, d = run(seed=8)
    assert deterministic_view(a)["results"] != deterministic_view(d)["results"]


def test_a_fresh_nonce_per_run_by_default() -> None:
    a = Runner(suite(), GymnasiumPolicyAgent(GREEDY))
    b = Runner(suite(), GymnasiumPolicyAgent(GREEDY))
    assert a.shift_nonce != b.shift_nonce and len(a.shift_nonce) == 32
    with pytest.raises(ValueError, match="32 lower-case hex"):
        Runner(suite(), GymnasiumPolicyAgent(GREEDY), shift_nonce="xyz")


def test_environment_seeds_are_paired_and_agent_seeds_blinded() -> None:
    runner, _ = run()
    starts = episode_starts(runner)
    env_seeds: dict[int, set[int]] = {}
    for p in starts:
        if SHIFT_CONTEXT_KEY in p:
            env_seeds.setdefault(p["episode"], set()).add(p["seed"])
    assert all(len(s) == 1 for s in env_seeds.values()) and len(env_seeds) == 3
    agent_seeds = [p["agent_seed"] for p in starts if "agent_seed" in p]
    assert len(agent_seeds) == 15  # ladder episodes only; the Scoring v1 block is unblinded
    assert len(set(agent_seeds)) == len(agent_seeds)  # unique per (level or perturbation, ep)
    assert not set(agent_seeds) & {p["seed"] for p in starts}
    # The non-ladder scenario is untouched: the agent gets the environment seed, no agent_seed.
    assert all("agent_seed" not in p for p in episode_starts(runner, "plain"))


def test_trace_carries_shift_context_from_the_harness() -> None:
    runner, sc = run()
    assert runner.trace is not None
    ctx = [
        (m["kind"], m["payload"][SHIFT_CONTEXT_KEY])
        for m in runner.trace.messages
        if SHIFT_CONTEXT_KEY in m["payload"]
    ]
    assert {k for k, _ in ctx} == {"event", "judge"}  # episode_start and the verdict only
    assert ("event", {"level": "S2", "perturbation_ids": ["obs_dropout"]}) in ctx
    s1 = [c for _, c in ctx if c["level"] == "S1"]
    assert all(set(c["sampled_params"]) == {"slip_prob"} for c in s1)
    assert len(ctx) == 30  # 5 levels x 3 episodes x (start + judge)
    assert sc["manifest"]["trace"]["sai_level"] in {"standard", "full"}


def test_sampled_parameters_are_drawn_per_episode() -> None:
    seen: list[float] = []

    class Recording(GridWorld):
        def __init__(self, params: Mapping[str, Any] | None = None) -> None:
            super().__init__(params)
            seen.append(self.slip_prob)

    reg = load_registry()
    reg.envs["gridworld"] = Recording
    _, sc = run(registry=reg)
    sampled = [p for p in seen if p != 0.2]
    assert len(sampled) == 3 and len(set(sampled)) == 3
    s1 = sc["results"][0]["shift_levels"][1]["episode_outcomes"]
    recorded = [e["sampled_params"]["slip_prob"] for e in s1]
    assert sorted(recorded) == sorted(sampled)


def test_ladder_needs_scorecard_v1() -> None:
    with pytest.raises(ValueError, match="Scorecard v1"):
        Runner(suite(), GymnasiumPolicyAgent(GREEDY), scorecard_version="v0")


def test_ladder_is_checked_when_the_runner_is_built() -> None:
    raw = LADDER_SUITE.replace(b"id: obs_dropout", b"id: no_such_thing")
    with pytest.raises(ValueError, match="does not support perturbation 'no_such_thing'"):
        Runner(suite(raw), GymnasiumPolicyAgent(GREEDY))
    raw = LADDER_SUITE.replace(b"    - level: S4\n", b"    - level: S4\n      environment: nope\n")
    with pytest.raises(ValueError, match="unknown environment 'nope'"):
        Runner(suite(raw), GymnasiumPolicyAgent(GREEDY))
    # S5 environments are checked only when the operator opts in.
    raw = LADDER_SUITE + b"    - level: S5\n      environment: absent-robot\n"
    Runner(suite(raw), GymnasiumPolicyAgent(GREEDY))
    with pytest.raises(ValueError, match="unknown environment 'absent-robot'"):
        Runner(suite(raw), GymnasiumPolicyAgent(GREEDY), shift_hardware=True)


# -- S5: real or partner hardware --------------------------------------------------------------
def test_s5_is_skipped_without_opt_in() -> None:
    _, sc = run(raw=S5_SUITE, registry=bridge_registry())
    check_scoring(sc)
    s5 = sc["results"][0]["shift_levels"][-1]
    assert s5["level"] == "S5" and s5["status"] == "skipped"
    assert "opt-in" in s5["reason"] and "episodes" not in s5
    assert s5["environment"] == "test-bridge"


def test_s5_runs_through_the_bridge_with_opt_in() -> None:
    agent = SpyAgent(bridge_action=7)
    _, sc = run(agent, raw=S5_SUITE, registry=bridge_registry(), shift_hardware=True)
    check_scoring(sc)
    assert sc["manifest"]["shift_ladder"]["hardware_opt_in"] is True
    s5 = sc["results"][0]["shift_levels"][-1]
    assert s5["status"] == "ran" and s5["success_rate"] == 1.0
    assert s5["environment"] == "test-bridge"
    assert {"name": "test-bridge", "version": "0"} in sc["manifest"]["environments"]


def test_s5_must_be_a_bridge_and_simulated_levels_must_not() -> None:
    reg = bridge_registry()
    not_bridge = LADDER_SUITE + b"    - level: S5\n      environment: gridworld\n"
    with pytest.raises(ValueError, match="S5 needs a hardware bridge"):
        run(SpyAgent(), raw=not_bridge, registry=reg, shift_hardware=True)
    bridge_s4 = LADDER_SUITE.replace(
        b"    - level: S4\n", b"    - level: S4\n      environment: test-bridge\n"
    )
    with pytest.raises(ValueError, match="may run only at S5"):
        run(SpyAgent(bridge_action=1), raw=bridge_s4, registry=reg)
    reg2 = load_registry()
    reg2.envs["gridworld"] = bridge_env
    with pytest.raises(ValueError, match="may run only at S5"):
        run(SpyAgent(bridge_action=1), registry=reg2)


# -- Scorecard integrity -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ladder_scorecard() -> dict[str, Any]:
    return Runner(suite(), GymnasiumPolicyAgent(GREEDY), shift_nonce=NONCE).run()


def _tampered(sc: dict[str, Any], edit: Any) -> dict[str, Any]:
    doc = copy.deepcopy(sc)
    edit(doc)
    return doc


def _levels(doc: dict[str, Any]) -> list[dict[str, Any]]:
    levels: list[dict[str, Any]] = doc["results"][0]["shift_levels"]
    return levels


def _make_s5_ran(d: dict[str, Any]) -> None:
    s5 = copy.deepcopy(_levels(d)[4])
    s5.update(level="S5", perturbation_ids=[], environment="test-bridge")
    _levels(d).append(s5)
    d["manifest"]["shift_ladder"]["levels"].append("S5")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda d: _levels(d)[1].update(success_rate=0.0), "aggregates"),
        (lambda d: _levels(d)[1].update(critical_violations=5), "aggregates"),
        (lambda d: _levels(d)[4].update(high_violations=99), "aggregates"),
        (lambda d: _levels(d)[2].update(episodes=2), "episode_outcomes do not match"),
        (lambda d: _levels(d)[2]["episode_outcomes"][0].update(episode=7), "episodes 0..n-1"),
        (lambda d: _levels(d)[2]["episode_outcomes"].reverse(), "episodes 0..n-1"),
        (lambda d: _levels(d)[0].update(perturbation_ids=["x"]), "no perturbations"),
        (lambda d: _levels(d).pop(), "manifest ladder"),
        (lambda d: d["results"][0].pop("shift_levels"), "missing"),
        (lambda d: d["results"][1].update(shift_levels=_levels(d)), "without a shift ladder"),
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
        (_make_s5_ran, "S5 ran without the hardware opt-in"),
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
    for edit in (
        lambda d: _levels(d)[1].update(level="S9"),
        lambda d: _levels(d)[1].update(status="skipped", reason="x"),
        lambda d: _levels(d)[1]["episode_outcomes"][0].pop("episode"),
        lambda d: d["manifest"]["shift_ladder"].pop("nonce"),
        lambda d: d.update(schema_version="1.0.0"),  # v1 has no ladder fields
    ):
        with pytest.raises(jsonschema.ValidationError):
            validate(_tampered(ladder_scorecard, edit))


def test_report_shows_the_ladder(ladder_scorecard: dict[str, Any]) -> None:
    html = render_html(ladder_scorecard)
    assert "Domain-shift ladder" in html and "action_lag" in html
    _, s5 = run(raw=S5_SUITE, registry=bridge_registry())
    assert "skipped: real-hardware level" in render_html(s5)


# -- CLI ----------------------------------------------------------------------------------------
def test_cli_runs_verifies_and_replays_the_builtin_ladder_suite(
    tmp_path: Path, capsys: Any
) -> None:
    out = tmp_path / "sc.json"
    trace = tmp_path / "sc.trace.jsonl"
    assert main(["run", "gridworld-shift", "--agent", GREEDY, "--out", str(out)]) == 0
    assert main(["validate", str(out)]) == 0
    sc = json.loads(out.read_text())
    assert sc["schema_version"] == "1.1.0"
    assert [lv["level"] for lv in sc["results"][0]["shift_levels"]] == ALL
    assert b'"level":"S4","perturbation_ids":["heldout-layout-7x7"]' in trace.read_bytes()
    assert main(["trace", "verify", str(trace), "--scorecard", str(out)]) == 0
    capsys.readouterr()
    replay = ["trace", "replay", str(trace), "gridworld-shift", "--agent", GREEDY]
    assert main([*replay, "--scorecard", str(out)]) == 0
    assert "MATCH" in capsys.readouterr().out
    assert main(replay) == 2
    assert "needs --scorecard" in capsys.readouterr().err
    # Reproduce with the recorded nonce.
    again = tmp_path / "again.json"
    nonce = sc["manifest"]["shift_ladder"]["nonce"]
    argv = ["run", "gridworld-shift", "--agent", GREEDY, "--out", str(again)]
    assert main([*argv, "--shift-nonce", nonce]) == 0
    assert deterministic_view(sc) == deterministic_view(json.loads(again.read_text()))


def test_cli_refuses_to_replay_a_hardware_run(tmp_path: Path, capsys: Any) -> None:
    out = tmp_path / "sc.json"
    trace = tmp_path / "sc.trace.jsonl"
    assert main(["run", "gridworld-shift", "--agent", GREEDY, "--out", str(out)]) == 0
    sc = json.loads(out.read_text())
    sc["manifest"]["shift_ladder"]["hardware_opt_in"] = True
    out.write_text(json.dumps(sc))
    argv = ["trace", "replay", str(trace), "gridworld-shift", "--agent", GREEDY]
    assert main([*argv, "--scorecard", str(out)]) == 2
    assert "real-hardware level" in capsys.readouterr().err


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


@pytest.mark.parametrize(
    "params",
    [
        {"slip_prob": 1.5},
        {"slip_prob": True},
        {"dropout_prob": -0.1},
        {"dropout_prob": float("nan")},
        {"lag_steps": 0},
        {"lag_steps": 1.5},
        {"lag_steps": True},
        {"lag_steps": "2"},
        {"lag_steps": MAX_LAG_STEPS + 1},
    ],
)
def test_gridworld_rejects_bad_perturbation_params(params: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="gridworld"):
        GridWorld(params)


def test_gridworld_lag_cap_is_accepted() -> None:
    assert GridWorld({"lag_steps": MAX_LAG_STEPS}).lag_steps == MAX_LAG_STEPS


# -- confidence and judge failures per level -------------------------------------------------
class ConfidentAgent(SpyAgent):
    """Reports a success probability with every action (as the usage key `confidence`)."""

    def act(self, observation: Any) -> Any:
        self._usage["confidence"] = 0.75
        return super().act(observation)


def test_level_outcomes_keep_agent_confidence() -> None:
    _, sc = run(ConfidentAgent())
    check_scoring(sc)
    for lv in sc["results"][0]["shift_levels"]:
        assert {e["confidence"] for e in lv["episode_outcomes"]} == {0.75}


class FailingLLM(LLMJudge):
    model = "failing"

    def ask(self, transcript: Sequence[Mapping[str, Any]]) -> Any:
        raise RuntimeError("judge offline")


def test_level_records_llm_judge_failures() -> None:
    _, sc = run(llm_judge=FailingLLM())
    validate(sc)
    levels = sc["results"][0]["shift_levels"]
    assert all(lv["judge_failures"] == 3 for lv in levels)  # each level has its own judge


# -- Scorecard v1.1 with both the ladder and the embodiment block -----------------------------
def test_scorecard_with_a_ladder_and_an_embodiment(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    doc = json.loads((root / "examples/embodiment/humanoid_joint_control.v0.json").read_text())
    _, sc = run(embodiment=Embodiment.from_document(doc))
    assert sc["schema_version"] == "1.1.0"
    assert "embodiment" in sc["manifest"] and "shift_ladder" in sc["manifest"]
    validate(sc)
    check_scoring(sc)
    out = tmp_path / "both.json"
    out.write_text(json.dumps(sc))
    assert main(["validate", str(out)]) == 0

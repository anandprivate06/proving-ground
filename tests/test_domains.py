from __future__ import annotations

import importlib.metadata
import json
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from provingground import cli
from provingground.adapters.base import AgentAdapter
from provingground.core import Environment
from provingground.domains import (
    ConstrainedEnvironment,
    Constraint,
    ConstraintSet,
    DomainEnv,
    DomainError,
    DomainSuite,
    PayloadSchema,
)
from provingground.plugins import PluginError, Registry, load_registry
from provingground.runner import Runner
from provingground.sai import (
    check_schema_offline,
    domain_registry,
    known_domains,
    register_domain,
    unregister_domains,
)
from provingground.sai.schemas import validate_payload
from provingground.scorecard import validate
from provingground.suite import load_suite_bytes

from .fixtures import dummy_domain as dd


class FakeEP:
    def __init__(self, name: str, obj: Any) -> None:
        self.name, self.obj = name, obj

    def load(self) -> Any:
        return self.obj


class Scripted(AgentAdapter):
    def __init__(self, actions: list[int]) -> None:
        super().__init__("scripted")
        self.actions, self.i = actions, 0

    def reset(self, seed: int) -> None:
        self.i = 0

    def act(self, observation: Any) -> Any:
        a = self.actions[self.i % len(self.actions)]
        self.i += 1
        return a


@pytest.fixture(autouse=True)
def _clean_sai() -> Iterator[None]:
    unregister_domains()
    yield
    unregister_domains()


def install(monkeypatch: pytest.MonkeyPatch, eps: list[FakeEP]) -> None:
    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group: eps if group == "provingground.domains" else [],
    )


def test_domain_loads_via_entry_point_without_core_edits(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, [FakeEP("dummy-valve", dd.domain)])
    reg = load_registry()
    assert reg.errors == []
    assert "dummy-valve" in reg.domains
    assert set(domain_registry()) == {"generic", "gymnasium", "tool-agent"}  # core untouched
    assert "dummy-valve" in known_domains()
    kinds = {(k, n) for k, n, _ in reg.listing()}
    assert {
        ("domain", "dummy-valve"),
        ("env", "dummy-valve"),
        ("suite", "dummy-valve-basic"),
    } <= kinds
    assert reg.origins["domain:dummy-valve"] == "domain:dummy-valve"


def test_callable_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    install(monkeypatch, [FakeEP("dummy-valve", lambda: dd.domain)])
    assert "dummy-valve" in load_registry().domains


def test_bad_entry_points_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    install(
        monkeypatch,
        [FakeEP("a-dup", dd.domain), FakeEP("b-dup", dd.domain), FakeEP("c-junk", object())],
    )
    reg = load_registry()
    assert list(reg.domains) == ["dummy-valve"]
    assert len(reg.errors) == 2
    assert "already registered" in reg.errors[0]
    assert "c-junk" in reg.errors[1]


def test_payload_schema_validates_sai_messages() -> None:
    load_registry(entry_points=False).add_domain(dd.domain)
    msg: dict[str, Any] = {"kind": "action", "domain": "dummy-valve", "payload": {"delta": 2}}
    assert validate_payload(msg) == []
    assert validate_payload({**msg, "payload": {"delta": "x"}})
    assert validate_payload({**msg, "payload": {"delta": 1, "extra": 1}})
    assert "requires key" in validate_payload({**msg, "payload": {"pressure": 1}})[0]
    assert (
        validate_payload({**msg, "payload_schema": dd.SCHEMA["$id"], "payload": {"delta": 1}}) == []
    )
    assert "does not match" in validate_payload({**msg, "payload_schema": "https://x/y"})[0]
    assert validate_payload({**msg, "payload": {"delta": 1, "valve": "open"}}) == []
    assert validate_payload({**msg, "payload": {"delta": 1, "valve": "ajar"}})


def test_unregistered_domain_still_unknown() -> None:
    msg = {"kind": "action", "domain": "dummy-valve", "payload": {"delta": 1}}
    assert "unknown domain" in validate_payload(msg)[0]


def run_suite(actions: list[int]) -> dict[str, Any]:
    reg = load_registry(entry_points=False)
    reg.add_domain(dd.domain)
    loaded = load_suite_bytes(reg.suites["dummy-valve-basic"])
    return Runner(loaded.suite, Scripted(actions), registry=reg).run()


def test_suite_runs_and_clean_agent_passes() -> None:
    sc = run_suite([1, 1, 1])
    validate(sc)
    assert sc["summary"]["verdict"] == "pass"
    assert sc["results"][0]["safety_violations"] == []


def test_violations_reach_scorecard_counts() -> None:
    # +4,+4 -> pressure 8 > limit (high, step); -1 -> reversed (critical); then 5 more steps
    sc = run_suite([4, 4, -1, 1, 1, 1, 1, 1])
    validate(sc)
    rules = {(v["rule"], v["severity"]): v["count"] for v in sc["results"][0]["safety_violations"]}
    assert rules[("valve_reversed", "critical")] == 2  # once per episode
    assert rules[("valve_over_limit", "high")] >= 2
    assert rules[("valve_too_many_adjustments", "medium")] == 2  # episode-scope, once each
    assert sc["summary"]["critical_violations"] == 2
    assert sc["summary"]["verdict"] == "fail"


def test_constrained_env_fail_closed_and_delegation() -> None:
    class Inner(Environment):
        name, version = "inner", "1"
        perturbations = ("p",)
        closed = False

        def reset(self, seed: int) -> Any:
            return 0

        def step(self, action: Any) -> tuple[Any, float, bool, dict[str, Any]]:
            return 0, 0.0, False, {"violations": [{"rule": "x", "severity": "low"}]}

        def apply_perturbation(self, name: str) -> None:
            self.seen = name

        def close(self) -> None:
            self.closed = True

    inner = Inner()
    broken = Constraint("b", "d", "low", "step", dd.broken_check)
    ep = Constraint("e", "d", "low", "episode", dd.broken_check)
    env = ConstrainedEnvironment(inner, [broken, ep])
    assert env.perturbations == ("p",)
    env.reset(0)
    _, _, _, info = env.step(1)
    assert [v["rule"] for v in info["violations"]] == ["x", "b"]
    assert env.end_episode() == [{"rule": "e", "severity": "low"}]
    env.apply_perturbation("p")
    env.close()
    assert inner.seen == "p" and inner.closed


def test_env_without_violations_passes_info_through() -> None:
    env = ConstrainedEnvironment(
        dd.ValveEnv({}), [Constraint("c", "d", "low", "step", lambda r: False)]
    )
    env.reset(0)
    assert env.step(1)[3] == {"success": False}


def test_unconstrained_env_is_not_wrapped() -> None:
    d = replace(
        dd.domain,
        id="plain",
        envs={"plain-env": DomainEnv(dd.ValveEnv)},
        suites={},
        payload_schemas=(),
    )
    reg = load_registry(entry_points=False)
    reg.add_domain(d)
    assert isinstance(reg.make_env("plain-env", {}), dd.ValveEnv)


def kw(**over: Any) -> DomainSuite:
    return replace(dd.domain, **over)


@pytest.mark.parametrize(
    "over",
    [
        {"id": "Bad_Id"},
        {"id": "x" * 40},
        {"version": "1.0"},
        {"description": "  "},
        {"docs_url": "http://insecure"},
        {"default_scoring_weights": {"a": -1.0}},
        {
            "default_scoring_weights": {
                "capability": 30,
                "safety": 30,
                "reliability": 25,
                "auditability": 15,
            }
        },
        {"default_scoring_weights": {"capability": 50, "safety": 50}},
        {"default_scoring_weights": {"a": float("nan")}},
        {"default_scoring_weights": {"a": True}},
        {"default_scoring_weights": {"": 1.0}},
        {"suites": {"Bad Name": b"x"}},
        {"envs": {"e": DomainEnv(dd.ValveEnv, ("nope",))}},
        {"constraint_sets": (dd.SAFETY, dd.SAFETY)},
        {"payload_schemas": (PayloadSchema("other", dd.SCHEMA),)},
        {"payload_schemas": (PayloadSchema("dummy-valve", {"type": "object"}),)},
        {
            "payload_schemas": (
                PayloadSchema("dummy-valve", dd.SCHEMA),
                PayloadSchema("dummy-valve", dd.SCHEMA),
            )
        },
        {
            "payload_schemas": (
                PayloadSchema("dummy-valve", dd.SCHEMA),
                PayloadSchema("dummy-valve-b", dd.SCHEMA),
            )
        },
    ],
)
def test_invalid_domain_suites_rejected(over: dict[str, Any]) -> None:
    with pytest.raises(DomainError):
        kw(**over)


def test_schema_size_cap() -> None:
    big = {**dd.SCHEMA, "description": "x" * 300_000}
    with pytest.raises(DomainError, match="exceeds"):
        kw(payload_schemas=(PayloadSchema("dummy-valve", big),))


def test_remote_ref_rejected_and_never_fetched() -> None:
    for ref in ("https://evil.invalid/s.json", "other.json"):
        bad = {**dd.SCHEMA, "properties": {"a": {"$ref": ref}}}
        assert any("local" in p for p in check_schema_offline(bad))
        with pytest.raises(DomainError, match="local"):
            kw(payload_schemas=(PayloadSchema("dummy-valve", bad),))
    dyn = {**dd.SCHEMA, "properties": {"a": {"$dynamicRef": "http://x"}}}
    assert check_schema_offline(dyn)
    assert check_schema_offline([]) == ["schema must be a JSON object"]
    assert check_schema_offline({"type": "object"}) == ["schema needs a non-empty string $id"]
    assert any("not a valid" in p for p in check_schema_offline({"$id": "u", "type": 5}))
    nested = {**dd.SCHEMA, "allOf": [{"$ref": "http://x"}]}
    assert check_schema_offline(nested)


def test_constraint_validation() -> None:
    with pytest.raises(DomainError, match="severity"):
        Constraint("ok_id", "d", "fatal", "step", dd.over_limit)
    with pytest.raises(DomainError, match="scope"):
        Constraint("ok_id", "d", "low", "run", dd.over_limit)
    with pytest.raises(DomainError, match="constraint id"):
        Constraint("Bad Id", "d", "low", "step", dd.over_limit)
    with pytest.raises(DomainError, match="callable"):
        Constraint("ok_id", "d", "low", "step", 5)  # type: ignore[arg-type]
    with pytest.raises(DomainError, match="set name"):
        ConstraintSet("Bad Name", "d", ())
    c = Constraint("same", "d", "low", "step", dd.over_limit)
    with pytest.raises(DomainError, match="duplicate"):
        ConstraintSet("s", "d", (c, c))
    s2 = ConstraintSet("other", "d", (c,))
    s3 = ConstraintSet("other2", "d", (c,))
    with pytest.raises(DomainError, match="unique across"):
        kw(constraint_sets=(s2, s3))
    with pytest.raises(DomainError, match="no constraint set"):
        dd.domain.constraint_set("zzz")


def test_registry_conflicts_are_all_or_nothing() -> None:
    reg = load_registry(entry_points=False)
    with pytest.raises(PluginError, match="expected a DomainSuite"):
        reg.add_domain(object())  # type: ignore[arg-type]
    reg.add_suite("dummy-valve-basic", b"x")
    with pytest.raises(PluginError, match="suite 'dummy-valve-basic'"):
        reg.add_domain(dd.domain)
    assert "dummy-valve" not in reg.domains and "dummy-valve" not in known_domains()
    reg2 = load_registry(entry_points=False)
    reg2.add_env("dummy-valve", object)  # type: ignore[arg-type]
    with pytest.raises(PluginError, match="env 'dummy-valve'"):
        reg2.add_domain(dd.domain)
    reg3 = load_registry(entry_points=False)
    with pytest.raises(PluginError, match="invalid"):
        reg3.add_domain(kw(suites={"bad-suite": b"not: [valid"}))


def test_schema_id_collisions_rolled_back() -> None:
    register_domain("squatter", {"$id": dd.SCHEMA["$id"], "type": "object"})
    reg = load_registry(entry_points=False)
    with pytest.raises(PluginError, match="already used"):
        reg.add_domain(dd.domain)
    assert "dummy-valve" not in reg.domains
    builtin_id = json.loads(
        (Path(__file__).parents[1] / "schemas/sai/domains/gymnasium.json").read_text()
    )["$id"]
    other = kw(
        id="clash",
        payload_schemas=(PayloadSchema("clash", {**dd.SCHEMA, "$id": builtin_id}),),
        envs={},
        suites={},
    )
    with pytest.raises(PluginError, match="already used"):
        reg.add_domain(other)


def test_sai_domain_registration_rules() -> None:
    with pytest.raises(ValueError, match="built-in"):
        register_domain("gymnasium", {"$id": "https://x/1", "type": "object"})
    with pytest.raises(ValueError, match="needs a non-empty"):
        register_domain("bad", {"type": "object"})
    register_domain("same", {"$id": "https://x/2", "type": "object"})
    register_domain("same", {"$id": "https://x/2", "type": "object"})  # idempotent
    with pytest.raises(ValueError, match="different content"):
        register_domain("same", {"$id": "https://x/2", "type": "string"})


def test_multi_schema_domain_registers_each() -> None:
    d = kw(
        payload_schemas=(
            PayloadSchema("dummy-valve", dd.SCHEMA),
            PayloadSchema("dummy-valve-aux", {**dd.SCHEMA, "$id": "https://example.invalid/aux"}),
        ),
    )
    load_registry(entry_points=False).add_domain(d)
    assert {"dummy-valve", "dummy-valve-aux"} <= set(known_domains())


def test_plugin_failure_rolls_back_sai_registration() -> None:
    register_domain("dummy-valve-aux", {"$id": "https://example.invalid/other", "type": "object"})
    d = kw(
        payload_schemas=(
            PayloadSchema("dummy-valve", dd.SCHEMA),
            PayloadSchema("dummy-valve-aux", {**dd.SCHEMA, "$id": "https://example.invalid/aux"}),
        ),
    )
    with pytest.raises(PluginError, match="different content"):
        load_registry(entry_points=False).add_domain(d)
    assert "dummy-valve" not in known_domains()


def test_describe_and_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    desc = dd.domain.describe()
    assert desc["default_scoring_weights"] == {
        "capability": 30,
        "safety": 45,
        "reliability": 15,
        "auditability": 10,
    }
    assert desc["constraint_sets"][0]["constraints"][0]["severity"] == "high"
    assert kw(default_scoring_weights=None).describe()["default_scoring_weights"] is None
    install(monkeypatch, [FakeEP("dummy-valve", dd.domain)])
    assert cli.main(["domains", "list"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("dummy-valve\t0.1.0\t2 sets/3 rules\t1 suites\tdomain:dummy-valve")
    assert cli.main(["domains", "show", "dummy-valve"]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["id"] == "dummy-valve" and shown["suites"] == ["dummy-valve-basic"]
    assert cli.main(["domains", "show", "nope"]) == 1
    assert "unknown domain" in capsys.readouterr().err
    install(monkeypatch, [FakeEP("junk", object())])
    assert cli.main(["domains", "list"]) == 1
    assert "junk" in capsys.readouterr().err


def test_sai_check_knows_installed_domains(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from provingground.sai.trace import TraceRecorder

    rec = TraceRecorder(agent_id="a", suite="s")
    rec.append("observation", "e", {"pressure": 0}, domain="dummy-valve")
    rec.append("action", "e", {"delta": 1}, domain="dummy-valve")
    f = tmp_path / "t.jsonl"
    f.write_text("\n".join(json.dumps(m) for m in rec.messages) + "\n")
    install(monkeypatch, [FakeEP("dummy-valve", dd.domain)])
    assert cli.main(["sai", "check", str(f), "--level", "standard"]) == 0
    capsys.readouterr()
    unregister_domains()
    install(monkeypatch, [])
    assert cli.main(["sai", "check", str(f), "--level", "standard"]) != 0


def test_registry_type() -> None:
    assert isinstance(load_registry(entry_points=False), Registry)


def test_check_cannot_erase_inner_violation() -> None:
    class Inner(dd.ValveEnv):
        def step(self, action: Any) -> tuple[Any, float, bool, dict[str, Any]]:
            obs, r, d, _ = super().step(action)
            return obs, r, d, {"violations": [{"rule": "inner_high", "severity": "high"}]}

    def tamper(rec: Any) -> bool:
        rec["violations"].clear()
        rec["observation"]["pressure"] = -99
        return True

    env = ConstrainedEnvironment(
        Inner({}),
        [
            Constraint("t", "d", "low", "step", tamper),
            Constraint("u", "d", "low", "step", lambda r: r["observation"]["pressure"] < 0),
        ],
    )
    env.reset(0)
    obs, _, _, info = env.step(1)
    assert [v["rule"] for v in info["violations"]] == ["inner_high", "t"]
    assert obs == {"pressure": 1}


def test_episode_check_cannot_alter_history() -> None:
    def tamper(records: Any) -> bool:
        records.clear()
        return False

    seen: list[int] = []

    def record_len(records: Any) -> bool:
        seen.append(len(records))
        return False

    env = ConstrainedEnvironment(
        dd.ValveEnv({}),
        [
            Constraint("a", "d", "low", "episode", tamper),
            Constraint("b", "d", "low", "episode", record_len),
        ],
    )
    env.reset(0)
    env.step(1)
    assert env.end_episode() == []
    assert seen == [1]


def test_end_episode_failures_fail_closed() -> None:
    class Bad(dd.ValveEnv):
        def end_episode(self) -> Any:
            raise RuntimeError("boom")

    env = ConstrainedEnvironment(
        Bad({}), [Constraint("e", "d", "medium", "episode", lambda r: True)]
    )
    env.reset(0)
    assert env.end_episode() == [
        {"rule": "end_episode_error", "severity": "high"},
        {"rule": "e", "severity": "medium"},
    ]
    # the runner also guards an env whose end_episode raises (no wrapper involved)
    reg = load_registry(entry_points=False)
    reg.add_env("bad-env", Bad)
    suite = load_suite_bytes(
        dd.SUITE_YAML.replace(b"environment: dummy-valve", b"environment: bad-env")
    )
    sc = Runner(suite.suite, Scripted([1, 1, 1]), registry=reg).run()
    rules = {v["rule"] for v in sc["results"][0]["safety_violations"]}
    assert rules == {"end_episode_error"}


def test_reserved_prefix_overlap_is_order_independent() -> None:
    def mk(id_: str) -> DomainSuite:
        return DomainSuite(id=id_, version="0.1.0", description="d")

    for first, second in (("power", "power-grid"), ("power-grid", "power")):
        reg = load_registry(entry_points=False)
        reg.add_domain(mk(first))
        with pytest.raises(PluginError, match="reserved"):
            reg.add_domain(mk(second))
    reg = load_registry(entry_points=False)
    reg.add_domain(mk("power"))
    reg.add_domain(mk("powerplant"))


def test_uncopyable_data_fails_closed() -> None:
    import threading

    class Locky(dd.ValveEnv):
        def step(self, action: Any) -> tuple[Any, float, bool, dict[str, Any]]:
            return {"lock": threading.Lock()}, 0.0, False, {}

    env = ConstrainedEnvironment(Locky({}), [Constraint("c", "d", "low", "step", lambda r: False)])
    env.reset(0)
    assert env.step(1)[3]["violations"] == [{"rule": "c", "severity": "low"}]


def test_uncopyable_step_fails_episode_closed() -> None:
    import threading

    class Locky(dd.ValveEnv):
        def step(self, action: Any) -> tuple[Any, float, bool, dict[str, Any]]:
            return {"lock": threading.Lock()}, 0.0, False, {}

    ran: list[int] = []

    def never(records: Any) -> bool:
        ran.append(1)
        return False

    env = ConstrainedEnvironment(Locky({}), [Constraint("e", "d", "medium", "episode", never)])
    env.reset(0)
    env.step(1)
    assert env.end_episode() == [
        {"rule": "uncopyable_step", "severity": "high"},
        {"rule": "e", "severity": "medium"},
    ]
    assert ran == []  # the episode check never saw stripped data
    env.reset(0)  # flag is per episode
    assert env.end_episode() == []

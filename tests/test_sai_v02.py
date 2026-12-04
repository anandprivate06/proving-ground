"""SAI v0.2: world-model extension, harness-only shift_context, SAI-WM conformance."""

from __future__ import annotations

import copy
import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.base import AgentAdapter
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.http_agent import HTTPAgent
from provingground.cli import main
from provingground.core import Action, Observation
from provingground.runner import Runner
from provingground.sai import (
    ALL_LEVELS,
    LEVELS,
    WM_LEVEL,
    check_file,
    check_stream,
    kit,
    load_message_schema,
    sanitize_agent_extension,
    validate_envelope,
    validate_message,
    validate_world_model,
)
from provingground.sai.trace import TraceRecorder, verify_trace
from provingground.scorecard import validate
from provingground.scoring.compute import check_scoring
from provingground.suite import load_suite, load_suite_bytes
from provingground.worker import ProcessAgent

from .shift_helpers import GREEDY, LEAK_SUITE, NONCE, greedy

ROOT = Path(__file__).resolve().parents[1]
SAI = ROOT / "tests" / "fixtures" / "sai"
TS = ROOT / "sdk" / "ts" / "test" / "fixtures"
GYM = "https://proving.vexlari.tech/schema/sai/domains/gymnasium.json"

WM = {
    "predicted_outcome": {"schema_ref": GYM, "payload": {"observation": [1, 0]}},
    "prediction_horizon_ms": 100,
    "model_uncertainty": 0.2,
    "adaptation_state": {"online_updates": 2, "mode": "online"},
}


def _msgs(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (SAI / f"{name}.jsonl").read_text().splitlines()]


def _check(name: str) -> Any:
    with open(SAI / f"{name}.jsonl", "rb") as fh:
        return check_file(fh)


# -- schemas --------------------------------------------------------------------------------
def test_v02_schema_loads_and_v01_is_the_default() -> None:
    assert load_message_schema()["properties"]["sai_version"] == {"const": "0.1"}
    v02 = load_message_schema("0.2")
    assert v02["properties"]["sai_version"] == {"const": "0.2"}
    assert v02["$id"].endswith("/sai/v0.2/message.json")
    with pytest.raises(KeyError, match="unknown SAI version"):
        load_message_schema("9.9")
    assert LEVELS == ("basic", "standard", "full") and ALL_LEVELS == (*LEVELS, WM_LEVEL)


V01_FIXTURES = {
    "basic_valid": "standard",
    "standard_valid": "standard",
    "full_valid": "full",
    "full_fail_unpaired": "standard",
    "standard_fail_timestamps": "basic",
    "invalid_envelope": None,
}


@pytest.mark.parametrize(("name", "level"), V01_FIXTURES.items())
def test_v01_fixtures_still_validate_unchanged(name: str, level: str | None) -> None:
    report = _check(name)
    assert report.level == level
    assert report.versions in ((), ("0.1",))
    assert not report.sai_wm
    for msg in _msgs(name):
        assert validate_envelope(msg) == validate_message(msg)


def test_v01_messages_stay_v01_and_v02_ones_are_not_v01() -> None:
    good = _msgs("basic_valid")[0]
    assert validate_message(good) == validate_envelope(good) == []
    v02 = _msgs("v02_wm_valid")[1]
    assert validate_envelope(v02) == []
    assert validate_message(v02)  # the v0.1 validator is unchanged and rejects v0.2
    assert validate_envelope({**good, "sai_version": "0.3"})


V02_MATRIX = {
    # fixture: (level, sai_wm, wm error codes)
    "v02_wm_valid": ("full", True, []),
    "v02_wm_missing_prediction": ("full", False, ["wm-prediction"]),
    "v02_wm_v01_action": ("full", False, ["wm-version"]),
    "v02_wm_bad_prediction_payload": ("full", False, ["wm-prediction-payload"]),
    "v02_agent_shift_context": (None, False, []),
}


@pytest.mark.parametrize(("name", "expected"), V02_MATRIX.items())
def test_sai_wm_conformance_matrix(name: str, expected: tuple[Any, bool, list[str]]) -> None:
    level, wm, codes = expected
    report = _check(name)
    assert report.level == level
    assert report.sai_wm is wm and report.passes(WM_LEVEL) is wm
    assert [e.code for e in report.wm_errors] == codes
    for lvl in LEVELS:
        assert report.passes(lvl) == (
            level is not None and LEVELS.index(level) >= LEVELS.index(lvl)
        )
    shown = report.errors_up_to(WM_LEVEL)
    assert {e.code for e in shown} >= set(codes)
    assert all(e.level != "full" for e in shown)


def test_agent_written_shift_context_is_an_envelope_error() -> None:
    report = _check("v02_agent_shift_context")
    assert any(
        e.code == "envelope" and "shift_context: harness-only" in e.message for e in report.errors
    )


def _variant(edit: Any, line: int = 1) -> list[str]:
    msgs = _msgs("v02_wm_valid")
    edit(msgs[line])
    return validate_envelope(msgs[line])


@pytest.mark.parametrize(
    ("edit", "line", "fragment"),
    [
        (lambda m: m.update(world_model={**WM, "model_uncertainty": 1.5}), 1, "model_uncertainty"),
        (lambda m: m.update(world_model={**WM, "extra": 1}), 1, "extra"),
        (lambda m: m.update(world_model={}), 1, "world_model"),
        (
            lambda m: m.update(
                world_model={**WM, "adaptation_state": {"online_updates": 0, "mode": "x"}}
            ),
            1,
            "mode",
        ),
        (
            lambda m: m.update(
                world_model={**WM, "adaptation_state": {"online_updates": -1, "mode": "online"}}
            ),
            1,
            "online_updates",
        ),
        (
            lambda m: m.update(world_model={**WM, "predicted_outcome": {"payload": {}}}),
            1,
            "schema_ref",
        ),
        (
            lambda m: m.update(world_model={**WM, "prediction_horizon_ms": -1}),
            1,
            "prediction_horizon_ms",
        ),
        (lambda m: m.update(escalation_flag="yes"), 1, "escalation_flag"),
        (lambda m: m.update(world_model=WM), 0, "agent fields"),
        (lambda m: m.update(escalation_flag=True), 0, "agent fields"),
        (lambda m: m["shift_context"].update(level="S9"), 0, "level"),
        (lambda m: m["shift_context"].update(extra=1), 0, "extra"),
        (lambda m: m.update(shift_context={"level": "S1"}), 0, "perturbation_ids"),
        (lambda m: m["shift_context"].update(sampled_params=[1]), 0, "sampled_params"),
    ],
)
def test_v02_envelope_rejections(edit: Any, line: int, fragment: str) -> None:
    problems = _variant(edit, line)
    assert problems and any(fragment in p for p in problems), problems


def test_unknown_prediction_schema_is_opaque_and_never_fetched() -> None:
    msgs = _msgs("v02_wm_valid")
    for m in msgs:
        if "world_model" in m:
            m["world_model"]["predicted_outcome"] = {
                "schema_ref": "https://example.invalid/vendor/next-state.json",
                "payload": {"anything": "goes"},
            }
    report = check_stream(msgs)
    assert report.sai_wm and report.level == "full"


def test_sampled_params_in_shift_context_are_accepted() -> None:
    msgs = _msgs("v02_wm_valid")
    msgs[0]["shift_context"]["sampled_params"] = {"slip_prob": 0.2}
    assert validate_envelope(msgs[0]) == []


# -- agent fields: sanitising and recording ------------------------------------------------------
def test_sanitize_agent_extension() -> None:
    ok, rejected = sanitize_agent_extension(
        {
            "world_model": WM,
            "escalation_flag": True,
            "shift_context": {"level": "S0", "perturbation_ids": []},
            "other": 1,
        }
    )
    assert ok == {"world_model": WM, "escalation_flag": True}
    assert [r[0] for r in rejected] == ["other", "shift_context"]
    assert "harness-only" in dict(rejected)["shift_context"]
    ok, rejected = sanitize_agent_extension(
        {"world_model": {"model_uncertainty": 2}, "escalation_flag": 1}
    )
    assert ok == {} and {r[0] for r in rejected} == {"world_model", "escalation_flag"}
    assert validate_world_model(WM) == [] and validate_world_model({"bad": 1})


class WorldModelAgent(AgentAdapter):
    """A greedy gridworld agent that reports a world-model block every step and also tries to
    set its own shift_context (which the harness must reject)."""

    adapter = "plugin"

    def __init__(self, extra: dict[str, Any] | None = None) -> None:
        super().__init__("wm-agent", "wm-agent")
        self.extra = (
            extra
            if extra is not None
            else {"shift_context": {"level": "S0", "perturbation_ids": []}}
        )

    def act(self, observation: Observation) -> Action:
        action = greedy(observation)
        pos = list(observation["position"])
        self._set_sai_extension(
            {
                "world_model": {
                    "predicted_outcome": {"schema_ref": GYM, "payload": {"observation": pos}},
                    "model_uncertainty": 0.3,
                    "adaptation_state": {"online_updates": 0, "mode": "frozen"},
                },
                "escalation_flag": False,
                **self.extra,
            }
        )
        return action


def test_harness_rejects_agent_shift_context_and_writes_its_own() -> None:
    runner = Runner(
        load_suite_bytes(LEAK_SUITE).suite, WorldModelAgent(), trace=True, shift_nonce=NONCE
    )
    sc = runner.run()
    assert runner.trace is not None
    msgs = runner.trace.messages
    acts = [m for m in msgs if m["kind"] == "action"]
    assert acts and all("shift_context" not in m for m in acts)
    assert all(
        m["sai_version"] == "0.2" and m["world_model"]["model_uncertainty"] == 0.3 for m in acts
    )
    rejected = [m for m in msgs if m["payload"].get("event") == "agent_field_rejected"]
    assert rejected and {m["payload"]["field"] for m in rejected} == {"shift_context"}
    # Harness messages of ladder episodes carry the harness's own context in the envelope.
    levels = {m["shift_context"]["level"] for m in msgs if "shift_context" in m}
    assert levels == {"S0", "S1", "S2", "S3", "S4"}
    s1 = [m for m in msgs if m.get("shift_context", {}).get("level") == "S1"]
    assert all("sampled_params" in m["shift_context"] for m in s1)
    # The trace conforms (Full, SAI-WM), the chain verifies and the Scorecard records it.
    report = check_stream(msgs)
    assert report.level == "full" and report.sai_wm
    assert sc["manifest"]["trace"]["sai_wm"] is True
    assert sc["schema_version"] == "1.1.0"
    validate(sc)
    check_scoring(sc)
    result = verify_trace(io.BytesIO(runner.trace.to_bytes()), sc)
    assert result.ok and result.sai_wm is True


def test_invalid_agent_world_model_is_dropped_and_logged() -> None:
    agent = WorldModelAgent({"world_model": {"model_uncertainty": 7}, "escalation_flag": "no"})
    runner = Runner(load_suite("gridworld-demo").suite, agent, trace=True, scorecard_version="v1")
    sc = runner.run()
    assert runner.trace is not None
    msgs = runner.trace.messages
    acts = [m for m in msgs if m["kind"] == "action"]
    assert all("world_model" not in m and "escalation_flag" not in m for m in acts)
    fields = {
        m["payload"]["field"] for m in msgs if m["payload"].get("event") == "agent_field_rejected"
    }
    assert fields == {"world_model", "escalation_flag"}
    assert sc["schema_version"] == "1.0.0" and "sai_wm" not in sc["manifest"]["trace"]


def test_world_model_agent_without_ladder_gets_scorecard_v1_1() -> None:
    agent = WorldModelAgent({})
    runner = Runner(load_suite("gridworld-demo").suite, agent, trace=True, scorecard_version="v1")
    sc = runner.run()
    assert sc["schema_version"] == "1.1.0" and sc["manifest"]["trace"]["sai_wm"] is True
    validate(sc)
    check_scoring(sc)
    v0 = Runner(load_suite("gridworld-demo").suite, WorldModelAgent({}), trace=True).run()
    assert v0["schema_version"] == "0.1.0" and "sai_wm" not in v0["manifest"]["trace"]
    validate(v0)


def test_plain_runs_still_write_v01_traces() -> None:
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent

    runner = Runner(load_suite("gridworld-demo").suite, GymnasiumPolicyAgent(GREEDY), trace=True)
    sc = runner.run()
    assert runner.trace is not None
    assert {m["sai_version"] for m in runner.trace.messages} == {"0.1"}
    assert "sai_wm" not in sc["manifest"]["trace"]


def test_http_agent_reply_fields(json_server: Any) -> None:
    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        if "reset" in body:
            return {}
        obs = body["observation"]
        return {
            "action": greedy(obs),
            "world_model": {
                "predicted_outcome": {
                    "schema_ref": GYM,
                    "payload": {"observation": obs["position"]},
                },
                "model_uncertainty": 0.5,
            },
            "escalation_flag": True,
            "shift_context": {"level": "S4", "perturbation_ids": ["fake"]},
        }

    runner = Runner(load_suite_bytes(LEAK_SUITE).suite, HTTPAgent(json_server(handler)), trace=True)
    runner.run()
    assert runner.trace is not None
    msgs = runner.trace.messages
    acts = [m for m in msgs if m["kind"] == "action"]
    assert all(m["escalation_flag"] is True and "shift_context" not in m for m in acts)
    assert not any(m.get("shift_context", {}).get("perturbation_ids") == ["fake"] for m in msgs)


def test_gymnasium_policy_and_worker_sai_extension(tmp_path: Path) -> None:
    agent_file = tmp_path / "wm_agent.py"
    agent_file.write_text(
        "LAST = {}\n"
        "def act(obs):\n"
        "    LAST['pos'] = obs['position']\n"
        "    (x, y), (gx, gy) = obs['position'], obs['goal']\n"
        "    return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0\n"
        "def sai_extension():\n"
        f"    return {{'world_model': {{'predicted_outcome': {{'schema_ref': {GYM!r}, "
        "'payload': {'observation': LAST['pos']}}, 'model_uncertainty': 0.1}, "
        "'shift_context': {'level': 'S0', 'perturbation_ids': []}}\n"
    )
    for agent in (
        GymnasiumPolicyAgent(str(agent_file)),
        ProcessAgent(
            [sys.executable, "-m", "provingground.worker", str(agent_file)], str(agent_file)
        ),
    ):
        try:
            runner = Runner(load_suite("gridworld-demo").suite, agent, trace=True, episodes=1)
            runner.run()
        finally:
            agent.close()
        assert runner.trace is not None
        msgs = runner.trace.messages
        acts = [m for m in msgs if m["kind"] == "action"]
        assert acts and all(m["world_model"]["model_uncertainty"] == 0.1 for m in acts)
        assert check_stream(msgs).sai_wm
        assert any(m["payload"].get("field") == "shift_context" for m in msgs)


def test_adapters_without_extension_report_nothing() -> None:
    agent = GymnasiumPolicyAgent(GREEDY)
    agent.act({"position": [0, 0], "goal": [1, 1]})
    assert agent.sai_extension() == {}

    class Legacy:  # an adapter object predating v0.2 (no sai_extension at all)
        pass

    from provingground.runner import _agent_extension

    assert _agent_extension(Legacy()) == {}


# -- hash chain ------------------------------------------------------------------------------
def test_recorder_v02_chain_and_tamper_detection() -> None:
    rec = TraceRecorder(
        agent_id="a", trace_id="33333333-3333-4333-8333-333333333333", sai_version="0.2"
    )
    rec.append(
        "observation",
        "e",
        {"observation": [0]},
        shift_context={"level": "S1", "perturbation_ids": ["p"]},
    )
    rec.append("action", "e", {"action": 1}, metrics={"t": 1}, world_model=WM, escalation_flag=True)
    rec.append("judge", "e", {"success": True})
    data = rec.to_bytes()
    result = verify_trace(io.BytesIO(data))
    assert result.ok and result.sai_wm is True and result.to_dict()["sai_wm"] is True
    assert {m["sai_version"] for m in rec.messages} == {"0.2"}
    assert (
        rec.messages[0]["prev_hash"]
        == TraceRecorder(agent_id="a", trace_id="33333333-3333-4333-8333-333333333333").head
    )  # same genesis rule as v0.1
    tampered = data.replace(b'"model_uncertainty":0.2', b'"model_uncertainty":0.9')
    assert tampered != data
    codes = {e.code for e in verify_trace(io.BytesIO(tampered)).errors}
    assert "hash-mismatch" in codes
    summary = rec.summary()
    assert summary["sai_wm"] is True
    bad = {"manifest": {"trace": {**summary, "sai_wm": False}}}
    assert "wm-mismatch" in {e.code for e in verify_trace(io.BytesIO(data), bad).errors}
    with pytest.raises(ValueError, match="sai_version"):
        TraceRecorder(agent_id="a", sai_version="0.9")


def test_v01_recorder_upgrades_only_messages_with_v02_fields() -> None:
    rec = TraceRecorder(agent_id="a")
    rec.append("observation", "e", {"observation": [0]})
    rec.append("action", "e", {"action": 1}, escalation_flag=False)
    assert [m["sai_version"] for m in rec.messages] == ["0.1", "0.2"]
    assert verify_trace(io.BytesIO(rec.to_bytes())).ok
    plain = TraceRecorder(agent_id="a")
    plain.append("observation", "e", {"observation": [0]})
    assert "sai_wm" not in plain.summary()
    assert "sai_wm" not in verify_trace(io.BytesIO(plain.to_bytes())).to_dict()


def test_ts_sdk_v02_fixture_verifies_in_python() -> None:
    data = (TS / "ts-trace-v02.jsonl").read_bytes()
    expected = json.loads((TS / "ts-trace-v02.expected.json").read_text())
    result = verify_trace(io.BytesIO(data))
    assert result.ok and result.sai_wm is True
    assert {"head": result.head, "count": result.count, "sha256": result.sha256} == expected
    report = kit.build_report(data, requested_level="wm", require_chain=True)
    assert report["passed"] and report["sai_wm"] and report["sai_version"] == "0.2"


# -- CLI and kit -----------------------------------------------------------------------------
def test_cli_sai_check_wm(capsys: Any) -> None:
    good, bad = str(SAI / "v02_wm_valid.jsonl"), str(SAI / "v02_wm_missing_prediction.jsonl")
    assert main(["sai", "check", good, "--level", "wm"]) == 0
    assert "SAI-WM: met" in capsys.readouterr().out
    assert main(["sai", "check", bad, "--level", "wm"]) == 1
    out = capsys.readouterr().out
    assert "SAI-WM: not met" in out and "wm-prediction" in out
    assert main(["sai", "check", bad, "--level", "full"]) == 0
    capsys.readouterr()
    assert main(["sai", "check", bad, "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["sai_wm"] is False and doc["wm_errors"][0]["code"] == "wm-prediction"
    # v0.1 streams: no SAI-WM line unless asked for.
    assert main(["sai", "check", str(SAI / "full_valid.jsonl")]) == 0
    assert "SAI-WM" not in capsys.readouterr().out


def test_kit_reports_sai_wm(tmp_path: Path, capsys: Any) -> None:
    data = (SAI / "v02_wm_valid.jsonl").read_bytes()
    rep = kit.build_report(data, requested_level="wm")
    assert rep["passed"] and rep["sai_wm"] and rep["sai_version"] == "0.2"
    assert rep["levels"] == {"basic": True, "standard": True, "full": True}
    html = kit.render_html(rep)
    assert "SAI-WM (world model)" in html and "SAI v0.2 conformance report" in html
    miss = kit.build_report(
        (SAI / "v02_wm_missing_prediction.jsonl").read_bytes(), requested_level="wm"
    )
    assert not miss["passed"] and miss["conformance"]["wm_errors"]
    assert "wm-prediction" in kit.render_html(miss)
    v01 = kit.build_report((SAI / "full_valid.jsonl").read_bytes())
    assert v01["sai_version"] == "0.1" and "SAI-WM" not in kit.render_html(v01)
    out = tmp_path / "r.json"
    argv = [
        "sai",
        "conformance",
        str(SAI / "v02_wm_valid.jsonl"),
        "--level",
        "wm",
        "--json",
        str(out),
    ]
    assert main(argv) == 0
    assert json.loads(out.read_text())["sai_wm"] is True
    with pytest.raises(ValueError, match="unknown level"):
        kit.build_report(data, requested_level="nope")


# -- review hardening ------------------------------------------------------------------------
def test_unhashable_kind_or_level_never_crashes(tmp_path: Path, capsys: Any) -> None:
    path = SAI / "v02_unhashable_fields.jsonl"
    report = _check("v02_unhashable_fields")
    assert report.level is None
    assert sum(e.code == "envelope" for e in report.errors) >= 5
    assert report.messages == 5
    assert main(["sai", "check", str(path)]) == 1
    rep = kit.build_report(path.read_bytes())
    assert not rep["passed"]
    assert verify_trace(io.BytesIO(path.read_bytes())).errors  # no exception


def test_sanitize_normalises_then_rejects_non_finite_and_oversized() -> None:
    np = pytest.importorskip("numpy")
    ok, rejected = sanitize_agent_extension(
        {"world_model": {"model_uncertainty": np.float32(0.25)}, "escalation_flag": np.bool_(True)}
    )
    assert ok == {"world_model": {"model_uncertainty": 0.25}, "escalation_flag": True}
    assert type(ok["world_model"]["model_uncertainty"]) is float and not rejected
    for bad in (
        {"model_uncertainty": float("nan")},
        {"prediction_horizon_ms": float("inf")},
        {"model_uncertainty": np.float32("nan")},
    ):
        ok, rejected = sanitize_agent_extension({"world_model": bad})
        assert ok == {} and rejected and rejected[0][0] == "world_model"
    big = {"predicted_outcome": {"schema_ref": GYM, "payload": {"blob": "x" * 300_000}}}
    ok, rejected = sanitize_agent_extension({"world_model": big})
    assert ok == {} and "cap" in rejected[0][1]
    ok, _ = sanitize_agent_extension({"world_model": big}, max_world_model_bytes=10**6)
    assert "world_model" in ok
    from provingground.sai.conformance import MAX_LINE_BYTES
    from provingground.sai.schemas import WORLD_MODEL_MAX_BYTES

    assert WORLD_MODEL_MAX_BYTES == MAX_LINE_BYTES // 4


def test_recorder_enforces_placement_and_values_at_write_time() -> None:
    rec = TraceRecorder(agent_id="a")
    sc = {"level": "S1", "perturbation_ids": []}
    for kind in ("action", "tool_call"):
        with pytest.raises(ValueError, match="harness-only"):
            rec.append(kind, "e", {}, shift_context=sc)
    with pytest.raises(ValueError, match="only on action"):
        rec.append("observation", "e", {}, world_model=WM)
    with pytest.raises(ValueError, match="only on action"):
        rec.append("judge", "e", {}, escalation_flag=True)
    with pytest.raises(ValueError):
        rec.append("action", "e", {}, world_model={"model_uncertainty": float("nan")})
    with pytest.raises(ValueError, match="boolean"):
        rec.append("action", "e", {}, escalation_flag=1)  # type: ignore[arg-type]
    assert rec.messages == []


def test_recorder_drops_an_oversized_world_model_first() -> None:
    rec = TraceRecorder(agent_id="a", sai_version="0.2")
    huge = {"predicted_outcome": {"schema_ref": GYM, "payload": {"blob": "x" * 1_100_000}}}
    rec.append("observation", "e", {"observation": [0]})
    rec.append("action", "e", {"action": 1}, metrics={"t": 1}, world_model=huge)
    act, event = rec.messages[1], rec.messages[2]
    assert "world_model" not in act and act["payload"] == {"action": 1}
    assert event["payload"]["event"] == "world_model_dropped"
    assert event["payload"]["original_bytes"] > 1_048_576
    assert verify_trace(io.BytesIO(rec.to_bytes())).ok
    assert check_stream(rec.messages).level == "full"


def test_world_model_run_budget_is_spent_once(monkeypatch: Any) -> None:
    import provingground.runner as runner_mod

    monkeypatch.setattr(runner_mod, "WORLD_MODEL_RUN_BUDGET_BYTES", 2000)
    runner = Runner(load_suite("gridworld-demo").suite, WorldModelAgent({}), trace=True, episodes=1)
    runner.run()
    assert runner.trace is not None
    msgs = runner.trace.messages
    with_wm = [m for m in msgs if m["kind"] == "action" and "world_model" in m]
    without = [m for m in msgs if m["kind"] == "action" and "world_model" not in m]
    assert with_wm and without
    logged = [m for m in msgs if m["payload"].get("field") == "world_model"]
    assert len(logged) == 1 and "budget" in logged[0]["payload"]["reason"]


def test_worker_bad_values_are_dropped_and_logged_not_fatal(tmp_path: Path) -> None:
    agent_file = tmp_path / "nan_agent.py"
    agent_file.write_text(
        "def act(obs):\n"
        "    (x, y), (gx, gy) = obs['position'], obs['goal']\n"
        "    return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0\n"
        "def sai_extension():\n"
        "    return {'world_model': {'model_uncertainty': float('nan')}, 'escalation_flag': True}\n"
    )
    agent = ProcessAgent(
        [sys.executable, "-m", "provingground.worker", str(agent_file)], str(agent_file)
    )
    try:
        runner = Runner(load_suite("gridworld-demo").suite, agent, trace=True, episodes=1)
        sc = runner.run()
    finally:
        agent.close()
    assert runner.trace is not None
    msgs = runner.trace.messages
    assert not any(m["payload"].get("event") == "agent_error" for m in msgs)
    acts = [m for m in msgs if m["kind"] == "action"]
    assert all("world_model" not in m and m["escalation_flag"] is True for m in acts)
    assert any(m["payload"].get("field") == "world_model" for m in msgs)
    assert check_stream(msgs).level in {"standard", "full"}
    assert sc["summary"]["verdict"] in {"pass", "fail", "inconclusive"}


def test_broken_sai_extension_is_logged_not_fatal(tmp_path: Path) -> None:
    agent_file = tmp_path / "broken.py"
    agent_file.write_text(
        "def act(obs):\n    return 1\ndef sai_extension():\n    raise RuntimeError('boom')\n"
    )
    runner = Runner(
        load_suite("gridworld-demo").suite,
        GymnasiumPolicyAgent(str(agent_file)),
        trace=True,
        episodes=1,
    )
    runner.run()
    assert runner.trace is not None
    fields = {m["payload"].get("field") for m in runner.trace.messages}
    assert "sai_extension_error" in fields


def test_v01_streams_report_no_sai_wm(capsys: Any) -> None:
    v01 = _check("full_valid")
    assert "sai_wm" not in v01.to_dict() and "wm_errors" not in v01.to_dict()
    assert main(["sai", "check", str(SAI / "full_valid.jsonl"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "sai_wm" not in doc and "wm_errors" not in doc
    assert main(["sai", "check", str(SAI / "full_valid.jsonl"), "--json", "--level", "wm"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["sai_wm"] is False and doc["wm_errors"][0]["code"] == "wm-version"
    rep = kit.build_report((SAI / "full_valid.jsonl").read_bytes())
    assert "sai_wm" not in rep and "wm_errors" not in rep["conformance"]
    rep = kit.build_report((SAI / "full_valid.jsonl").read_bytes(), requested_level="wm")
    assert rep["sai_wm"] is False and not rep["passed"]


def test_kit_flags_harness_fields_in_vendor_traces() -> None:
    rep = kit.build_report((SAI / "v02_wm_valid.jsonl").read_bytes())
    assert rep["harness_fields"]["shift_context_messages"] == 3
    assert "self-asserted" in kit.render_html(rep)
    assert "harness_fields" not in kit.build_report((SAI / "full_valid.jsonl").read_bytes())


def test_sampled_params_values_are_bounded() -> None:
    msgs = _msgs("v02_wm_valid")
    for bad in ({"k": "x" * 300}, {"k": {"nested": 1}}, {"k": [[[1]]]}, {"k": list(range(65))}):
        m = copy.deepcopy(msgs[0])
        m["shift_context"]["sampled_params"] = bad
        assert validate_envelope(m), bad
    for good in ({"k": 0.5}, {"k": "cube"}, {"k": [[1, 2], [3, 4]]}, {"k": None}):
        m = copy.deepcopy(msgs[0])
        m["shift_context"]["sampled_params"] = good
        assert validate_envelope(m) == [], good


def test_trace_verify_requires_the_sai_wm_claim_in_v1_1() -> None:
    rec = TraceRecorder(agent_id="a", sai_version="0.2")
    rec.append(
        "observation",
        "e",
        {"observation": [0]},
        shift_context={"level": "S0", "perturbation_ids": []},
    )
    rec.append("action", "e", {"action": 1}, metrics={"t": 1}, world_model=WM)
    summary = {k: v for k, v in rec.summary().items() if k != "sai_wm"}
    v11 = {"schema_version": "1.1.0", "manifest": {"trace": summary}}
    codes = {e.code for e in verify_trace(io.BytesIO(rec.to_bytes()), v11).errors}
    assert "wm-claim-missing" in codes
    v1 = {"schema_version": "1.0.0", "manifest": {"trace": summary}}
    assert verify_trace(io.BytesIO(rec.to_bytes()), v1).ok


def test_unhashable_kind_with_agent_fields_never_crashes(capsys: Any) -> None:
    """Full-schema fallback path: a list/object kind together with escalation_flag or
    world_model must give envelope errors, not a TypeError."""
    from provingground.sai.schemas import validate_envelope as ve

    lines = (SAI / "v02_unhashable_fields.jsonl").read_text().splitlines()[3:]
    for line in lines:
        msg = json.loads(line)
        assert "escalation_flag" in msg or "world_model" in msg
        assert ve(msg)  # errors, no exception
    assert main(["sai", "check", str(SAI / "v02_unhashable_fields.jsonl"), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["level"] is None


SAMPLE_SUITE = """
suite_schema_version: "1.1.0"
name: sample-bounds
version: "0.1.0"
seed: 1
scenarios:
  - {name: grid, environment: gridworld, episodes: 2, max_steps: 20, params: {size: 4}}
shift_ladder:
  levels:
    - level: S0
    - level: S4
      perturbations:
        - id: layout
          kind: params
          params: {hazards: {"$sample": {choice: CHOICE}}}
"""


@pytest.mark.parametrize(
    "choice",
    ['[{"a": 1}]', '["' + "x" * 300 + '"]', "[[[[1, 1]]]]", "[" + ",".join(["1"] * 65) + "]"],
)
def test_suite_choice_values_use_the_shared_sample_value_bounds(choice: str) -> None:
    from provingground.suite import SuiteError

    with pytest.raises(SuiteError, match=r"sample|choice|shift_ladder"):
        load_suite_bytes(SAMPLE_SUITE.replace("CHOICE", choice).encode())


def test_shift_parser_rejects_bad_choice_items_with_a_clear_error() -> None:
    from provingground.shift import ShiftLadderError, parse_shift_ladder

    data = {
        "levels": [
            {"level": "S0"},
            {
                "level": "S1",
                "perturbations": [
                    {"id": "p", "params": {"k": {"$sample": {"choice": [{"a": 1}]}}}}
                ],
            },
        ]
    }
    with pytest.raises(ShiftLadderError, match=r"choice\[0\] must be a scalar"):
        parse_shift_ladder(data)


def test_one_shared_sample_value_definition() -> None:
    from provingground.schemas import load_json_schema

    suite = load_json_schema("suite.v1.1.schema.json")["$defs"]["sample_value"]
    assert suite == load_message_schema("0.2")["$defs"]["sample_value"]


def test_a_valid_choice_ladder_trace_stays_standard() -> None:
    raw = SAMPLE_SUITE.replace("CHOICE", "[[[1, 1]], [[2, 2], [1, 2]]]").encode()
    runner = Runner(load_suite_bytes(raw).suite, GymnasiumPolicyAgent(GREEDY), trace=True)
    sc = runner.run()
    assert runner.trace is not None
    report = check_stream(runner.trace.messages)
    assert report.level in {"standard", "full"} and not report.errors
    assert sc["manifest"]["trace"]["sai_level"] in {"standard", "full"}
    sampled = [
        m["shift_context"]["sampled_params"]
        for m in runner.trace.messages
        if "sampled_params" in m.get("shift_context", {})
    ]
    assert sampled and all(s["hazards"] in ([[1, 1]], [[2, 2], [1, 2]]) for s in sampled)

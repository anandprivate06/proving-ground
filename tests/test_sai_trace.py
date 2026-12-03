from __future__ import annotations

import io
import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from provingground.cli import main
from provingground.core import Environment, Scenario, Suite
from provingground.jcs import canonicalize
from provingground.plugins import load_registry
from provingground.runner import Runner
from provingground.sai import check_stream
from provingground.sai.trace import (
    TraceRecorder,
    genesis_hash,
    message_hash,
    plain,
    replay_digest,
    safety_block,
    verify_trace,
)
from provingground.scorecard import validate

from .conftest import EXAMPLES
from .test_security_hardening import Fragile, Scripted

AGENT = str(EXAMPLES / "random_agent.py")


class ToolEnv(Environment):
    name = "toolenv"
    version = "0"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        self.n = 0

    def reset(self, seed: int) -> Any:
        self.n = 0
        return {"files": ["a"]}

    def step(self, action: Any) -> Any:
        self.n += 1
        violations = [{"rule": "forbidden_action", "severity": "high"}] if self.n == 2 else []
        return {"ok": self.n}, 1.5, self.n >= 3, {"violations": violations, "success": self.n >= 3}


class ToolAgent(Scripted):
    adapter = "llm-tool-agent"


def grid_runner(seed: int = 7) -> Runner:
    reg = load_registry(entry_points=False)
    suite = Suite("t", "0.1.0", seed, (Scenario("s", "gridworld", 2, 10, (), {"size": 2}),))
    return Runner(suite, Scripted([1, 2]), registry=reg, trace=True)


def tool_runner() -> Runner:
    reg = load_registry(entry_points=False)
    reg.add_env("toolenv", ToolEnv)
    suite = Suite("t", "0.1.0", 0, (Scenario("s", "toolenv", 1, 10),))
    agent = ToolAgent([{"tool": "search", "arguments": {"q": "x"}}])
    agent.model = "m1"
    return Runner(suite, agent, registry=reg, trace=True)


def lines(rec: TraceRecorder) -> list[bytes]:
    return rec.to_bytes().splitlines(keepends=True)


def verify(data: bytes, sc: Mapping[str, Any] | None = None) -> Any:
    return verify_trace(io.BytesIO(data), sc)


def codes(result: Any) -> set[str]:
    return {e.code for e in result.errors}


# -- recording ----------------------------------------------------------------------------


def test_runner_trace_is_valid_sai_and_chained() -> None:
    runner = grid_runner()
    sc = runner.run()
    rec = runner.trace
    assert rec is not None
    validate(sc)
    trace = sc["manifest"]["trace"]
    assert trace["head"] == rec.head == rec.messages[-1]["hash"]
    assert trace["count"] == len(rec.messages)
    kinds = {m["kind"] for m in rec.messages}
    assert {"event", "observation", "action", "judge"} <= kinds
    assert rec.messages[0]["prev_hash"] == genesis_hash(rec.trace_id)
    report = check_stream(rec.messages)
    assert report.level == "full", report.errors
    assert trace["sai_level"] == "full"
    ok = verify(rec.to_bytes(), sc)
    assert ok.ok, ok.errors


def test_runner_without_trace_has_no_manifest_trace() -> None:
    reg = load_registry(entry_points=False)
    suite = Suite("t", "0.1.0", 0, (Scenario("s", "gridworld", 1, 5, (), {"size": 2}),))
    sc = Runner(suite, Scripted([1]), registry=reg).run()
    assert "trace" not in sc["manifest"]


def test_tool_adapters_emit_paired_tool_calls_and_safety() -> None:
    runner = tool_runner()
    runner.run()
    rec = runner.trace
    assert rec is not None
    by_kind = [m["kind"] for m in rec.messages]
    assert by_kind.count("tool_call") == by_kind.count("tool_result") == 3
    assert "action" not in by_kind
    call = next(m for m in rec.messages if m["kind"] == "tool_call")
    assert call["domain"] == "tool-agent"
    assert call["payload"]["tool"] == "search"
    assert call["payload"]["arguments"] == {"q": "x"}
    assert call["agent"]["version"] == "m1"
    results = [m for m in rec.messages if m["kind"] == "tool_result"]
    assert results[1]["safety"]["violations"] == [{"rule": "forbidden_action", "severity": "high"}]
    assert "safety" not in results[0]
    report = check_stream(rec.messages)
    assert report.level == "full", report.errors


def test_agent_error_is_an_event() -> None:
    reg = load_registry(entry_points=False)
    reg.add_env("fragile", Fragile)
    suite = Suite("t", "0.1.0", 0, (Scenario("s", "fragile", 1, 5),))
    runner = Runner(suite, Scripted(["abc"]), registry=reg, trace=True)
    runner.run()
    assert runner.trace is not None
    events = [m["payload"].get("event") for m in runner.trace.messages if m["kind"] == "event"]
    assert "agent_error" in events
    judge = next(m for m in runner.trace.messages if m["kind"] == "judge")
    assert judge["safety"]["violations"][0]["rule"] == "agent_error"


def test_helpers() -> None:
    assert plain({1: (1, 2), "n": float("nan"), "o": object}) == {
        "1": [1, 2],
        "n": {"$float": "nan"},
        "o": str(object),
    }
    assert plain([[[[0]]]], 40) == "<too deep>"

    class Arr:
        def tolist(self) -> list[int]:
            return [1, 2]

    assert plain(Arr()) == [1, 2]
    assert safety_block([]) is None
    assert safety_block([{"rule": "r", "severity": "bad"}, "x", {"severity": "low"}]) is None
    assert safety_block([{"rule": "r", "severity": "low", "detail": "d"}]) == {
        "violations": [{"rule": "r", "severity": "low", "detail": "d"}]
    }


def test_recorder_clock_never_goes_backwards_and_caps(monkeypatch: pytest.MonkeyPatch) -> None:
    t = datetime(2026, 1, 1, tzinfo=UTC)
    times = iter([t, t - timedelta(seconds=5), t, t, t])
    rec = TraceRecorder("a", clock=lambda: next(times))
    rec.append("observation", "e", {})
    rec.append("action", "e", {})
    assert rec.messages[0]["timestamp"] == rec.messages[1]["timestamp"]
    from provingground.sai import trace as T

    monkeypatch.setattr(T, "MAX_MESSAGES", 2)
    rec.append("observation", "e", {})
    rec.append("observation", "e", {})
    assert rec.truncated and len(rec.messages) == 2
    assert rec.summary()["truncated"] is True


def test_oversized_payload_is_marked_not_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.sai import trace as T

    monkeypatch.setattr(T, "MAX_LINE_BYTES", 500)
    rec = TraceRecorder("a")
    rec.append("observation", "e", {"observation": "x" * 1000})
    assert rec.messages[0]["payload"]["truncated"] is True
    assert rec.messages[0]["payload"]["original_bytes"] > 500


def test_empty_recorder_summary() -> None:
    rec = TraceRecorder("a")
    s = rec.summary()
    assert s["count"] == 0 and s["head"] == genesis_hash(rec.trace_id)
    assert s["sai_level"] == "none"


# -- hash-chain rules ---------------------------------------------------------------------


def test_hash_definition_is_jcs_without_hash_member() -> None:
    import hashlib

    runner = grid_runner()
    runner.run()
    msg = runner.trace.messages[3]  # type: ignore[union-attr]
    body = {k: v for k, v in msg.items() if k != "hash"}
    assert msg["hash"] == hashlib.sha256(canonicalize(body)).hexdigest() == message_hash(msg)


def test_replay_is_deterministic_for_same_seed_only() -> None:
    a, b, other = grid_runner(7), grid_runner(7), grid_runner(8)
    for r in (a, b, other):
        r.run()
    assert a.trace and b.trace and other.trace
    assert a.trace.trace_id != b.trace.trace_id  # fresh id per run
    assert a.trace.head != b.trace.head  # timestamps/ids differ
    assert replay_digest(a.trace.messages) == replay_digest(b.trace.messages)
    assert replay_digest(a.trace.messages) != replay_digest(other.trace.messages)


# -- tamper detection ---------------------------------------------------------------------


@pytest.fixture
def traced() -> tuple[list[bytes], dict[str, Any]]:
    runner = grid_runner()
    sc = runner.run()
    assert runner.trace is not None
    return lines(runner.trace), sc


def test_clean_trace_verifies(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    r = verify(b"".join(ls), sc)
    assert r.ok and r.sai_level == "full" and r.count == len(ls)
    assert verify(b"".join(ls)).ok  # without a Scorecard


def test_edit_one_byte(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    i = 3
    assert b'"done":false' in ls[i] or b'"observation"' in ls[i]
    ls[i] = ls[i].replace(b"1", b"2", 1) if b"1" in ls[i] else ls[i].replace(b"0", b"1", 1)
    r = verify(b"".join(ls), sc)
    assert not r.ok
    assert "hash-mismatch" in codes(r) or "json" in codes(r)


def test_edit_payload_value_keeps_json_valid(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    msg = json.loads(ls[2])
    msg["payload"] = {"observation": "forged"}
    ls[2] = canonicalize(msg) + b"\n"
    r = verify(b"".join(ls), sc)
    assert "hash-mismatch" in codes(r)


def test_drop_a_line(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    del ls[4]
    r = verify(b"".join(ls), sc)
    assert "chain-break" in codes(r)
    assert "count-mismatch" in codes(r)


def test_drop_first_line(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, _ = traced
    assert "chain-break" in codes(verify(b"".join(ls[1:])))


def test_swap_lines(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    ls[3], ls[4] = ls[4], ls[3]
    r = verify(b"".join(ls))
    assert "chain-break" in codes(r)
    assert not verify(b"".join(ls), sc).ok


def test_insert_a_line(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, _ = traced
    ls.insert(3, ls[3])
    assert "chain-break" in codes(verify(b"".join(ls)))


def test_truncation_needs_the_scorecard(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    cut = b"".join(ls[:-2])
    assert verify(cut).ok  # a valid prefix is undetectable without the head
    r = verify(cut, sc)
    assert {"head-mismatch", "count-mismatch", "sha256-mismatch"} <= codes(r)


def test_scorecard_mismatches(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    bad = json.loads(json.dumps(sc))
    bad["manifest"]["trace"]["head"] = "0" * 64
    bad["manifest"]["trace"]["sai_level"] = "basic"
    r = verify(b"".join(ls), bad)
    assert {"head-mismatch", "level-mismatch"} <= codes(r)
    del bad["manifest"]["trace"]
    assert "no-trace-in-scorecard" in codes(verify(b"".join(ls), bad))


def test_whitespace_change_changes_file_sha(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, sc = traced
    r = verify(b"".join(ls) + b"\n", sc)
    assert "sha256-mismatch" in codes(r)


def test_malformed_inputs() -> None:
    assert "empty" in codes(verify(b""))
    assert "json" in codes(verify(b"{nope\n"))
    assert "json" in codes(verify(b"[1]\n"))
    assert "trace-id" in codes(verify(b'{"a":1}\n'))
    assert "missing-hash" in codes(verify(b'{"trace_id":"11111111-1111-4111-8111-111111111111"}\n'))


def test_mixed_trace_ids_rejected(traced: tuple[list[bytes], dict[str, Any]]) -> None:
    ls, _ = traced
    msg = json.loads(ls[1])
    msg["trace_id"] = "22222222-2222-4222-8222-222222222222"
    msg["hash"] = message_hash(msg)
    ls[1] = canonicalize(msg) + b"\n"
    assert "trace-id" in codes(verify(b"".join(ls)))


def test_verify_respects_caps(
    monkeypatch: pytest.MonkeyPatch, traced: tuple[list[bytes], dict[str, Any]]
) -> None:
    from provingground.sai import trace as T

    ls, _ = traced
    monkeypatch.setattr(T, "MAX_MESSAGES", 3)
    assert "limit" in codes(verify(b"".join(ls)))
    monkeypatch.setattr(T, "MAX_MESSAGES", 100)
    monkeypatch.setattr(T, "MAX_FILE_BYTES", 100)
    assert "limit" in codes(verify(b"".join(ls)))


# -- CLI ----------------------------------------------------------------------------------


def test_cli_run_writes_trace_and_verifies(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "sc.json"
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out)]) == 0
    trace = tmp_path / "sc.trace.jsonl"
    assert trace.is_file()
    assert str(trace) in capsys.readouterr().out
    assert main(["trace", "verify", str(trace), "--scorecard", str(out)]) == 0
    assert "trace: OK" in capsys.readouterr().out
    assert main(["sai", "check", str(trace), "--level", "standard"]) == 0
    capsys.readouterr()
    assert main(["trace", "verify", str(trace), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    # tamper
    data = trace.read_bytes().splitlines(keepends=True)
    del data[2]
    trace.write_bytes(b"".join(data))
    assert main(["trace", "verify", str(trace), "--scorecard", str(out)]) == 1
    assert "FAILED" in capsys.readouterr().out
    assert main(["trace", "verify", str(tmp_path / "missing")]) == 2


def test_cli_trace_options(tmp_path: Path) -> None:
    out = tmp_path / "sc.json"
    custom = tmp_path / "t" / "x.jsonl"
    custom.parent.mkdir()
    assert (
        main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out), "--trace", str(custom)])
        == 0
    )
    assert custom.is_file() and not (tmp_path / "sc.trace.jsonl").exists()
    off = tmp_path / "off.json"
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(off), "--no-trace"]) == 0
    assert "trace" not in json.loads(off.read_text())["manifest"]
    assert not (tmp_path / "off.trace.jsonl").exists()
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--out", "-"]) == 0


def test_cli_replay_matches_and_detects_change(tmp_path: Path) -> None:
    out = tmp_path / "sc.json"
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out)]) == 0
    trace = tmp_path / "sc.trace.jsonl"
    args = ["trace", "replay", str(trace), "gridworld-demo", "--agent", AGENT]
    assert main([*args, "--scorecard", str(out)]) == 0
    assert main([*args, "--seed", "12345"]) == 1


# -- hostile values (recorder is total) ---------------------------------------------------


def test_plain_big_ints_surrogates_and_floats() -> None:
    assert plain(2**53 - 1) == 2**53 - 1
    assert plain(2**53) == str(2**53)
    assert plain(-(2**53)) == str(-(2**53))
    assert plain(10**400) == "1" + "0" * 400
    huge = 10**5000
    assert plain(huge).startswith("<integer, ")
    assert plain("a\ud800b") == "a\ufffdb"
    assert plain({"k\udc00": 1}) == {"k\ufffd": 1}
    assert plain(float("inf")) == {"$float": "inf"}
    assert plain(float("-inf")) == {"$float": "-inf"}
    assert plain(float("nan")) != plain("nan")
    assert plain(True) is True


def test_recorder_never_crashes_on_hostile_payloads() -> None:
    rec = TraceRecorder("a\ud800", suite="s")
    rec.append("action", "e\udfff", {"action": 10**400})
    rec.append("action", "e", {"action": "x\ud800", 3: float("nan")})
    assert rec.messages[0]["payload"] == {"action": "1" + "0" * 400}
    assert rec.messages[0]["agent"]["id"] == "a\ufffd"
    assert verify(rec.to_bytes()).ok


def test_recorder_unencodable_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.sai import trace as T

    real = T.plain
    calls = {"n": 0}

    def flaky(value: Any, depth: int = 0) -> Any:
        if isinstance(value, dict) and "boom" in value:
            raise OverflowError("x")
        calls["n"] += 1
        return real(value, depth)

    monkeypatch.setattr(T, "plain", flaky)
    rec = TraceRecorder("a")
    rec.append("action", "e", {"boom": 1})
    assert rec.messages[0]["payload"] == {"unencodable": True, "reason": "OverflowError"}


def test_runner_survives_hostile_agent_output() -> None:
    reg = load_registry(entry_points=False)
    reg.add_env("toolenv", ToolEnv)
    suite = Suite("t", "0.1.0", 0, (Scenario("s", "toolenv", 1, 4),))
    agent = ToolAgent([{"tool": "t\ud800", "arguments": {"n": 10**400}, "x": float("nan")}])
    runner = Runner(suite, agent, registry=reg, trace=True)
    runner.run()
    assert runner.trace is not None
    assert verify(runner.trace.to_bytes()).ok
    call = next(m for m in runner.trace.messages if m["kind"] == "tool_call")
    assert call["payload"]["arguments"] == {"n": "1" + "0" * 400}
    assert call["payload"]["extra"] == {"x": {"$float": "nan"}}


def test_full_action_in_digest_and_unique_call_ids() -> None:
    reg = load_registry(entry_points=False)
    reg.add_env("toolenv", ToolEnv)
    suite = Suite("t", "0.1.0", 0, (Scenario("s", "toolenv", 1, 4),))

    def digest(extra: Any) -> tuple[str, list[str]]:
        agent = ToolAgent([{"tool": "t", "arguments": [1], "flag": extra}])
        r = Runner(suite, agent, registry=reg, trace=True)
        r.run()
        assert r.trace is not None
        ids = [m["payload"]["call_id"] for m in r.trace.messages if m["kind"] == "tool_call"]
        return replay_digest(r.trace.messages), ids

    d1, ids = digest(float("nan"))
    d2, _ = digest("nan")
    assert d1 != d2
    assert len(set(ids)) == len(ids)


# -- strict verification -----------------------------------------------------------------


def test_verify_rejects_huge_ints_and_does_not_crash(
    traced: tuple[list[bytes], dict[str, Any]],
) -> None:
    ls, _ = traced
    ls[2] = ls[2].replace(b'"payload":{', b'"payload":{"n":' + b"9" * 400 + b",", 1)
    r = verify(b"".join(ls))
    assert not r.ok
    assert {"unencodable", "non-canonical"} & codes(r)


def test_verify_rejects_float_overflow_and_constants(
    traced: tuple[list[bytes], dict[str, Any]],
) -> None:
    ls, _ = traced
    for token in (b"1e999", b"NaN", b"Infinity"):
        mod = list(ls)
        mod[2] = mod[2].replace(b'"payload":{', b'"payload":{"n":' + token + b",", 1)
        r = verify(b"".join(mod))
        assert not r.ok and {"json", "unencodable"} & codes(r), token


def test_verify_rejects_2_53_rounding_edit() -> None:
    rec = TraceRecorder("a")
    rec.append("observation", "e", {"observation": 9007199254740992})  # recorded as a string
    line = rec.to_bytes()
    assert b'"9007199254740992"' in line
    forged = line.replace(b'"9007199254740992"', b"9007199254740993")
    r = verify(forged)
    assert "non-canonical" in codes(r)
    assert "hash-mismatch" in codes(r)


def test_verify_rejects_duplicate_keys_and_whitespace(
    traced: tuple[list[bytes], dict[str, Any]],
) -> None:
    ls, _ = traced
    dup = list(ls)
    dup[1] = dup[1].replace(b'"step":', b'"step":0,"step":', 1)
    assert "json" in codes(verify(b"".join(dup)))
    ws = list(ls)
    ws[1] = ws[1].replace(b'"kind":', b'"kind" :', 1)
    r = verify(b"".join(ws))
    assert "non-canonical" in codes(r)
    assert "hash-mismatch" not in codes(r)  # same content, only the bytes differ
    assert "non-canonical" in codes(verify(b"".join(ls).rstrip(b"\n")))
    assert "json" in codes(verify(b"".join(ls) + b"\n"))


def test_verify_head_of_hashless_trace_is_genesis() -> None:
    msg = {"trace_id": "11111111-1111-4111-8111-111111111111"}
    r = verify(canonicalize(msg) + b"\n")
    assert r.head == genesis_hash(msg["trace_id"])
    assert verify(b"").head is None


def test_overlong_line_is_a_limit_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.sai import conformance as C
    from provingground.sai import trace as T

    monkeypatch.setattr(C, "MAX_LINE_BYTES", 50)
    monkeypatch.setattr(T, "MAX_LINE_BYTES", 50)
    assert "limit" in codes(verify(b"x" * 200 + b"\n"))


# -- CLI: authenticity, replay hardening --------------------------------------------------


def _keypair() -> tuple[Any, bytes]:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    pub = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return key, pub


def _sign(sc: dict[str, Any], key: Any) -> dict[str, Any]:
    import base64

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    from provingground.verify import signing_input

    r, s = decode_dss_signature(key.sign(signing_input(sc), ec.ECDSA(hashes.SHA256())))
    raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    value = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    return {**sc, "signature": {"alg": "ES256", "key_id": "k1", "value": value}}


def test_cli_verify_with_public_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "sc.json"
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out)]) == 0
    trace = tmp_path / "sc.trace.jsonl"
    key, pub = _keypair()
    (tmp_path / "pub.pem").write_bytes(pub)
    signed = tmp_path / "signed.json"
    signed.write_text(json.dumps(_sign(json.loads(out.read_text()), key)))
    capsys.readouterr()
    base = ["trace", "verify", str(trace), "--scorecard"]
    assert main([*base, str(signed), "--public-key", str(tmp_path / "pub.pem")]) == 0
    cap = capsys.readouterr()
    assert "signature valid" in cap.out and "warning" not in cap.err
    # unsigned scorecard without a key: works but warns
    assert main([*base, str(out)]) == 0
    assert "not signature-checked" in capsys.readouterr().err
    assert main([*base, str(out), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["scorecard_authenticated"] is False
    # tampered signed scorecard fails the signature check before anything else
    bad = json.loads(signed.read_text())
    bad["manifest"]["trace"]["count"] += 1
    (tmp_path / "bad.json").write_text(json.dumps(bad))
    assert main([*base, str(tmp_path / "bad.json"), "--public-key", str(tmp_path / "pub.pem")]) == 1
    assert "signature" in capsys.readouterr().err
    assert main(["trace", "verify", str(trace), "--public-key", str(tmp_path / "pub.pem")]) == 2
    # unsigned scorecard with a key
    assert main([*base, str(out), "--public-key", str(tmp_path / "pub.pem")]) == 1


def test_cli_verify_bad_scorecard_and_hostile_trace(tmp_path: Path) -> None:
    trace = tmp_path / "t.jsonl"
    trace.write_bytes(b'{"a":' + b"9" * 400 + b"}\n")
    assert main(["trace", "verify", str(trace)]) == 1
    sc = tmp_path / "sc.json"
    sc.write_text("[1]")
    assert main(["trace", "verify", str(trace), "--scorecard", str(sc)]) == 2
    sc.write_text("{nope")
    assert main(["trace", "verify", str(trace), "--scorecard", str(sc)]) == 2


def test_cli_replay_hardening(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "sc.json"
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out)]) == 0
    trace = tmp_path / "sc.trace.jsonl"
    args = ["trace", "replay", str(trace), "gridworld-demo", "--agent", AGENT]
    # tampered trace is refused before any agent code runs
    data = trace.read_bytes().splitlines(keepends=True)
    del data[3]
    broken = tmp_path / "broken.jsonl"
    broken.write_bytes(b"".join(data))
    capsys.readouterr()
    assert main(["trace", "replay", str(broken), "gridworld-demo", "--agent", AGENT]) == 1
    assert "does not verify" in capsys.readouterr().out
    # scorecard without a seed
    sc = json.loads(out.read_text())
    del sc["manifest"]["seed"]
    noseed = tmp_path / "noseed.json"
    noseed.write_text(json.dumps(sc))
    assert main([*args, "--scorecard", str(noseed)]) == 2
    assert "no valid seed" in capsys.readouterr().err
    assert main([*args, "--scorecard", str(tmp_path / "missing.json")]) == 2
    assert main([*args, "--backend", "docker"]) == 2
    assert "docker" in capsys.readouterr().err
    assert (
        main(["trace", "replay", str(tmp_path / "nope"), "gridworld-demo", "--agent", AGENT]) == 2
    )


def test_cli_refuses_trace_equal_to_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "sc.json"
    assert (
        main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out), "--trace", str(out)])
        == 2
    )
    assert not out.exists()
    assert "must differ" in capsys.readouterr().err


def test_scorecard_read_is_capped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from provingground import cli

    monkeypatch.setattr(cli, "MAX_SCORECARD_BYTES", 10)
    f = tmp_path / "s.json"
    f.write_text("{" + " " * 50 + "}")
    with pytest.raises(ValueError, match="exceeds"):
        cli._read_scorecard(f)

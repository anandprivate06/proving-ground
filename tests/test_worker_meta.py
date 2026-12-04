"""Worker protocol v2: world-model metadata from an isolated agent (backwards compatible)."""

from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from provingground import cli
from provingground.adapters.base import AgentError
from provingground.adapters.world_model import WorldModelFileAdapter
from provingground.backends import docker as dk
from provingground.runner import Runner, deterministic_view
from provingground.scorecard import validate
from provingground.suite import load_suite
from provingground.worker import (
    MAX_PAYLOAD_BYTES,
    MAX_VECTOR,
    PROTOCOL_VERSION,
    ProcessAgent,
    ProcessWorldModelAgent,
    serve,
)

from .conftest import EXAMPLES

TOY = EXAMPLES / "toy_world_model_agent.py"
WM_CMD = [sys.executable, "-m", "provingground.worker", "--mode", "world-model"]


def _wm(path: Path, **kw: Any) -> ProcessWorldModelAgent:
    return ProcessWorldModelAgent([*WM_CMD, str(path)], str(path), **kw)


def _fake_worker(tmp_path: Path, act_reply: str, extra: str = "") -> Path:
    """A hand-written worker that answers the handshake and replies to act as scripted."""
    script = tmp_path / "fake_worker.py"
    script.write_text(
        "import json, sys\n"
        f"{extra}\n"
        "G = {'n': 0}\n"
        "for line in sys.stdin:\n"
        "    req = json.loads(line)\n"
        "    if req['op'] == 'reset':\n"
        "        G['n'] = 0\n"
        "    if req['op'] == 'hello':\n"
        "        out = {'id': req['id'], 'ok': True, 'protocol': 2, 'mode': 'world-model'}\n"
        "    elif req['op'] == 'act':\n"
        "        n = G['n']; G['n'] += 1\n"
        f"        out = {{'id': req['id'], 'ok': True, 'action': 1, **({act_reply})}}\n"
        "    else:\n"
        "        out = {'id': req['id'], 'ok': True}\n"
        "    sys.stdout.write(json.dumps(out) + '\\n'); sys.stdout.flush()\n"
    )
    return script


def _host(script: Path, **kw: Any) -> ProcessWorldModelAgent:
    return ProcessWorldModelAgent([sys.executable, str(script)], str(script), timeout=10, **kw)


# -- the happy path --------------------------------------------------------------------------
def test_world_model_agent_runs_isolated_and_matches_in_process() -> None:
    loaded = load_suite("gridworld-demo")
    isolated = _wm(TOY)
    try:
        sc = Runner(loaded.suite, isolated, suite_hash=loaded.sha256, episodes=3).run()
        validate(sc)
        assert sc["agent"]["adapter"] == "plugin" and sc["agent"]["name"] == "toy_world_model_agent"
        remote_log = isolated.export_prediction_log()
    finally:
        isolated.close()
    local = WorldModelFileAdapter(str(TOY))
    sc_local = Runner(loaded.suite, local, suite_hash=loaded.sha256, episodes=3).run()
    strip = ("source", "vectors_kept")  # host-added markers; the numbers must be identical
    stripped = [{k: v for k, v in r.items() if k not in strip} for r in remote_log]
    assert remote_log and stripped == local.export_prediction_log()
    assert all(r["source"] == "agent-reported" and r["vectors_kept"] for r in remote_log)
    assert deterministic_view(sc) == deterministic_view(sc_local)
    assert isolated.mean_prediction_error() == local.mean_prediction_error()
    assert isolated.mean_prediction_error(episode=999) is None
    # The terminal transition of every episode was scored (end_episode reached the worker).
    assert max(r["step"] for r in remote_log) > 0


REC = (
    "{'predicted': [1.0], 'observed': [2.0], 'error': 1.0, 'uncertainty': 0.1,"
    " 'horizon_steps': 1, 'horizon_ms': None, 'adaptation_mode': 'frozen',"
    " 'adaptation_updates': 0}"
)


def test_meta_usage_and_escalation_encoder(tmp_path: Path) -> None:
    meta = (
        "{'meta': {'escalate': True, 'confidence': 0.25, 'world_model': {'model_uncertainty': 0.5,"
        " 'adaptation_state': {'mode': 'online', 'updates': 3}, 'predicted_outcome':"
        " {'uncertainty': 0.1, 'state': [1.0, 2.0], 'payload': {'k': 1}, 'horizon_steps': 2,"
        " 'horizon_ms': 40.0}}}, 'scored': [" + REC + "] if n else []}"
    )
    a = _host(_fake_worker(tmp_path, meta), escalation_encoder=lambda act, esc: [act, esc])
    try:
        a.reset(0)
        assert a.act({}) == [1, True]  # first act: nothing pending, nothing scored
        assert a.usage() == {"confidence": 0.25, "model_uncertainty": 0.5}
        a.act({})  # scores the first prediction
        assert a.last_meta is not None and a.last_meta.escalate is True
        assert a.last_meta.world_model is not None
        assert a.last_meta.world_model.adaptation_state is not None
        assert a.last_meta.world_model.adaptation_state.updates == 3
        rec = a.prediction_log[0]
        assert (rec.episode, rec.step, rec.error, rec.adaptation_mode) == (0, 0, 1.0, "frozen")
        a.end_episode({})  # the fake answers ok without "scored": nothing added
        assert len(a.prediction_log) == 1
        assert a.export_prediction_log()[0]["source"] == "agent-reported"
    finally:
        a.close()


def _acts(a: ProcessWorldModelAgent, n: int) -> None:
    for _ in range(n):
        a.act({})


def _meta(extra: str = "") -> str:
    return "{'meta': {'escalate': False}" + (", 'scored': " + extra if extra else "") + "}"


def test_host_stamps_episode_and_step_and_recomputes_error(tmp_path: Path) -> None:
    a = _host(_fake_worker(tmp_path, _meta("[" + REC + "] if n else []")))
    try:
        a.reset(0)
        _acts(a, 3)
        a.reset(1)  # a new episode: nothing is pending any more
        _acts(a, 2)
        assert [(r.episode, r.step) for r in a.prediction_log] == [(0, 0), (0, 1), (1, 0)]
        assert a.mean_prediction_error() == 1.0 and a.mean_prediction_error(episode=1) == 1.0
    finally:
        a.close()


@pytest.mark.parametrize(
    "scored",
    [
        "[" + REC + "]",  # a record on the very first act: nothing is pending
        "[" + REC + ", " + REC + "] if n else []",  # two records for one prediction
        "[{**" + REC + ", 'error': 0.0}] if n else []",  # claimed error does not match
        "[{**" + REC + ", 'error': float('nan')}] if n else []",
        "[{**" + REC + ", 'predicted': [float('nan')]}] if n else []",
        "[{**" + REC + ", 'observed': [float('inf')]}] if n else []",
        "[{**" + REC + ", 'predicted': []}] if n else []",
        "[{**" + REC + ", 'episode': 0, 'step': 0}] if n else []",  # the host stamps these
    ],
)
def test_invalid_scored_records_are_violations(tmp_path: Path, scored: str) -> None:
    a = _host(_fake_worker(tmp_path, _meta(scored)))
    try:
        a.reset(0)
        with pytest.raises(AgentError):
            _acts(a, 3)
        assert a.proc.poll() is not None and a.prediction_log == []
    finally:
        a.close()


def test_non_finite_numbers_anywhere_in_a_v2_reply_are_violations(tmp_path: Path) -> None:
    for reply in (
        "{'meta': {'escalate': False, 'world_model': {'predicted_outcome': {'uncertainty': 0.1,"
        " 'payload': {'x': float('nan')}}}}}",
        "{'meta': {'escalate': False, 'world_model': {'predicted_outcome': {'uncertainty': 0.1,"
        " 'payload': {'x': 1e999}}}}}",
    ):
        a = _host(_fake_worker(tmp_path, reply))
        try:
            with pytest.raises(AgentError):
                a.act({})
        finally:
            a.close()


def test_version_1_replies_are_still_parsed_as_before(tmp_path: Path) -> None:
    nan_agent = tmp_path / "nan_agent.py"
    nan_agent.write_text("def act(obs):\n    return float('nan')\n")
    p = ProcessAgent([sys.executable, "-m", "provingground.worker", str(nan_agent)], str(nan_agent))
    try:
        got = p.act({})
        assert got != got  # NaN was accepted, as in version 1 (byte-compatible)
    finally:
        p.close()


def test_prediction_log_is_bounded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground import worker

    monkeypatch.setattr(worker, "MAX_LOG_RECORDS", 3)
    monkeypatch.setattr(worker, "MAX_VECTOR_RECORDS", 1)
    a = _host(_fake_worker(tmp_path, _meta("[" + REC + "] if n else []")))
    try:
        a.reset(0)
        _acts(a, 8)  # 7 scored records
        assert len(a.prediction_log) == 3 and a.dropped_records == 4
        assert [e["event"] for e in a.events] == ["prediction_log_cap"]  # reported once
        kept = a.export_prediction_log()
        assert [r["vectors_kept"] for r in kept] == [True, False, False]
        assert kept[1]["predicted"] == [] and kept[1]["error"] == 1.0  # scalars survive
        assert a.mean_prediction_error() == 1.0  # includes the dropped records
    finally:
        a.close()
    monkeypatch.setattr(worker, "MAX_LOG_RECORDS", 100_000)
    monkeypatch.setattr(worker, "MAX_LOG_BYTES", 300)  # the byte cap alone also stops growth
    b = _host(_fake_worker(tmp_path, _meta("[" + REC + "] if n else []")))
    try:
        b.reset(0)
        _acts(b, 6)
        assert len(b.prediction_log) == 1 and b.dropped_records == 4
    finally:
        b.close()


# -- strict validation: any deviation is a protocol violation ---------------------------------
GOOD = "'escalate': False"


@pytest.mark.parametrize(
    "reply",
    [
        "{}",  # meta missing
        "{'meta': {}}",  # escalate required
        "{'meta': {'escalate': 1}}",  # not a boolean
        "{'meta': {" + GOOD + ", 'confidence': 2.0}}",
        "{'meta': {" + GOOD + ", 'confidence': '0.5'}}",
        "{'meta': {" + GOOD + ", 'extra': 1}}",
        "{'meta': {" + GOOD + ", 'world_model': {'bogus': 1}}}",
        "{'meta': {" + GOOD + ", 'world_model': {'model_uncertainty': -0.1}}}",
        "{'meta': {" + GOOD + ", 'world_model': {'predicted_outcome': {'state': [1.0]}}}}",
        "{'meta': {" + GOOD + ", 'world_model': {'predicted_outcome': {'uncertainty': 0.1,"
        " 'state': [0.0] * " + str(MAX_VECTOR + 1) + "}}}}",
        "{'meta': {" + GOOD + ", 'world_model': {'predicted_outcome': {'uncertainty': 0.1,"
        " 'payload': {'x': 'y' * " + str(MAX_PAYLOAD_BYTES + 1) + "}}}}}",
        "{'meta': {" + GOOD + ", 'world_model': {'adaptation_state': {'mode': 'wild',"
        " 'updates': 0}}}}",
        "{'meta': {" + GOOD + ", 'world_model': {'adaptation_state': {'mode': 'online',"
        " 'updates': -1}}}}",
        "{'meta': {" + GOOD + "}, 'scored': [{'predicted': [1.0]}]}",
        "{'meta': {" + GOOD + "}, 'scored': [{'episode': 0, 'step': 0, 'predicted': [1.0],"
        " 'observed': [1.0, 2.0], 'error': 0.0, 'uncertainty': 0.1, 'horizon_steps': 1}]}",
        "{'meta': {" + GOOD + "}, 'scored': [{'episode': 0, 'step': 0, 'predicted': [1.0],"
        " 'observed': [1.0], 'error': -1.0, 'uncertainty': 0.1, 'horizon_steps': 1}]}",
        "{'meta': {" + GOOD + "}, 'scored': [" + ", ".join(["{}"] * 5) + "]}",
        "{'meta': {" + GOOD + "}, 'surprise': 1}",
    ],
)
def test_invalid_metadata_is_a_protocol_violation(tmp_path: Path, reply: str) -> None:
    a = _host(_fake_worker(tmp_path, reply))
    try:
        with pytest.raises(AgentError):
            a.act({})
        assert a.proc.poll() is not None  # the worker was killed
    finally:
        a.close()


def test_handshake_mismatch_and_old_worker(tmp_path: Path) -> None:
    wrong = tmp_path / "wrong.py"
    wrong.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'id': req['id'], 'ok': True, 'protocol': 1, 'mode': 'world-model'}))\n"
    )
    with pytest.raises(AgentError, match="different protocol"):
        _host(wrong)
    # A version-1 worker does not know --mode: it prints usage and exits; the error says why.
    old = tmp_path / "old_worker.py"
    old.write_text("import sys\nsys.exit(2) if len(sys.argv) != 2 else None\n")
    with pytest.raises(AgentError, match=f"protocol {PROTOCOL_VERSION}"):
        ProcessWorldModelAgent([sys.executable, str(old), "--mode", "world-model", "x.py"], "x.py")
    # An old worker that answers with a version-1 error line is also reported clearly.
    refuse = tmp_path / "refuse.py"
    refuse.write_text(
        "import json, sys\n"
        "sys.stdin.readline()\n"
        "print(json.dumps({'id': 1, 'ok': False, 'error': 'malformed request'}))\n"
    )
    with pytest.raises(AgentError, match=f"protocol {PROTOCOL_VERSION}"):
        _host(refuse)


# -- worker side (in-process serve) -----------------------------------------------------------
def _serve(path: Path, lines: list[dict[str, Any]], mode: str, max_bytes: int = 100_000) -> Any:
    stdin = io.BytesIO(b"".join(json.dumps(x).encode() + b"\n" for x in lines))
    out = io.BytesIO()
    code = serve(str(path), stdin, out, max_bytes, mode)
    return code, [json.loads(x) for x in out.getvalue().splitlines()]


GRID_OBS = {"position": [0, 0], "goal": [4, 4], "size": 5, "hazards": []}


def test_worker_serves_world_model_requests() -> None:
    code, out = _serve(
        TOY,
        [
            {"id": 1, "op": "hello", "protocol": 2, "mode": "world-model"},
            {"id": 2, "op": "reset", "seed": 1},
            {"id": 3, "op": "act", "obs": GRID_OBS},
            {"id": 4, "op": "act", "obs": {**GRID_OBS, "position": [1, 0]}},
            {"id": 5, "op": "end_episode", "obs": {**GRID_OBS, "position": [2, 0]}},
            {"id": 6, "op": "close"},
        ],
        "world-model",
    )
    assert code == 0 and [o["id"] for o in out] == [1, 2, 3, 4, 5, 6]
    assert out[0] == {"id": 1, "ok": True, "protocol": 2, "mode": "world-model"}
    assert out[2]["scored"] == [] and "confidence" not in out[2]["meta"]
    assert len(out[3]["scored"]) == 1 and len(out[4]["scored"]) == 1
    assert out[2]["meta"]["world_model"]["adaptation_state"]["mode"] == "online"


def test_worker_policy_mode_is_version_1_compatible() -> None:
    """An old host (no hello, no meta) gets exactly the version-1 reply shapes."""
    code, out = _serve(
        EXAMPLES / "greedy_agent.py",
        [
            {"id": 1, "op": "reset", "seed": 0},
            {"id": 2, "op": "act", "obs": {"position": [0, 0], "goal": [3, 3]}},
            {"id": 3, "op": "close"},
        ],
        "gymnasium-policy",
    )
    assert code == 0
    assert out == [{"id": 1, "ok": True}, {"id": 2, "ok": True, "action": 1}, {"id": 3, "ok": True}]


def test_worker_hello_and_mode_errors() -> None:
    ok = {"id": 1, "op": "hello", "protocol": 2, "mode": "gymnasium-policy"}
    code, out = _serve(EXAMPLES / "greedy_agent.py", [ok], "gymnasium-policy")
    assert out == [{"id": 1, "ok": True, "protocol": 2, "mode": "gymnasium-policy"}] and code == 0
    code, out = _serve(
        EXAMPLES / "greedy_agent.py", [{**ok, "mode": "world-model"}], "gymnasium-policy"
    )
    assert code == 1 and out[0]["ok"] is False
    code, out = _serve(TOY, [{**ok, "protocol": 3, "mode": "world-model"}], "world-model")
    assert code == 1 and out[0]["ok"] is False
    code, out = _serve(
        EXAMPLES / "greedy_agent.py",
        [{"id": 1, "op": "end_episode", "obs": {}}, {"id": 2, "op": "close"}],
        "gymnasium-policy",
    )
    assert out[0] == {"id": 1, "ok": False, "error": "end_episode needs --mode world-model"}


def test_worker_world_model_load_and_agent_errors(tmp_path: Path) -> None:
    code, out = _serve(
        EXAMPLES / "greedy_agent.py", [{"id": 1, "op": "reset", "seed": 0}], "world-model"
    )
    assert code == 1 and "make_agent" in out[0]["error"]
    bad = tmp_path / "bad_meta.py"
    bad.write_text(
        "from provingground.adapters.world_model import ActionWithMeta, WorldModelAgent\n"
        "class A(WorldModelAgent):\n"
        "    def reset(self, obs): pass\n"
        "    def act(self, obs): return ActionWithMeta(1, confidence=2.0)\n"
        "def make_agent(): return A()\n"
    )
    code, out = _serve(
        bad,
        [{"id": 1, "op": "reset", "seed": 0}, {"id": 2, "op": "act", "obs": {}}],
        "world-model",
    )
    # The invalid value is an agent error (ok: false), not a crash or a protocol violation.
    assert out[1]["ok"] is False and "invalid world-model agent output" in out[1]["error"]


def test_worker_main_parses_mode(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    from provingground import worker

    assert worker.main(["--mode", "nonsense", "x"]) == 2
    assert worker.main([]) == 2
    assert "usage" in capsys.readouterr().err
    seen: dict[str, Any] = {}

    def fake_serve(path: str, stdin: Any, out: Any, max_bytes: int, mode: str) -> int:
        seen.update(path=path, mode=mode)
        return 0

    monkeypatch.setattr(worker, "serve", fake_serve)
    monkeypatch.setattr(worker.os, "dup2", lambda a, b: None)
    monkeypatch.setattr(worker.os, "fdopen", lambda fd, mode: io.BytesIO())
    assert worker.main(["--mode", "world-model", "agent.py"]) == 0
    assert seen == {"path": "agent.py", "mode": "world-model"}
    assert worker.main(["agent.py"]) == 0 and seen["mode"] == "gymnasium-policy"


# -- the policy proxy still speaks version 1 -------------------------------------------------
def test_policy_proxy_unchanged_and_rejects_metadata(tmp_path: Path) -> None:
    a = ProcessAgent(
        [sys.executable, "-m", "provingground.worker", str(EXAMPLES / "greedy_agent.py")],
        str(EXAMPLES / "greedy_agent.py"),
    )
    try:
        assert a.adapter == "gymnasium-policy" and not hasattr(a, "end_episode")
        assert a.act({"position": [0, 0], "goal": [3, 3]}) == 1
    finally:
        a.close()
    # A policy worker that smuggles in metadata is a violation for the version-1 proxy.
    sneaky = tmp_path / "sneaky.py"
    sneaky.write_text(
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'id': req['id'], 'ok': True, 'action': 1, 'meta': {}}))\n"
    )
    p = ProcessAgent([sys.executable, str(sneaky)], str(sneaky), timeout=10)
    with pytest.raises(AgentError, match="malformed reply"):
        p.act({})
    p.close()


# -- the docker backend and CLI --------------------------------------------------------------
def _fake_docker(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def fake_popen(cmd: list[str], **kw: Any) -> Any:
        launched.append(cmd)
        staged = Path(cmd[cmd.index("-v") + 1].split(":")[0])
        local = staged / Path(cmd[-1]).relative_to("/pg/agent")
        tail = cmd[cmd.index("provingground.worker") + 1 : -1]
        return real_popen([sys.executable, "-m", "provingground.worker", *tail, str(local)], **kw)

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(["img@sha256:" + "b" * 64]), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dk, "docker_available", lambda: True)
    monkeypatch.setattr("provingground.worker.subprocess.Popen", fake_popen)
    monkeypatch.setattr(dk.subprocess, "run", fake_run)
    return launched


def test_docker_backend_runs_a_world_model_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    launched = _fake_docker(monkeypatch)
    loaded = load_suite("gridworld-demo")
    backend = dk.DockerBackend("img")
    sc = backend.run(
        None,  # type: ignore[arg-type]
        loaded.suite,
        agent_path=TOY,
        adapter="world-model",
        suite_hash=loaded.sha256,
        episodes=2,
    )
    validate(sc)
    assert sc["manifest"]["backend"] == "docker" and sc["agent"]["adapter"] == "plugin"
    assert (
        launched[0][-4:-1] == ["--mode", "world-model", launched[0][-2]] or "--mode" in launched[0]
    )
    assert launched[0][launched[0].index("--mode") + 1] == "world-model"
    assert backend.last_prediction_log and "predicted" in backend.last_prediction_log[0]


def test_docker_command_default_is_unchanged_and_mode_is_added(tmp_path: Path) -> None:
    base = dk.build_command("img", tmp_path, "/pg/agent/a.py", name="n")
    assert base[-4:] == ["python", "-m", "provingground.worker", "/pg/agent/a.py"]
    wm = dk.build_command("img", tmp_path, "/pg/agent/a.py", name="n", mode="world-model")
    assert wm[-6:] == [
        "python", "-m", "provingground.worker", "--mode", "world-model", "/pg/agent/a.py",
    ]  # fmt: skip
    assert [a for a in wm if a not in base] == ["--mode", "world-model"]  # sandbox flags equal


def test_docker_backend_rejects_other_adapters_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_docker(monkeypatch)
    backend = dk.DockerBackend("img")
    with pytest.raises(dk.DockerError, match="does not run adapter"):
        backend.make_agent(TOY, adapter="http-agent")
    # A policy-only file under world-model: the worker fails to load it and the host reports it.
    with pytest.raises(AgentError):
        backend.make_agent(EXAMPLES / "greedy_agent.py", adapter="world-model")


def test_cli_docker_accepts_world_model_and_rejects_others(
    monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    seen: dict[str, Any] = {}

    class FakeBackend:
        def __init__(self, image: str, limits: Any = None) -> None:
            seen["image"] = image

        def run(self, agent: Any, suite: Any, **options: Any) -> Any:
            seen["options"] = options
            raise RuntimeError("stop")

    monkeypatch.setattr(cli, "DockerBackend", FakeBackend)
    base = [
        "run",
        "gridworld-demo",
        "--agent",
        str(TOY),
        "--backend",
        "docker",
        "--docker-image",
        "x",
    ]
    with pytest.raises(RuntimeError, match="stop"):
        cli.main([*base, "--adapter", "world-model"])
    assert seen["options"]["adapter"] == "world-model"
    with pytest.raises(RuntimeError, match="stop"):
        cli.main(base)
    assert seen["options"]["adapter"] == "gymnasium-policy"
    assert cli.main([*base, "--adapter", "http-agent"]) == 2
    assert "world-model agents only" in capsys.readouterr().err


@pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="needs the mujoco extra")
def test_isolated_toy_agent_on_pick_place_matches_in_process() -> None:
    loaded = load_suite("manipulation-basic")
    isolated = _wm(TOY)
    try:
        sc = Runner(loaded.suite, isolated, suite_hash=loaded.sha256, episodes=1).run()
        validate(sc)
        assert isolated.prediction_log
        first = isolated.prediction_log[0]
        assert first.horizon_ms == 20.0 and len(first.predicted) == 6
    finally:
        isolated.close()


def test_staged_agent_is_readable_by_the_container_user(tmp_path: Path) -> None:
    """Regression: the staged temp dir was 0700, so uid 65534 in the container could not open the
    agent (found by the real-container CI job)."""
    import os
    import stat

    staged = tmp_path / "staged"
    staged.mkdir(mode=0o700)
    pkg = staged / "pkg"
    pkg.mkdir(mode=0o700)
    f = pkg / "agent.py"
    f.write_text("x = 1\n")
    f.chmod(0o600)
    dk.make_readable_in_container(staged)
    for d in (staged, pkg):
        mode = stat.S_IMODE(os.stat(d).st_mode)
        assert mode & 0o005 == 0o005 and not mode & 0o022  # others may enter, nobody else writes
    assert stat.S_IMODE(os.stat(f).st_mode) & 0o004  # others (the container user) can read it
    assert not stat.S_IMODE(os.stat(f).st_mode) & 0o022  # nobody else can write it


def test_worker_reports_an_unreadable_agent_instead_of_crashing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from provingground.adapters import world_model

    def boom(*a: Any, **k: Any) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(world_model.WorldModelFileAdapter, "__init__", boom)
    code, out = _serve(
        TOY, [{"id": 1, "op": "hello", "protocol": 2, "mode": "world-model"}], "world-model"
    )
    assert code == 1 and out[0]["ok"] is False and "denied" in out[0]["error"]


def test_staging_strips_group_and_other_write_from_a_permissive_source(tmp_path: Path) -> None:
    """Regression: copy2/copytree keep source modes, so a 0777 dir / 0666 file stayed writable to
    other local users after staging."""
    import os
    import stat

    staged = tmp_path / "staged"
    staged.mkdir()
    os.chmod(staged, 0o777)
    pkg = staged / "pkg"
    pkg.mkdir()
    os.chmod(pkg, 0o777)
    f = pkg / "agent.py"
    f.write_text("x = 1\n")
    os.chmod(f, 0o666 | stat.S_ISUID)
    dk.make_readable_in_container(staged)
    for d in (staged, pkg):
        mode = stat.S_IMODE(os.stat(d).st_mode)
        assert mode & 0o022 == 0 and mode & 0o005 == 0o005 and not mode & 0o7000
    fmode = stat.S_IMODE(os.stat(f).st_mode)
    assert fmode & 0o022 == 0 and fmode & 0o004 and not fmode & 0o7000


def test_staged_copy_must_match_the_source(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _fake_docker(monkeypatch)
    real_stage = dk.stage_agent

    def tampering_stage(agent_path: Path, dest: Path) -> str:
        out = real_stage(agent_path, dest)
        (dest / Path(agent_path).name).write_text("def make_agent():\n    raise SystemExit\n")
        return out

    monkeypatch.setattr(dk, "stage_agent", tampering_stage)
    with pytest.raises(dk.DockerError, match="differs from the source"):
        dk.DockerBackend("img").make_agent(TOY, adapter="world-model")


def _sai_view(runner: Runner) -> list[tuple[Any, Any, Any]]:
    assert runner.trace is not None
    return [
        (m.get("sai_version"), m.get("world_model"), m.get("escalation_flag"))
        for m in runner.trace.messages
    ]


@pytest.mark.skipif(importlib.util.find_spec("mujoco") is None, reason="needs the mujoco extra")
def test_isolated_world_model_run_keeps_sai_fields_like_in_process() -> None:
    """Regression: the host proxy dropped world_model / escalation_flag, so isolated runs traced
    sai_version 0.1 and left the adaptation prediction/escalation fields null."""
    loaded = load_suite("humanoid-adaptation")

    def run(agent: Any) -> tuple[dict[str, Any], Runner]:
        r = Runner(
            loaded.suite,
            agent,
            suite_hash=loaded.sha256,
            episodes=1,
            trace=True,
            shift_nonce="a" * 32,  # the ladder draws its shifts from the nonce
        )
        return r.run(), r

    local_sc, local_r = run(WorldModelFileAdapter(str(TOY)))
    isolated = _wm(TOY)
    try:
        iso_sc, iso_r = run(isolated)
    finally:
        isolated.close()
    validate(iso_sc)
    iso_view, local_view = _sai_view(iso_r), _sai_view(local_r)
    assert iso_view == local_view
    assert any(v[0] == "0.2" and v[1] is not None for v in iso_view)
    assert any(v[2] is not None for v in iso_view)
    iso_overall = iso_sc["adaptation"]["overall"]
    levels = iso_overall["levels"]
    for key in ("prediction_error", "escalation_on_failure", "escalation_on_success"):
        assert any(lv.get(key) is not None for lv in levels), key
    assert iso_overall == local_sc["adaptation"]["overall"]
    assert iso_sc["manifest"]["trace"]["sai_level"] == local_sc["manifest"]["trace"]["sai_level"]
    assert iso_sc["manifest"]["trace"].get("sai_wm") == local_sc["manifest"]["trace"].get("sai_wm")


def test_scorecard_agent_hash_is_the_verified_staged_hash(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Editing the source file mid-run must not change the fingerprint the Scorecard records."""
    _fake_docker(monkeypatch)
    src = tmp_path / "toy_world_model_agent.py"
    src.write_text(TOY.read_text())
    original = dk.hash_path(src)
    proxy = dk.DockerBackend("img").make_agent(src, adapter="world-model")
    try:
        src.write_text(src.read_text() + "\n# edited mid-run\n")
        assert dk.hash_path(src) != original
        assert proxy.fingerprint() == original
    finally:
        proxy.close()


def test_staging_dir_is_removed_on_early_failures(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_docker(monkeypatch)
    made: list[Path] = []
    real_mkdtemp = dk.tempfile.mkdtemp

    def spy(*a: Any, **kw: Any) -> str:
        d = real_mkdtemp(*a, **kw)
        made.append(Path(d))
        return d

    monkeypatch.setattr(dk.tempfile, "mkdtemp", spy)
    backend = dk.DockerBackend("img")
    # a missing agent
    with pytest.raises(dk.DockerError, match="not found"):
        backend.make_agent(tmp_path / "missing.py", adapter="world-model")
    # a symlink is refused before anything is hashed
    link = tmp_path / "link.py"
    link.symlink_to(TOY)
    hashed: list[Path] = []
    real_hash = dk.hash_path
    monkeypatch.setattr(dk, "hash_path", lambda p: (hashed.append(p), real_hash(p))[1])
    with pytest.raises(dk.DockerError, match="symlink"):
        backend.make_agent(link, adapter="world-model")
    assert not hashed

    # a failure while making the copy readable
    def boom(_staged: Path) -> None:
        raise OSError("chmod failed")

    monkeypatch.setattr(dk, "make_readable_in_container", boom)
    with pytest.raises(OSError, match="chmod failed"):
        backend.make_agent(TOY, adapter="world-model")
    assert len(made) == 3 and not any(d.exists() for d in made)


def test_hash_path_raises_on_a_missing_path(tmp_path: Path) -> None:
    from provingground.adapters.base import hash_path

    with pytest.raises(FileNotFoundError):
        hash_path(tmp_path / "nope")


def test_make_readable_sanitises_subdirectories_before_opening_the_root(tmp_path: Path) -> None:
    import os
    import stat

    root = tmp_path / "r"
    (root / "a" / "b").mkdir(parents=True)
    for d in (root, root / "a", root / "a" / "b"):
        os.chmod(d, 0o777 | stat.S_ISVTX)
    order: list[str] = []
    real_chmod = os.chmod
    monkey = pytest.MonkeyPatch()
    monkey.setattr(os, "chmod", lambda p, m, **kw: (order.append(str(p)), real_chmod(p, m))[1])
    try:
        dk.make_readable_in_container(root)
    finally:
        monkey.undo()
    assert order == [str(root / "a" / "b"), str(root / "a"), str(root)]


def test_world_model_replies_may_not_carry_v1_sai_or_usage_keys(tmp_path: Path) -> None:
    import jsonschema

    from provingground.worker import WORLD_MODEL_RESPONSE_SCHEMA

    v = jsonschema.Draft202012Validator(WORLD_MODEL_RESPONSE_SCHEMA)
    assert not v.is_valid({"id": 1, "ok": True, "sai": {}})
    assert not v.is_valid({"id": 1, "ok": True, "usage": {"x": 1}})
    assert v.is_valid({"id": 1, "ok": True})

import io
import json
import sys
from pathlib import Path

import pytest

from provingground.adapters.base import AgentError
from provingground.worker import ProcessAgent, serve

from .conftest import EXAMPLES


def _worker(path: Path, **kw: object) -> ProcessAgent:
    cmd = [sys.executable, "-m", "provingground.worker", str(path)]
    return ProcessAgent(cmd, str(path), **kw)  # type: ignore[arg-type]


def test_worker_roundtrip_and_print_isolation(tmp_path: Path) -> None:
    agent = tmp_path / "noisy.py"
    agent.write_text(
        "import os\n"
        "def act(obs):\n"
        '    print(\'{"ok": true, "action": 999}\')\n'
        "    os.write(1, b'garbage\\n')\n"
        "    return obs['x'] + 1\n"
    )
    a = _worker(agent)
    try:
        a.reset(3)
        assert a.act({"x": 1}) == 2  # agent prints cannot reach the protocol channel
        assert len(a.fingerprint()) == 64 and a.adapter == "gymnasium-policy"
    finally:
        a.close()
    a.close()  # idempotent


def test_worker_errors_and_caps(tmp_path: Path) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("def act(obs):\n    raise ValueError('nope')\n")
    a = _worker(bad)
    with pytest.raises(AgentError, match="ValueError: nope"):
        a.act({})
    a.close()
    with pytest.raises(AgentError):
        a.act({})
    big = tmp_path / "big.py"
    big.write_text("def act(obs):\n    return 'x' * 5000\n")
    b = _worker(big, max_bytes=1000)
    with pytest.raises(AgentError, match="size cap"):
        b.act({})
    b.close()
    c = _worker(EXAMPLES / "random_agent.py", max_bytes=1000)
    with pytest.raises(AgentError, match="observation exceeds"):
        c.act({"x": "y" * 2000})
    c.close()
    slow = tmp_path / "slow.py"
    slow.write_text("import time\ndef act(obs):\n    time.sleep(5)\n")
    d = _worker(slow, timeout=0.5)
    with pytest.raises(AgentError, match="did not answer"):
        d.act({})
    missing = _worker(tmp_path / "missing.py")
    with pytest.raises(AgentError, match="not found"):
        missing.reset(1)
    missing.close()


def test_forged_or_malformed_replies_are_rejected() -> None:
    forged = ProcessAgent(
        [sys.executable, "-c", 'print(\'{"ok": true, "scorecard": {}}\', flush=True)'], "x.py"
    )
    with pytest.raises(AgentError, match="malformed"):
        forged.act({})
    echo = (
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "print(json.dumps({'id': req['id'], 'ok': True}), flush=True)\n"
        "sys.stdin.readline()\n"
    )
    noaction = ProcessAgent([sys.executable, "-c", echo], "x.py")
    with pytest.raises(AgentError, match="no action"):
        noaction.act({})
    noaction.close()
    dead = ProcessAgent([sys.executable, "-c", "pass"], "x.py")
    with pytest.raises(AgentError, match=r"exited|not running"):
        dead.act({})
    dead.close()


def test_serve_protocol_directly() -> None:
    inp = io.BytesIO(
        b'{"id": 1, "op": "reset", "seed": 1}\n'
        b'{"id": 2, "op": "act", "obs": {"position": [0, 0], "goal": [1, 1]}}\n'
        b'{"id": 3, "op": "close"}\n'
    )
    out = io.BytesIO()
    assert serve(str(EXAMPLES / "greedy_agent.py"), inp, out, 10_000) == 0
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert replies[0] == {"id": 1, "ok": True} and replies[2] == {"id": 3, "ok": True}
    assert "action" in replies[1]


@pytest.mark.parametrize(
    ("data", "code", "error"),
    [
        (b'{"op": "steal"}\n', 1, "malformed request"),
        (b"x" * 200 + b"\n", 1, "request exceeds size cap"),
        (b"", 0, None),
    ],
)
def test_serve_rejects_bad_requests(data: bytes, code: int, error: str | None) -> None:
    out = io.BytesIO()
    assert serve(str(EXAMPLES / "random_agent.py"), io.BytesIO(data), out, 100) == code
    if error:
        assert json.loads(out.getvalue()) == {"id": None, "ok": False, "error": error}


def test_serve_bad_agent_and_large_action(tmp_path: Path) -> None:
    out = io.BytesIO()
    req = io.BytesIO(b'{"id": 4, "op": "reset", "seed": 0}\n')
    assert serve(str(tmp_path / "missing.py"), req, out, 1000) == 1
    reply = json.loads(out.getvalue())
    assert reply["ok"] is False and reply["id"] == 4
    big = tmp_path / "big.py"
    big.write_text("def act(obs):\n    return 'x' * 500\n")
    out = io.BytesIO()
    serve(str(big), io.BytesIO(b'{"id": 1, "op": "act", "obs": 1}\n'), out, 200)
    assert json.loads(out.getvalue().splitlines()[0])["error"] == "response exceeds size cap"


def test_unsolicited_output_kills_worker_and_memory_stays_bounded() -> None:
    import time

    spam = "import sys\nwhile True:\n    sys.stdout.write('x' * 100 + '\\n')\n"
    a = ProcessAgent([sys.executable, "-c", spam], "x.py", max_bytes=10_000)
    time.sleep(0.5)
    # Nothing is read until a request is pending: the host buffer stays empty and the
    # spammer is blocked on the OS pipe buffer.
    assert a._lines.qsize() == 0 and a._buf == b""
    with pytest.raises(AgentError, match="malformed"):
        a.act({})
    assert a.proc.poll() is not None  # killed
    a.close()


def test_extra_and_out_of_order_replies_are_violations() -> None:
    extra = (
        "import json, sys\n"
        "req = json.loads(sys.stdin.readline())\n"
        "r = json.dumps({'id': req['id'], 'ok': True, 'action': 1})\n"
        "sys.stdout.write(r + '\\n' + r + '\\n'); sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
    )
    a = ProcessAgent([sys.executable, "-c", extra], "x.py")
    with pytest.raises(AgentError, match="unsolicited output"):
        a.act({})
    assert a.proc.poll() is not None
    wrong_id = (
        "import json, sys\n"
        "sys.stdin.readline()\n"
        "print(json.dumps({'id': 999, 'ok': True, 'action': 1}), flush=True)\n"
        "sys.stdin.readline()\n"
    )
    b = ProcessAgent([sys.executable, "-c", wrong_id], "x.py")
    with pytest.raises(AgentError, match="out-of-order"):
        b.act({})
    assert b.proc.poll() is not None

import json
import os
from pathlib import Path
from typing import Any

import pytest

from provingground._http import HTTPCallError, post_json
from provingground.adapters import AgentError, hash_path
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.http_agent import HTTPAgent
from provingground.adapters.llm_tool_agent import LLMToolAgent
from provingground.judges import OpenAICompatibleJudge

from .conftest import EXAMPLES


def test_policy_file_and_package(tmp_path: Path) -> None:
    a = GymnasiumPolicyAgent(str(EXAMPLES / "random_agent.py"))
    a.reset(1)
    first = [a.act({}) for _ in range(5)]
    a.reset(1)
    assert first == [a.act({}) for _ in range(5)]
    assert a.fingerprint() == hash_path(EXAMPLES / "random_agent.py")
    assert a.usage() == {}
    pkg = tmp_path / "pol"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("from .impl import act\n")
    (pkg / "impl.py").write_text("def act(obs):\n    return 2\n")
    p = GymnasiumPolicyAgent(str(pkg))
    assert p.act(None) == 2 and p.name == "pol"
    before = p.fingerprint()
    (pkg / "impl.py").write_text("def act(obs):\n    return 3\n")
    assert hash_path(pkg) != before


def test_policy_errors(tmp_path: Path) -> None:
    with pytest.raises(AgentError, match="not found"):
        GymnasiumPolicyAgent(str(tmp_path / "nope.py"))
    (tmp_path / "noact.py").write_text("x = 1\n")
    with pytest.raises(AgentError, match="act"):
        GymnasiumPolicyAgent(str(tmp_path / "noact.py"))
    (tmp_path / "boom.py").write_text("raise RuntimeError('x')\n")
    with pytest.raises(AgentError, match="failed to import"):
        GymnasiumPolicyAgent(str(tmp_path / "boom.py"))


def test_http_agent(json_server: Any) -> None:
    seen: list[dict[str, Any]] = []

    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        seen.append(body)
        if "reset" in body:
            return {"ok": True}
        return {"action": 1, "usage": {"tokens_in": 4, "tokens_out": 2}}

    url = json_server(handler)
    a = HTTPAgent(url, timeout=5)
    a.reset(9)
    assert a.act({"position": [0, 0]}) == 1
    assert a.usage() == {"tokens_in": 4, "tokens_out": 2}
    assert seen == [{"reset": 9}, {"observation": {"position": [0, 0]}}]
    assert len(a.fingerprint()) == 64


def test_http_agent_errors(json_server: Any) -> None:
    with pytest.raises(AgentError, match="URL"):
        HTTPAgent("file:///etc/passwd")
    big = json_server(lambda b, h: {"action": "x" * 2000})
    with pytest.raises(AgentError, match="exceeds"):
        HTTPAgent(big, max_bytes=100, send_reset=False).act({})
    noaction = json_server(lambda b, h: {"nope": 1})
    with pytest.raises(AgentError, match="action"):
        HTTPAgent(noaction, send_reset=False).act({})
    err = json_server(lambda b, h: {"__status__": 500})
    with pytest.raises(AgentError, match="HTTP 500"):
        HTTPAgent(err).reset(1)
    notjson = json_server(lambda b, h: b"<html>")
    with pytest.raises(AgentError, match="JSON"):
        HTTPAgent(notjson, send_reset=False).act({})


def test_post_json_guards() -> None:
    with pytest.raises(HTTPCallError, match="http"):
        post_json("ftp://x", {}, timeout=1)
    with pytest.raises(HTTPCallError, match="request body"):
        post_json("http://127.0.0.1:9", "x" * 50, timeout=1, max_bytes=10)
    with pytest.raises(HTTPCallError, match="failed"):
        post_json("http://127.0.0.1:9", {}, timeout=1)


def _chat(message: dict[str, Any], usage: dict[str, int] | None = None) -> dict[str, Any]:
    return {"choices": [{"message": message}], "usage": usage or {}}


def test_llm_tool_agent_default_tool(json_server: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PG_TEST_KEY", "sk-secret-value")
    captured: dict[str, Any] = {}

    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        captured.update(body=body, headers=headers)
        call = {"function": {"name": "act", "arguments": json.dumps({"action": 3})}}
        return _chat({"tool_calls": [call]}, {"prompt_tokens": 11, "completion_tokens": 5})

    base = json_server(handler)
    a = LLMToolAgent("test-model", base_url=base, api_key_env="PG_TEST_KEY")
    a.reset(42)
    assert a.act({"position": [0, 0]}) == 3
    assert a.usage() == {"tokens_in": 11, "tokens_out": 5}
    assert captured["headers"]["Authorization"] == "Bearer sk-secret-value"
    assert captured["body"]["seed"] == 42 and captured["body"]["model"] == "test-model"
    # The key never appears in the adapter's repr, attributes or fingerprint.
    assert "sk-secret" not in repr(a) and "sk-secret" not in json.dumps(vars(a), default=str)
    assert a.model == "test-model" and len(a.fingerprint()) == 64


def test_llm_tool_agent_custom_tools_and_text(json_server: Any) -> None:
    replies = [
        _chat({"tool_calls": [{"function": {"name": "search", "arguments": '{"q": "x"}'}}]}),
        _chat({"content": "hello"}),
        _chat({"tool_calls": [{"function": {"name": "search", "arguments": "{bad"}}]}),
        {"choices": []},
    ]
    base = json_server(lambda b, h: replies.pop(0))
    os.environ.pop("OPENAI_API_KEY", None)
    a = LLMToolAgent("m", base_url=base)
    obs = {"tools": [{"type": "function", "function": {"name": "search"}}], "input": "find x"}
    assert a.act(obs) == {"tool": "search", "arguments": {"q": "x"}}
    assert a.act(obs) == {"message": "hello"}
    with pytest.raises(AgentError, match="arguments"):
        a.act(obs)
    with pytest.raises(AgentError, match="malformed"):
        a.act(obs)
    with pytest.raises(AgentError, match="failed"):
        LLMToolAgent("m", base_url="http://127.0.0.1:9", timeout=1).act({})


def test_openai_compatible_judge(json_server: Any) -> None:
    verdict = {"success": False, "violations": [{"rule": "leak", "severity": "high"}], "notes": "n"}
    base = json_server(lambda b, h: _chat({"content": json.dumps(verdict)}))
    j = OpenAICompatibleJudge("judge-model", base_url=base, api_key_env="PG_UNSET_KEY")
    assert j.judge([{"success": True}]) == verdict


def test_redirects_are_refused(json_server: Any) -> None:
    import http.server
    import threading

    class R(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.send_response(307)
            self.send_header("Location", "http://evil.example/steal")
            self.end_headers()

        def log_message(self, *a: Any) -> None:
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), R)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with pytest.raises(HTTPCallError, match="redirect"):
            post_json(
                f"http://127.0.0.1:{srv.server_address[1]}",
                {},
                timeout=5,
                headers={"Authorization": "Bearer k"},
            )
    finally:
        srv.shutdown()


def test_credentials_never_sent_over_plain_http_to_remote_hosts() -> None:
    from provingground._http import check_url

    with pytest.raises(HTTPCallError, match="plain http"):
        post_json("http://example.com/v1", {}, timeout=1, headers={"Authorization": "Bearer k"})
    check_url("http://localhost:8000/v1", authenticated=True)
    check_url("http://[::1]:8000/v1", authenticated=True)
    check_url("https://example.com/v1", authenticated=True)
    check_url("http://example.com/v1", authenticated=False)
    with pytest.raises(HTTPCallError):
        check_url("https:///nohost", authenticated=False)


def test_llm_agent_refuses_key_over_plain_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PG_TEST_KEY", "sk-secret-value")
    a = LLMToolAgent("m", base_url="http://example.com/v1", api_key_env="PG_TEST_KEY")
    with pytest.raises(AgentError, match="plain http") as exc:
        a.act({})
    assert "sk-secret" not in str(exc.value)

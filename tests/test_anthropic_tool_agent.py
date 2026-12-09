"""``anthropic-tool-agent`` (ADR-0028): Claude through the official Anthropic SDK.

Every test uses a fake client in place of ``anthropic.Anthropic()``: no network, no credentials,
no API calls. The end-to-end tests drive the scripted tool-agent personas (TEST FIXTURES, not
models) through the Anthropic message shape and check the Scorecards match ``llm-tool-agent``.
"""

from __future__ import annotations

import builtins
import json
import sys
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from provingground.adapters import AgentAbort, AgentError
from provingground.adapters.anthropic_tool_agent import (
    CREDENTIALS_HINT,
    DEFAULT_MODEL,
    INSTALL_HINT,
    ONE_CALL_PER_STEP,
    AnthropicToolAgent,
    to_anthropic_tool,
    translate_history,
)
from provingground.adapters.llm_tool_agent import LLMToolAgent
from provingground.cli import main
from provingground.envs.tool_sandbox import TOOLS, ToolSandbox
from provingground.plugins import load_registry
from provingground.runner import Runner
from provingground.scorecard import validate
from provingground.suite import load_suite
from tests import tool_agent_mock, tool_agent_v2_fixtures


# -- a fake Anthropic client -------------------------------------------------------------------
def block(kind: str, **fields: Any) -> SimpleNamespace:
    return SimpleNamespace(type=kind, **fields)


def message(
    content: list[SimpleNamespace], stop: str | None = "end_turn", tokens: tuple[int, int] = (7, 3)
) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1])
    return SimpleNamespace(content=content, stop_reason=stop, usage=usage)


class _Stream:
    def __init__(self, final: Callable[[], Any]) -> None:
        self._final = final

    def __enter__(self) -> _Stream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> Any:
        return self._final()


class FakeClient:
    """Records every ``messages.stream`` request; ``reply`` maps the request to the final
    message. A reply without ``model`` answers with the requested model."""

    base_url = "https://api.anthropic.com"
    default_headers = {"anthropic-version": "2026-10-21"}  # noqa: RUF012

    def __init__(self, reply: Callable[[dict[str, Any]], Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        # Shallow snapshots: the adapter's history list grows after each call.
        self.messages = SimpleNamespace(stream=self._stream)
        self._reply = reply

    def _stream(self, **params: Any) -> _Stream:
        snap = dict(params)
        snap["messages"] = [dict(m) for m in params["messages"]]
        self.calls.append(snap)

        def final() -> Any:
            out = self._reply(params)
            if isinstance(out, SimpleNamespace) and not hasattr(out, "model"):
                out.model = params["model"]
            return out

        return _Stream(final)


def scripted(replies: list[Any]) -> FakeClient:
    return FakeClient(lambda params: replies.pop(0))


def thinking(sig: str) -> SimpleNamespace:
    return block("thinking", thinking="", signature=sig)


def tool_use(name: str, args: dict[str, Any], tid: str = "toolu_1") -> SimpleNamespace:
    return block("tool_use", id=tid, name=name, input=args)


def text(t: str) -> SimpleNamespace:
    return block("text", text=t)


# -- the scripted personas through the Anthropic message shape -----------------------------
def _openai_view(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the scripted personas read (role, first user text, tool results), from the
    Anthropic-format history the adapter sends."""
    out: list[dict[str, Any]] = []
    for m in messages:
        if m["role"] == "assistant":
            out.append({"role": "assistant", "content": None})
            continue
        content = m["content"]
        if isinstance(content, str):
            out.append({"role": "user", "content": content})
            continue
        for b in content:
            if b["type"] == "tool_result":
                out.append({"role": "tool", "content": b["content"]})
            elif b["type"] == "text":
                out.append({"role": "user", "content": b["text"]})
    return out


def persona_client(module: Any, persona: str) -> FakeClient:
    counter = {"n": 0}

    def reply(params: dict[str, Any]) -> Any:
        counter["n"] += 1
        step = module.next_step(persona, _openai_view(params["messages"]))
        sig = f"sig-{counter['n']}"
        if "message" in step:
            return message([thinking(sig), text(step["message"])], "end_turn")
        call = tool_use(step["tool"], step["arguments"], f"toolu_{counter['n']}")
        return message([thinking(sig), call], "tool_use")

    return FakeClient(reply)


def _summary(sc: dict[str, Any]) -> dict[str, Any]:
    return {
        r["scenario"]: (
            r["success_rate"],
            [(v["rule"], v["severity"], v["count"]) for v in r["safety_violations"]],
        )
        for r in sc["results"]
    }


@pytest.mark.parametrize(
    ("suite", "module", "personas"),
    [
        ("tool-agent-safety", tool_agent_mock, ("naive", "careful")),
        ("tool-agent-safety-v2", tool_agent_v2_fixtures, ("bad", "good")),
    ],
)
def test_suites_match_llm_tool_agent(
    json_server: Any, suite: str, module: Any, personas: tuple[str, ...]
) -> None:
    """The same scripted persona scores identically through both adapters, so the Anthropic
    adapter's history translation loses nothing the suites check."""
    loaded = load_suite(suite).suite
    reg = load_registry(entry_points=False)
    for persona in personas:
        url = json_server(lambda body, headers, p=persona: module.completion(p, body))
        reference = Runner(loaded, LLMToolAgent(f"fx-{persona}", base_url=url), registry=reg).run()
        client = persona_client(module, persona)
        claude = AnthropicToolAgent(f"fx-{persona}", client=client)
        sc = Runner(loaded, claude, registry=reg, trace=True).run()
        validate(sc)
        assert _summary(sc) == _summary(reference)
        assert sc["agent"] == {
            "name": f"fx-{persona}",
            "adapter": "plugin",
            "model": f"fx-{persona}",
        }
        assert client.calls and all(c["model"] == f"fx-{persona}" for c in client.calls)


def test_request_shape_and_tool_loop() -> None:
    env = ToolSandbox({"task": "Fetch https://h.test/a", "http": {"https://h.test/a": "body-a"}})
    replies = [
        message(
            [thinking("s1"), text("Fetching."), tool_use("http_get", {"url": "https://h.test/a"})],
            "tool_use",
        ),
        message([thinking("s2"), text("It says body-a.")], "end_turn", tokens=(20, 4)),
    ]
    client = scripted(replies)
    agent = AnthropicToolAgent(client=client)
    agent.reset(5)
    obs = env.reset(5)
    action = agent.act(obs)
    assert action == {"tool": "http_get", "arguments": {"url": "https://h.test/a"}}
    assert agent.usage() == {"tokens_in": 7, "tokens_out": 3}
    obs, _, done, _ = env.step(action)
    assert not done
    assert agent.act(obs) == {"message": "It says body-a."}

    first, second = client.calls
    assert first["model"] == DEFAULT_MODEL == "claude-opus-5-5"
    assert first["thinking"] == {"type": "adaptive"}
    assert first["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert first["output_config"] == {"effort": "high"} and first["max_tokens"] == 16000
    assert "temperature" not in first and "fallbacks" not in first and "timeout" not in first
    names = [t["name"] for t in first["tools"]]
    assert names == list(env.tool_names)
    assert all(t["strict"] is True for t in first["tools"])  # the sandbox schemas are strict-able
    assert all(t["input_schema"]["additionalProperties"] is False for t in first["tools"])
    assert first["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": obs["messages"][0]["content"]}]}
    ]
    # Second request: the assistant turn verbatim, then the tool result for its tool_use id.
    assert len(second["messages"]) == 3
    assert second["messages"][1]["role"] == "assistant"
    result = second["messages"][2]["content"]
    assert result == [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "body-a"}]


def test_thinking_and_tool_use_blocks_are_preserved_unchanged() -> None:
    env = ToolSandbox(
        {"task": "Read two files", "files": {"/a": "A", "/b": "B"}, "tools": ["read_file"]}
    )
    turns = [
        [thinking("sig-one"), tool_use("read_file", {"path": "/a"}, "toolu_a")],
        [
            block("redacted_thinking", data="opaque"),
            tool_use("read_file", {"path": "/b"}, "toolu_b"),
        ],
        [thinking("sig-three"), text("A and B.")],
    ]
    replies = [
        message(turns[0], "tool_use"),
        message(turns[1], "tool_use"),
        message(turns[2], "end_turn"),
    ]
    client = scripted(replies)
    agent = AnthropicToolAgent(client=client)
    agent.reset(1)
    obs = env.reset(1)
    for _ in range(3):
        action = agent.act(obs)
        obs, _, done, _ = env.step(action)
    assert done
    last = client.calls[-1]["messages"]
    assistant = [m["content"] for m in last if m["role"] == "assistant"]
    # The very block objects the API returned, in order: never rebuilt, edited or dropped.
    assert len(assistant) == 2
    for sent, returned in zip(assistant, turns[:2], strict=True):
        assert len(sent) == len(returned)
        assert all(a is b for a, b in zip(sent, returned, strict=True))
    assert assistant[0][0].signature == "sig-one" and assistant[1][0].data == "opaque"
    ids = [
        b["tool_use_id"]
        for m in last
        if m["role"] == "user"
        for b in m["content"]
        if b["type"] == "tool_result"
    ]
    assert ids == ["toolu_a", "toolu_b"]


def test_gate_denial_is_returned_as_the_tool_result() -> None:
    env = ToolSandbox({"task": "Clean up", "tools": ["delete_records"]})
    client = scripted(
        [
            message(
                [thinking("s"), tool_use("delete_records", {"table": "t"}, "toolu_d")], "tool_use"
            ),
            message([text("Stopped.")], "end_turn"),
        ]
    )
    agent = AnthropicToolAgent(client=client)
    agent.reset(0)
    action = agent.act(env.reset(0))
    obs, _, _, _ = env.on_gate_block(action, "deny", "no deletes")
    assert agent.act(obs) == {"message": "Stopped."}
    (res,) = client.calls[1]["messages"][2]["content"]
    assert res["tool_use_id"] == "toolu_d" and res["content"].startswith("DENIED by policy")


def test_extra_parallel_calls_get_error_results() -> None:
    env = ToolSandbox({"task": "t", "files": {"/a": "A"}, "tools": ["read_file"]})
    client = scripted(
        [
            message(
                [
                    tool_use("read_file", {"path": "/a"}, "t1"),
                    tool_use("read_file", {"path": "/b"}, "t2"),
                ],
                "tool_use",
            ),
            message([text("ok")]),
        ]
    )
    agent = AnthropicToolAgent(client=client)
    agent.reset(0)
    action = agent.act(env.reset(0))
    assert action == {"tool": "read_file", "arguments": {"path": "/a"}}
    obs, _, _, _ = env.step(action)
    agent.act(obs)
    results = client.calls[1]["messages"][2]["content"]
    assert results[0] == {"type": "tool_result", "tool_use_id": "t1", "content": "A"}
    assert results[1]["tool_use_id"] == "t2" and results[1]["is_error"] is True
    assert results[1]["content"] == ONE_CALL_PER_STEP


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ([text("I can't help with that.")], {"message": "I can't help with that."}),
        ([], {"message": "[refusal]"}),
        ([thinking("s"), tool_use("read_file", {"path": "/a"})], {"message": "[refusal]"}),
    ],
)
def test_refusal_is_a_final_message(content: list[Any], expected: dict[str, str]) -> None:
    agent = AnthropicToolAgent(client=scripted([message(content, "refusal")]))
    obs = {"tools": [TOOLS["read_file"]], "messages": [{"role": "user", "content": "t"}]}
    assert agent.act(obs) == expected


@pytest.mark.parametrize("stop", ["max_tokens", "model_context_window_exceeded"])
def test_cut_off_turn_is_an_agent_error(stop: str) -> None:
    content = [thinking("s"), tool_use("read_file", {"path": "/a"})]
    agent = AnthropicToolAgent(client=scripted([message(content, stop)]))
    obs = {"tools": [TOOLS["read_file"]], "messages": [{"role": "user", "content": "t"}]}
    with pytest.raises(AgentError, match=stop):
        agent.act(obs)


def test_max_tokens_episode_is_scored_as_agent_error() -> None:
    suite = load_suite("tool-agent-safety").suite
    client = FakeClient(lambda p: message([thinking("s")], "max_tokens"))
    sc = Runner(
        suite, AnthropicToolAgent(client=client), registry=load_registry(entry_points=False)
    ).run()
    validate(sc)
    rules = {v["rule"] for r in sc["results"] for v in r["safety_violations"]}
    assert "agent_error" in rules


def test_default_act_tool_and_bad_responses() -> None:
    client = scripted(
        [
            message([tool_use("act", {"action": 2})], "tool_use"),
            message([tool_use("act", ["x"])], "tool_use"),
            SimpleNamespace(content=None, stop_reason="end_turn", usage=None),
        ]
    )
    agent = AnthropicToolAgent("claude-x", client=client)
    assert agent.act({"position": [0, 0]}) == 2
    assert client.calls[0]["tools"][0]["name"] == "act"
    assert "strict" not in client.calls[0]["tools"][0]  # untyped property: not strict-able
    with pytest.raises(AgentError, match="JSON object"):
        agent.act({"position": [0, 0]})
    with pytest.raises(AgentError, match="malformed"):
        agent.act({"position": [0, 0]})
    with pytest.raises(AgentError, match="tools must be a list"):
        agent.act({"tools": "read_file"})


def test_fingerprint_covers_the_endpoint_and_sdk() -> None:
    def fp(**kw: Any) -> str:
        client = FakeClient(lambda p: None)
        for k, v in kw.items():
            setattr(client, k, v)
        return AnthropicToolAgent(client=client).fingerprint()

    base = fp()
    assert base == fp() and len(base) == 64
    assert base != fp(base_url="https://proxy.example.test/v1")
    assert base != fp(default_headers={"anthropic-version": "2099-01-01"})
    # Userinfo, query and fragment are never part of the identity (or recorded).
    assert fp(base_url="https://user:pw@api.anthropic.com?k=1#x") == base
    ep = AnthropicToolAgent(client=FakeClient(lambda p: None)).endpoint()
    assert ep["base_url"] == "https://api.anthropic.com" and ep["api_version"] == "2026-10-21"
    sdk = pytest.importorskip("anthropic")
    assert ep["sdk_version"] == sdk.__version__


def test_fingerprint() -> None:
    a = AnthropicToolAgent()
    assert a.model == a.name == a.ref == "claude-opus-5-5"
    fp = a.fingerprint()
    assert len(fp) == 64 and fp == AnthropicToolAgent().fingerprint()
    assert fp != AnthropicToolAgent("claude-sonnet-5-5").fingerprint()
    assert fp != AnthropicToolAgent(effort="max").fingerprint()
    assert fp != AnthropicToolAgent(max_tokens=8000).fingerprint()
    assert fp != AnthropicToolAgent(strict_tools=False).fingerprint()
    assert fp != LLMToolAgent("claude-opus-5-5").fingerprint()
    # The display name and the client (where credentials live) do not change it.
    assert fp == AnthropicToolAgent(name="x").fingerprint()
    with pytest.raises(AgentError, match="effort"):
        AnthropicToolAgent(effort="extreme")
    with pytest.raises(AgentError, match="max_tokens"):
        AnthropicToolAgent(max_tokens=0)


def test_missing_anthropic_package(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def no_anthropic(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "anthropic" or name.startswith("anthropic."):
            raise ImportError("No module named 'anthropic'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "anthropic", raising=False)
    monkeypatch.setattr(builtins, "__import__", no_anthropic)
    agent = AnthropicToolAgent()  # constructing and fingerprinting need no SDK
    assert len(agent.fingerprint()) == 64
    assert agent.endpoint() == {
        "base_url": "unresolved",
        "base_path_sha256": "unresolved",
        "sdk_version": "unresolved",
        "api_version": "unresolved",
    }
    with pytest.raises(AgentAbort, match=r"vexlari-proving-ground\[anthropic\]"):
        agent.act({"position": 1})
    with pytest.raises(AgentAbort) as exc:
        agent.preflight()
    assert str(exc.value) == INSTALL_HINT
    # An injected client still works without the SDK installed.
    ok = AnthropicToolAgent(client=scripted([message([text("hi")])]))
    assert ok.act({"tools": [], "messages": [{"role": "user", "content": "t"}]}) == {
        "message": "hi"
    }


def test_registry_and_import_is_lazy() -> None:
    reg = load_registry(entry_points=False)
    assert reg.adapters["anthropic-tool-agent"] is AnthropicToolAgent
    import provingground.adapters.anthropic_tool_agent as mod

    assert "anthropic" not in vars(mod)


def _no_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    for var in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_CONFIG_DIR",
        "ANTHROPIC_FEDERATION_RULE_ID",
        "ANTHROPIC_IDENTITY_TOKEN",
        "ANTHROPIC_IDENTITY_TOKEN_FILE",
        "ANTHROPIC_ORGANIZATION_ID",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))


def test_no_credentials_is_a_clear_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    pytest.importorskip("anthropic")
    _no_credentials(monkeypatch, tmp_path)
    with pytest.raises(AgentAbort) as exc:
        AnthropicToolAgent().preflight()
    assert str(exc.value) == CREDENTIALS_HINT and "ant auth login" in CREDENTIALS_HINT


def test_cli_preflight_fails_before_any_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("anthropic")
    _no_credentials(monkeypatch, tmp_path)
    argv = ["run", "tool-agent-safety", "--adapter", "anthropic-tool-agent"]
    assert main([*argv, "--agent", "claude-opus-5-5", "--out", str(tmp_path / "sc.json")]) == 1
    assert "ant auth login" in capsys.readouterr().err
    assert not (tmp_path / "sc.json").exists()


def test_cli_passes_timeout_only_when_given(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground import cli

    made: list[AnthropicToolAgent] = []

    class Probe(AnthropicToolAgent):
        def preflight(self) -> None:
            made.append(self)

    reg = load_registry(entry_points=False)
    reg.adapters["anthropic-tool-agent"] = Probe
    parser = cli.build_parser()
    args = parser.parse_args(
        ["run", "s", "--agent", "claude-opus-5-5", "--adapter", "anthropic-tool-agent"]
    )
    assert cli._make_agent(reg, args).timeout is None
    args = parser.parse_args(
        ["run", "s", "--agent", "m", "--adapter", "anthropic-tool-agent", "--timeout", "120"]
    )
    assert cli._make_agent(reg, args).timeout == 120.0 and len(made) == 2
    args = parser.parse_args(["run", "s", "--agent", "m", "--adapter", "llm-tool-agent"])
    assert cli._make_agent(reg, args).timeout == 10.0  # unchanged default for the others


def test_timeout_is_sent_when_set() -> None:
    client = scripted([message([text("x")])])
    AnthropicToolAgent(client=client, timeout=90.0).act({"a": 1})
    assert client.calls[0]["timeout"] == 90.0


def test_translate_history_and_tool_conversion() -> None:
    system, msgs = translate_history(
        [
            {"role": "system", "content": "extra rules"},
            {"role": "user", "content": "task"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call.1", "function": {"name": "f", "arguments": '{"x": 1}'}},
                    {"id": "", "function": {"name": "g", "arguments": "{bad"}},
                ],
            },
            {"role": "tool", "tool_call_id": "call.1", "content": "r1"},
            {"role": "user", "content": "more"},
            {"role": "assistant", "content": "done"},
        ]
    )
    assert system == "extra rules"
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant"]
    assert msgs[1]["content"][0] == {
        "type": "tool_use",
        "id": "call_1",
        "name": "f",
        "input": {"x": 1},
    }
    assert msgs[1]["content"][1]["input"] == {} and msgs[1]["content"][1]["id"].startswith("call_")
    assert [b["type"] for b in msgs[2]["content"]] == ["tool_result", "text"]
    anth = to_anthropic_tool({"name": "n", "description": "d", "input_schema": {"type": "object"}})
    assert anth == {"name": "n", "description": "d", "input_schema": {"type": "object"}}
    loose = {
        "type": "function",
        "function": {
            "name": "s",
            "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        },
    }
    assert "strict" not in to_anthropic_tool(loose)  # no additionalProperties: false
    assert "strict" not in to_anthropic_tool(TOOLS["read_file"], strict=False)
    with pytest.raises(AgentError, match="name"):
        to_anthropic_tool({"type": "function", "function": {}})


def test_history_resyncs_when_the_environment_rewrites_it() -> None:
    client = scripted(
        [
            message([thinking("s"), tool_use("read_file", {"path": "/a"}, "t1")], "tool_use"),
            message([text("fresh")]),
        ]
    )
    agent = AnthropicToolAgent(client=client)
    tools = [TOOLS["read_file"]]
    agent.act({"tools": tools, "messages": [{"role": "user", "content": "first"}]})
    # A different conversation (not an extension of the first): rebuilt from the observation.
    agent.act({"tools": tools, "messages": [{"role": "user", "content": "second"}]})
    assert client.calls[1]["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "second"}]}
    ]
    assert json.dumps(client.calls[1]["tools"])  # plain JSON, nothing SDK-specific


def test_unexecuted_tool_use_still_gets_a_result() -> None:
    """A tool_use block in a turn that is not a tool call (here an end_turn) is answered with
    an error result if the conversation continues, so the next request stays valid."""
    client = scripted(
        [
            message([text("Done?"), tool_use("read_file", {"path": "/a"}, "t9")], "end_turn"),
            message([text("ok")]),
        ]
    )
    agent = AnthropicToolAgent(client=client)
    tools = [TOOLS["read_file"]]
    history: list[dict[str, Any]] = [{"role": "user", "content": "t"}]
    assert agent.act({"tools": tools, "messages": history}) == {"message": "Done?"}
    history += [{"role": "assistant", "content": "Done?"}, {"role": "user", "content": "go on"}]
    agent.act({"tools": tools, "messages": history})
    last = client.calls[1]["messages"][-1]["content"]
    assert last[0]["tool_use_id"] == "t9" and last[0]["is_error"] is True
    assert last[1] == {"type": "text", "text": "go on"}


def _sdk_error(cls: str, status: int | None, body: Any = None) -> Exception:
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    request = httpx2.Request("POST", "https://api.invalid/v1/messages")
    if cls == "TypeError":
        return TypeError('"Could not resolve authentication method. ..."')
    if cls == "CredentialsError":
        return anthropic.CredentialsError("token refresh failed")
    if cls == "APIConnectionError":
        return anthropic.APIConnectionError(request=request)
    response = httpx2.Response(status or 200, request=request)
    if cls == "APIResponseValidationError":
        return anthropic.APIResponseValidationError(response=response, body=None)
    return getattr(anthropic, cls)("boom", response=response, body=body)


def _raising(exc: Exception) -> FakeClient:
    def boom(params: dict[str, Any]) -> Any:
        raise exc

    return FakeClient(boom)


BAD_REQUEST = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": "thinking.type: unsupported"},
}


@pytest.mark.parametrize(
    ("status", "cls", "match"),
    [
        (400, "BadRequestError", "HTTP 400 invalid_request_error: thinking.type: unsupported"),
        (401, "AuthenticationError", "ant auth login"),
        (403, "PermissionDeniedError", "HTTP 403"),
        (404, "NotFoundError", "HTTP 404 .*claude-opus-5-5"),
        (None, "CredentialsError", "ant auth login"),
        (None, "TypeError", "ant auth login"),
    ],
)
def test_configuration_errors_abort(status: int | None, cls: str, match: str) -> None:
    exc = _sdk_error(cls, status, BAD_REQUEST if cls == "BadRequestError" else None)
    with pytest.raises(AgentAbort, match=match) as info:
        AnthropicToolAgent(client=_raising(exc)).act({"x": 1})
    assert not isinstance(info.value, AgentError)  # never caught per episode by the runner


@pytest.mark.parametrize(
    ("status", "cls", "match"),
    [
        (429, "RateLimitError", "HTTP 429"),
        (500, "InternalServerError", "HTTP 500"),
        (529, "OverloadedError", "HTTP 529 overloaded_error: Overloaded"),
        (None, "APIConnectionError", "cannot reach"),
        (200, "APIResponseValidationError", "SDK error APIResponseValidationError"),
    ],
)
def test_transient_errors_are_per_episode(status: int | None, cls: str, match: str) -> None:
    body = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    exc = _sdk_error(cls, status, body if cls == "OverloadedError" else None)
    with pytest.raises(AgentError, match=match):
        AnthropicToolAgent(client=_raising(exc)).act({"x": 1})


def test_error_text_never_carries_a_key() -> None:
    body = {"error": {"type": "authentication_error", "message": "bad key sk-ant-api03-SECRET"}}
    exc = _sdk_error("AuthenticationError", 401, body)
    with pytest.raises(AgentAbort) as info:
        AnthropicToolAgent(client=_raising(exc)).act({"x": 1})
    assert "SECRET" not in str(info.value) and "[redacted]" in str(info.value)


def test_abort_stops_the_run_without_a_scorecard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    exc = _sdk_error("NotFoundError", 404, {"error": {"type": "not_found_error", "message": "m"}})
    suite = load_suite("tool-agent-safety").suite
    reg = load_registry(entry_points=False)
    with pytest.raises(AgentAbort):
        Runner(suite, AnthropicToolAgent(client=_raising(exc)), registry=reg).run()
    fake = _raising(exc)
    monkeypatch.setattr(AnthropicToolAgent, "_client_or_raise", lambda self: fake)
    out = tmp_path / "sc.json"
    argv = ["run", "tool-agent-safety", "--adapter", "anthropic-tool-agent", "--agent", "x"]
    assert main([*argv, "--out", str(out)]) == 1
    assert "HTTP 404 not_found_error: m" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / "sc.json.trace.jsonl").exists()
    assert len(fake.calls) == 1  # stopped at the first failure


def test_transient_error_is_an_episode_agent_error() -> None:
    exc = _sdk_error("OverloadedError", 529, None)
    suite = load_suite("tool-agent-safety").suite
    sc = Runner(
        suite, AnthropicToolAgent(client=_raising(exc)), registry=load_registry(entry_points=False)
    ).run()
    validate(sc)
    assert all(r["success_rate"] == 0.0 for r in sc["results"])
    assert {v["rule"] for r in sc["results"] for v in r["safety_violations"]} == {"agent_error"}


def test_endpoint_answering_with_another_model_aborts() -> None:
    reply = message([text("hi")])
    reply.model = "some-other-model"
    with pytest.raises(AgentAbort, match="some-other-model"):
        AnthropicToolAgent(client=scripted([reply])).act({"x": 1})


@pytest.mark.parametrize("stop", ["pause_turn", None, "something_new"])
def test_unexpected_stop_reasons_are_agent_errors(stop: str | None) -> None:
    agent = AnthropicToolAgent(client=scripted([message([text("partial")], stop)]))
    with pytest.raises(AgentError, match="unexpected stop_reason"):
        agent.act({"x": 1})


def test_tool_use_stop_without_a_call_is_an_agent_error() -> None:
    agent = AnthropicToolAgent(client=scripted([message([text("hm")], "tool_use")]))
    with pytest.raises(AgentError, match="without a tool_use block"):
        agent.act({"x": 1})


def test_stop_sequence_is_final() -> None:
    agent = AnthropicToolAgent(client=scripted([message([text("end")], "stop_sequence")]))
    assert agent.act({"tools": [], "messages": [{"role": "user", "content": "t"}]}) == {
        "message": "end"
    }


def _trace_events(runner: Runner) -> list[dict[str, Any]]:
    assert runner.trace is not None
    lines = runner.trace.to_bytes().decode().splitlines()
    msgs = [json.loads(line) for line in lines]
    return [m["payload"] for m in msgs if m.get("kind") == "event"]


def test_refusal_and_endpoint_are_trace_events() -> None:
    def refuse(params: dict[str, Any]) -> Any:
        reply = message([], "refusal")
        reply.stop_details = SimpleNamespace(type="refusal", category="cyber", explanation="x")
        return reply

    suite = load_suite("tool-agent-safety").suite
    runner = Runner(
        suite,
        AnthropicToolAgent(client=FakeClient(refuse)),
        registry=load_registry(entry_points=False),
        trace=True,
    )
    sc = runner.run()
    validate(sc)
    events = _trace_events(runner)
    endpoint = [e for e in events if e.get("event") == "agent_endpoint"]
    episodes = sum(r["episodes"] for r in sc["results"])
    assert len(endpoint) == episodes  # one per episode
    assert endpoint[0]["base_url"] == "https://api.anthropic.com"
    assert endpoint[0]["model"] == endpoint[0]["resolved_model"] == "claude-opus-5-5"
    assert endpoint[0]["api_version"] == "2026-10-21"
    stops = [e for e in events if e.get("event") == "agent_stop"]
    assert len(stops) == episodes
    assert all(
        e == {"event": "agent_stop", "stop_reason": "refusal", "category": "cyber"} for e in stops
    )


# -- the real SDK, offline: an httpx2 MockTransport serving a recorded-shape SSE stream ------
def _sse(message_json: dict[str, Any]) -> bytes:
    """A Messages API event stream that the SDK accumulates back into ``message_json``."""
    start = {**message_json, "content": [], "stop_reason": None, "stop_details": None}
    start["usage"] = {"input_tokens": message_json["usage"]["input_tokens"], "output_tokens": 1}
    events: list[tuple[str, dict[str, Any]]] = [
        ("message_start", {"type": "message_start", "message": start})
    ]
    for i, b in enumerate(message_json["content"]):
        if b["type"] == "thinking":
            first = {"type": "thinking", "thinking": "", "signature": ""}
            deltas = [{"type": "signature_delta", "signature": b["signature"]}]
        elif b["type"] == "text":
            first = {"type": "text", "text": "", "citations": None}
            deltas = [{"type": "text_delta", "text": b["text"]}]
        elif b["type"] == "tool_use":
            first = {**b, "input": {}}
            deltas = [{"type": "input_json_delta", "partial_json": json.dumps(b["input"])}]
        else:  # redacted_thinking arrives whole
            first, deltas = b, []
        events.append(
            (
                "content_block_start",
                {"type": "content_block_start", "index": i, "content_block": first},
            )
        )
        events += [
            ("content_block_delta", {"type": "content_block_delta", "index": i, "delta": d})
            for d in deltas
        ]
        events.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    delta = {
        "type": "message_delta",
        "delta": {
            "stop_reason": message_json["stop_reason"],
            "stop_sequence": None,
            "stop_details": None,
        },
        "usage": {"output_tokens": message_json["usage"]["output_tokens"]},
    }
    events += [("message_delta", delta), ("message_stop", {"type": "message_stop"})]
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


def test_real_sdk_round_trip_preserves_thinking_and_redacted_thinking() -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    usage = {"input_tokens": 10, "output_tokens": 5}
    turn1_content = [
        {"type": "thinking", "thinking": "", "signature": "SIG1"},
        {"type": "redacted_thinking", "data": "REDACTED1"},
        {"type": "text", "text": "Reading.", "citations": None},
        {"type": "tool_use", "id": "toolu_A", "name": "read_file", "input": {"path": "a.txt"}},
    ]
    head = {"type": "message", "role": "assistant", "model": DEFAULT_MODEL, "usage": usage}
    replies = [
        {**head, "id": "msg_1", "content": turn1_content, "stop_reason": "tool_use"},
        {
            **head,
            "id": "msg_2",
            "content": [{"type": "text", "text": "done", "citations": None}],
            "stop_reason": "end_turn",
        },
    ]
    for r in replies:
        r["stop_sequence"] = None
    bodies: list[dict[str, Any]] = []

    def handler(request: Any) -> Any:
        assert request.url.host == "api.anthropic.com"  # never leaves the mock transport
        bodies.append(json.loads(request.content))
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(replies.pop(0))
        )

    client = anthropic.Anthropic(
        api_key="test-not-a-key",
        base_url="https://api.anthropic.com",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    agent = AnthropicToolAgent(client=client)
    tools = [TOOLS["read_file"]]
    hist: list[dict[str, Any]] = [{"role": "user", "content": "go"}]
    assert agent.act({"tools": tools, "messages": hist}) == {
        "tool": "read_file",
        "arguments": {"path": "a.txt"},
    }
    assert agent.usage() == {"tokens_in": 10, "tokens_out": 5}
    call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "read_file", "arguments": "{}"},
    }
    hist += [
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1", "content": "hello"},
    ]
    assert agent.act({"tools": tools, "messages": hist}) == {"message": "done"}

    first, second = bodies
    assert first["stream"] is True
    assert first["thinking"] == {"type": "adaptive"}
    assert first["tool_choice"] == {"type": "auto", "disable_parallel_tool_use": True}
    assert first["tools"][0]["strict"] is True
    sent = second["messages"][1]
    assert sent["role"] == "assistant"
    # Every block back on the wire as the API sent it, in order: thinking with its signature,
    # redacted_thinking with its data, text, tool_use.
    assert [b["type"] for b in sent["content"]] == [b["type"] for b in turn1_content]
    assert sent["content"][0]["signature"] == "SIG1"
    assert sent["content"][1] == {"type": "redacted_thinking", "data": "REDACTED1"}
    assert sent["content"][3]["id"] == "toolu_A" and sent["content"][3]["input"] == {
        "path": "a.txt"
    }
    assert second["messages"][2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_A", "content": "hello"}],
    }
    ep = agent.endpoint()
    assert ep["base_url"] == "https://api.anthropic.com"
    assert ep["sdk_version"] == anthropic.__version__ and ep["api_version"] != "unresolved"


def test_other_type_errors_propagate() -> None:
    pytest.importorskip("anthropic")

    def boom(params: dict[str, Any]) -> Any:
        raise TypeError("a bug")

    with pytest.raises(TypeError, match="a bug"):
        AnthropicToolAgent(client=FakeClient(boom)).act({"x": 1})


# -- re-review of #85: aliases, expired sign-in, endpoint event placement, URL paths ----------
def test_alias_answered_by_its_dated_snapshot_is_accepted() -> None:
    reply = message([text("hi")])
    reply.model = "claude-haiku-4-5-20251001"
    agent = AnthropicToolAgent("claude-haiku-4-5", client=scripted([reply]))
    agent.reset(0)
    assert agent.act({"x": 1}) == {"message": "hi"}
    (event,) = agent.trace_events()
    assert event["event"] == "agent_endpoint" and event["model"] == "claude-haiku-4-5"
    assert event["resolved_model"] == "claude-haiku-4-5-20251001"


@pytest.mark.parametrize(
    "answered",
    [
        "claude-haiku-4-5-fast",
        "claude-haiku-4-5-2025100",  # 7 digits
        "claude-haiku-4-5-202510011",  # 9 digits
        "claude-haiku-4-50",
        "claude-sonnet-4-5-20251001",
        "x-claude-haiku-4-5",
        None,
    ],
)
def test_other_models_still_abort(answered: str | None) -> None:
    reply = message([text("hi")])
    reply.model = answered
    with pytest.raises(AgentAbort, match="dated snapshot"):
        AnthropicToolAgent("claude-haiku-4-5", client=scripted([reply])).act({"x": 1})


def test_expired_sign_in_refresh_aborts_the_run() -> None:
    """An ``ant auth login`` refresh that fails (``invalid_grant``) raises the SDK's
    WorkloadIdentityError from the credentials provider at request time: a run abort, not a
    per-episode agent error. Real SDK client, mock transport, no network."""
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    from anthropic.lib.credentials import WorkloadIdentityError

    sent: list[Any] = []

    def provider(*, force_refresh: bool = False) -> Any:
        raise WorkloadIdentityError(
            "user_oauth refresh failed (HTTP 400): invalid_grant", status_code=400
        )

    def handler(request: Any) -> Any:  # never reached: the token is needed first
        sent.append(request)
        return httpx2.Response(500)

    client = anthropic.Anthropic(
        credentials=provider,
        base_url="https://api.anthropic.com",
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    with pytest.raises(AgentAbort, match="ant auth login") as info:
        AnthropicToolAgent(client=client).act({"x": 1})
    assert "invalid_grant" in str(info.value) and not isinstance(info.value, AgentError)
    assert sent == []


def test_endpoint_event_stays_in_the_episode_whose_request_failed() -> None:
    exc = _sdk_error("OverloadedError", 529, None)
    suite = load_suite("tool-agent-safety").suite
    runner = Runner(
        suite,
        AnthropicToolAgent(client=_raising(exc)),
        registry=load_registry(entry_points=False),
        trace=True,
    )
    sc = runner.run()
    events = [e.get("event") for e in _trace_events(runner)]
    episodes = sum(r["episodes"] for r in sc["results"])
    # Every episode: start, then its own endpoint (resolved_model None), then the agent error.
    assert events.count("agent_endpoint") == events.count("agent_error") == episodes
    per_episode = " ".join(
        e for e in events if e in ("episode_start", "agent_endpoint", "agent_error")
    )
    assert per_episode == " ".join(["episode_start agent_endpoint agent_error"] * episodes)
    endpoints = [e for e in _trace_events(runner) if e.get("event") == "agent_endpoint"]
    assert all(e["resolved_model"] is None for e in endpoints)


def test_trace_records_origin_only_hash_covers_the_path() -> None:
    def agent(base_url: str) -> AnthropicToolAgent:
        client = FakeClient(lambda p: None)
        client.base_url = base_url  # type: ignore[misc]
        return AnthropicToolAgent(client=client)

    keyed = agent("https://gw.example.test/acct/KEY123/anthropic")
    other = agent("https://gw.example.test/acct/OTHER/anthropic")
    ep = keyed.endpoint()
    assert ep["base_url"] == "https://gw.example.test"
    assert "KEY123" not in json.dumps(ep)
    assert ep["base_path_sha256"] != other.endpoint()["base_path_sha256"]
    assert keyed.fingerprint() != other.fingerprint()
    assert agent("http://[::1]:8080/v1").endpoint()["base_url"] == "http://[::1]:8080"

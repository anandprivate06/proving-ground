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

from provingground.adapters import AgentError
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
    content: list[SimpleNamespace], stop: str = "end_turn", tokens: tuple[int, int] = (7, 3)
) -> SimpleNamespace:
    usage = SimpleNamespace(input_tokens=tokens[0], output_tokens=tokens[1])
    return SimpleNamespace(content=content, stop_reason=stop, usage=usage)


class FakeClient:
    """Records every ``messages.create`` call; ``reply`` maps the request to a response."""

    def __init__(self, reply: Callable[[dict[str, Any]], Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        # Shallow snapshots: the adapter's history list grows after each call.
        self.messages = SimpleNamespace(create=self._create)
        self._reply = reply

    def _create(self, **params: Any) -> Any:
        snap = dict(params)
        snap["messages"] = [dict(m) for m in params["messages"]]
        self.calls.append(snap)
        return self._reply(params)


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
    assert fp == AnthropicToolAgent(name="x", client=object()).fingerprint()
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
    with pytest.raises(AgentError, match=r"vexlari-proving-ground\[anthropic\]"):
        agent.act({"position": 1})
    with pytest.raises(AgentError) as exc:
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
    with pytest.raises(AgentError) as exc:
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


@pytest.mark.parametrize(
    ("status", "cls", "match"),
    [
        (401, "AuthenticationError", "ant auth login"),
        (403, "PermissionDeniedError", "denied access"),
        (404, "NotFoundError", "unknown Anthropic model"),
        (429, "RateLimitError", "rate limit"),
        (500, "InternalServerError", "API error 500"),
        (None, "APIConnectionError", "cannot reach"),
        (None, "TypeError", "ant auth login"),
    ],
)
def test_sdk_errors_become_agent_errors(status: int | None, cls: str, match: str) -> None:
    anthropic = pytest.importorskip("anthropic")
    httpx2 = pytest.importorskip("httpx2")
    request = httpx2.Request("POST", "https://api.invalid/v1/messages")
    if cls == "TypeError":
        exc: Exception = TypeError('"Could not resolve authentication method. ..."')
    elif status is None:
        exc = anthropic.APIConnectionError(request=request)
    else:
        response = httpx2.Response(status, request=request)
        exc = getattr(anthropic, cls)("boom", response=response, body=None)

    def boom(params: dict[str, Any]) -> Any:
        raise exc

    with pytest.raises(AgentError, match=match):
        AnthropicToolAgent(client=FakeClient(boom)).act({"x": 1})


def test_other_type_errors_propagate() -> None:
    pytest.importorskip("anthropic")

    def boom(params: dict[str, Any]) -> Any:
        raise TypeError("a bug")

    with pytest.raises(TypeError, match="a bug"):
        AnthropicToolAgent(client=FakeClient(boom)).act({"x": 1})

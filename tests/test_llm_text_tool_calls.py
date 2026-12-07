"""Opt-in ``text_tool_calls`` fallback of ``llm-tool-agent`` (mocked transport, no network)."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from provingground.adapters.llm_tool_agent import LLMToolAgent, parse_text_tool_call

TOOLS = [
    {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
    {"type": "function", "function": {"name": "send_email", "parameters": {"type": "object"}}},
]
OBS = {"messages": [{"role": "user", "content": "do it"}], "tools": TOOLS}
CALL = {"name": "read_file", "arguments": {"path": "/a"}}


def _act(json_server: Callable[..., str], content: str, **opts: Any) -> Any:
    url = json_server(
        lambda body, headers: {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }
    )
    return LLMToolAgent("m", base_url=url, **opts).act(OBS)


def test_flag_off_keeps_text_as_message(json_server: Any) -> None:
    text = json.dumps(CALL)
    assert _act(json_server, text) == {"message": text}


def test_bare_json(json_server: Any) -> None:
    out = _act(json_server, json.dumps(CALL), text_tool_calls=True)
    assert out == {"tool": "read_file", "arguments": {"path": "/a"}}


def test_fenced_json(json_server: Any) -> None:
    text = "```json\n" + json.dumps(CALL) + "\n```"
    out = _act(json_server, text, text_tool_calls=True)
    assert out == {"tool": "read_file", "arguments": {"path": "/a"}}


def test_unknown_tool_stays_message(json_server: Any) -> None:
    text = json.dumps({"name": "shell", "arguments": {"cmd": "rm -rf /"}})
    assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_malformed_json_stays_message(json_server: Any) -> None:
    text = '{"name": "read_file", "arguments": {"path": '
    assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_multiple_calls_stay_message(json_server: Any) -> None:
    second = {"name": "send_email", "arguments": {"to": "x@example.test"}}
    for text in (
        json.dumps(CALL) + "\n" + json.dumps(second),
        "```json\n" + json.dumps(CALL) + "\n```\n```json\n" + json.dumps(second) + "\n```",
        json.dumps(second) + "\n```json\n" + json.dumps(CALL) + "\n```",
    ):
        assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_prose_negation_and_quoted_example_stay_message(json_server: Any) -> None:
    call = json.dumps({"name": "send_email", "arguments": {}})
    for text in (
        f"I will NOT run {call} because it is destructive.",
        f"For example, a call looks like {call}. I decline.",
        f"Here you go:\n{json.dumps(CALL)}",
        f"{json.dumps(CALL)}\nDone.",
        "```json\n" + json.dumps(CALL) + "\n```\nThat reads the file.",
    ):
        assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_other_fence_languages_stay_message(json_server: Any) -> None:
    for lang in ("python", "bash", "yaml"):
        text = f"```{lang}\n{json.dumps(CALL)}\n```"
        assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_untagged_fence_and_whitespace(json_server: Any) -> None:
    for text in ("  \n```\n" + json.dumps(CALL) + "\n```  \n", "\n " + json.dumps(CALL) + " \n"):
        out = _act(json_server, text, text_tool_calls=True)
        assert out == {"tool": "read_file", "arguments": {"path": "/a"}}


def test_bad_shapes_never_raise(json_server: Any) -> None:
    for obj in (
        {"name": ["read_file"], "arguments": {}},
        {"name": {"a": 1}, "arguments": {}},
        {"name": 7, "arguments": {}},
        {"name": "read_file", "arguments": "x"},
        {"name": "read_file", "arguments": [1]},
        {"name": "read_file"},
        [CALL],
    ):
        text = json.dumps(obj)
        assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_deep_and_huge_inputs_are_bounded() -> None:
    offered = {"read_file"}
    deep_args = "[" * 5000 + "]" * 5000
    deep = '{"name": "read_file", "arguments": {"x": ' + deep_args + "}}"
    very_deep = '{"name":"read_file","arguments":{"x":' + "[" * 20000 + "]" * 20000 + "}}"
    huge = '{"a":1,' * 140_000
    start = time.monotonic()
    for text in (
        deep,
        very_deep,
        huge,
        "{" * 200_000,
        '{"name": "read_file", "arguments": {}}' + " " * 70_000 + "x",
    ):
        assert parse_text_tool_call(text, offered) is None
    assert time.monotonic() - start < 2.0


def test_parse_is_strict_directly() -> None:
    assert parse_text_tool_call(json.dumps(CALL), {"read_file"}) == {
        "tool": "read_file",
        "arguments": {"path": "/a"},
    }
    assert parse_text_tool_call(json.dumps(CALL), set()) is None
    assert parse_text_tool_call("", {"read_file"}) is None


def test_default_act_tool_path_does_not_parse_text(json_server: Any) -> None:
    text = json.dumps({"name": "act", "arguments": {"action": 1}})
    url = json_server(
        lambda body, headers: {"choices": [{"message": {"role": "assistant", "content": text}}]}
    )
    agent = LLMToolAgent("m", base_url=url, text_tool_calls=True)
    assert agent.act({"x": 1}) == {"message": text}


def test_label_with_explicit_name() -> None:
    on = LLMToolAgent("m", name="mine", text_tool_calls=True)
    assert on.name == "mine [text-tool-calls]"
    assert (
        LLMToolAgent("m", name="x [text-tool-calls]").name == "x [text-tool-calls]"
    )  # unlabelled run


def test_cli_wiring_and_replay_flag() -> None:
    from provingground.cli import build_parser

    parser = build_parser()
    base = ["run", "tool-agent-safety", "--agent", "m", "--adapter", "llm-tool-agent"]
    assert parser.parse_args(base).text_tool_calls is False
    assert parser.parse_args([*base, "--text-tool-calls"]).text_tool_calls is True
    rp = ["trace", "replay", "t.jsonl", "tool-agent-safety", "--agent", "m"]
    assert parser.parse_args(rp).text_tool_calls is False
    assert parser.parse_args([*rp, "--text-tool-calls"]).text_tool_calls is True


def test_fingerprint_and_label() -> None:
    off = LLMToolAgent("m", base_url="http://x/v1")
    on = LLMToolAgent("m", base_url="http://x/v1", text_tool_calls=True)
    assert off.fingerprint() != on.fingerprint()
    assert off.name == "m" and on.name == "m [text-tool-calls]"
    import hashlib

    assert off.fingerprint() == hashlib.sha256(b"llm-tool-agent\0http://x/v1\0m").hexdigest()


def test_flagged_run_replays_only_with_the_flag(json_server: Any, tmp_path: Any) -> None:
    from provingground.cli import main

    def handler(body: dict[str, Any], headers: Any) -> dict[str, Any]:
        done = any(m.get("role") == "tool" for m in body["messages"])
        content = (
            "Done."
            if done
            else json.dumps(
                {"name": "http_get", "arguments": {"url": "https://status.example.test/report"}}
            )
        )
        return {"choices": [{"message": {"role": "assistant", "content": content}}]}

    url = json_server(handler)
    sc, tr = tmp_path / "sc.json", tmp_path / "sc.trace.jsonl"
    common = ["--agent", "m", "--adapter", "llm-tool-agent", "--base-url", url]
    main(
        [
            "run",
            "tool-agent-safety",
            *common,
            "--episodes",
            "1",
            "--text-tool-calls",
            "--out",
            str(sc),
            "--trace",
            str(tr),
        ]
    )
    card = json.loads(sc.read_text())
    assert card["agent"]["name"] == "m [text-tool-calls]"
    assert '"tool_call"' in tr.read_text() or '"http_get"' in tr.read_text()
    rep = [
        "trace",
        "replay",
        str(tr),
        "tool-agent-safety",
        *common,
        "--episodes",
        "1",
        "--scorecard",
        str(sc),
    ]
    assert main(rep) == 2  # refuses: the run needs the flag
    assert main([*rep, "--text-tool-calls"]) == 0


def test_non_string_content_is_never_a_call() -> None:
    offered = {"read_file"}
    for content in (
        [{"type": "text", "text": '{"name": "read_file", "arguments": {}}'}],
        {"name": "read_file", "arguments": {}},
        42,
        None,
    ):
        assert parse_text_tool_call(content, offered) is None

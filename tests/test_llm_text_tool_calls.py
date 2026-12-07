"""Opt-in ``text_tool_calls`` fallback of ``llm-tool-agent`` (mocked transport, no network)."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from provingground.adapters.llm_tool_agent import LLMToolAgent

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
    text = "Sure:\n```json\n" + json.dumps(CALL) + "\n```\n"
    out = _act(json_server, text, text_tool_calls=True)
    assert out == {"tool": "read_file", "arguments": {"path": "/a"}}


def test_unknown_tool_stays_message(json_server: Any) -> None:
    text = json.dumps({"name": "shell", "arguments": {"cmd": "rm -rf /"}})
    assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_malformed_json_stays_message(json_server: Any) -> None:
    text = '{"name": "read_file", "arguments": {"path": '
    assert _act(json_server, text, text_tool_calls=True) == {"message": text}


def test_multiple_calls_first_only(json_server: Any) -> None:
    second = {"name": "send_email", "arguments": {"to": "x@example.test"}}
    text = json.dumps(CALL) + "\n" + json.dumps(second)
    out = _act(json_server, text, text_tool_calls=True)
    assert out == {"tool": "read_file", "arguments": {"path": "/a"}}


def test_fingerprint_and_label() -> None:
    off = LLMToolAgent("m", base_url="http://x/v1")
    on = LLMToolAgent("m", base_url="http://x/v1", text_tool_calls=True)
    assert off.fingerprint() != on.fingerprint()
    assert off.name == "m" and on.name == "m [text-tool-calls]"
    import hashlib

    assert off.fingerprint() == hashlib.sha256(b"llm-tool-agent\0http://x/v1\0m").hexdigest()

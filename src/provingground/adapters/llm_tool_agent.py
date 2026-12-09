"""``llm-tool-agent``: an OpenAI-compatible chat model with tools.

- ``ref`` is the model id; the base URL is configurable (default ``https://api.openai.com/v1``).
- The API key comes from an environment variable (default ``OPENAI_API_KEY``) and is never
  logged, stored on the adapter's public attributes, or written to the Scorecard.
- Observation: if it is a dict with ``tools`` (OpenAI tool schemas) and ``messages``, those are
  used directly; otherwise the observation is sent as JSON with a single ``act`` tool whose
  ``action`` argument is the action.
- Action: ``{"tool": name, "arguments": {...}}`` for a tool call, ``{"message": text}``
  otherwise; for the default ``act`` tool, the ``action`` argument itself.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from provingground._http import DEFAULT_MAX_BYTES, HTTPCallError, post_json
from provingground._json import loads_bounded
from provingground.adapters.base import AgentAdapter, AgentError
from provingground.core import Action, Observation

DEFAULT_TOOL = {
    "type": "function",
    "function": {
        "name": "act",
        "description": "Choose the action to take in the environment.",
        "parameters": {
            "type": "object",
            "properties": {"action": {"description": "The action."}},
            "required": ["action"],
        },
    },
}
TEXT_CALLS_LABEL = " [text-tool-calls]"
_FENCE = re.compile(r"```(?:json)?[ \t]*\n(.*?)\n?```", re.DOTALL | re.IGNORECASE)
MAX_TEXT_CALL_CHARS = 65_536
SYSTEM = "You control an agent in an evaluation environment. Respond by calling a tool."


class LLMToolAgent(AgentAdapter):
    adapter = "llm-tool-agent"

    def __init__(
        self,
        ref: str,
        name: str | None = None,
        model: str | None = None,
        *,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout: float = 60.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        temperature: float = 0.0,
        text_tool_calls: bool = False,
    ) -> None:
        # With the fallback on, the Scorecard's agent name carries a visible label (the schema
        # has no free-form agent options, and the fingerprint changes too).
        label = TEXT_CALLS_LABEL if text_tool_calls else ""
        super().__init__(ref, (name or ref) + label, model or ref)
        self.text_tool_calls = bool(text_tool_calls)
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.temperature = temperature
        self.seed: int | None = None

    def __repr__(self) -> str:
        return f"LLMToolAgent(model={self.model!r}, base_url={self.base_url!r})"

    def fingerprint(self) -> str:
        import hashlib

        base = f"llm-tool-agent\0{self.base_url}\0{self.model}"
        if self.text_tool_calls:  # default (off) hash stays byte-identical
            base += "\0text-tool-calls"
        return hashlib.sha256(base.encode()).hexdigest()

    def reset(self, seed: int) -> None:
        self.seed = seed

    def act(self, observation: Observation) -> Action:
        custom = isinstance(observation, dict) and "tools" in observation
        if custom:
            tools = observation["tools"]
            messages = observation.get("messages") or [
                {"role": "user", "content": json.dumps(observation.get("input", ""))}
            ]
        else:
            tools = [DEFAULT_TOOL]
            messages = [{"role": "user", "content": json.dumps(observation, default=str)}]
        payload: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": SYSTEM}, *messages],
            "tools": tools,
        }
        if self.seed is not None:
            payload["seed"] = self.seed
        key = os.environ.get(self.api_key_env)
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        try:
            resp = post_json(
                f"{self.base_url}/chat/completions",
                payload,
                timeout=self.timeout,
                max_bytes=self.max_bytes,
                headers=headers,
            )
            usage = resp.get("usage") or {}
            if isinstance(usage.get("prompt_tokens"), int):
                self._usage["tokens_in"] = usage["prompt_tokens"]
            if isinstance(usage.get("completion_tokens"), int):
                self._usage["tokens_out"] = usage["completion_tokens"]
            message = resp["choices"][0]["message"]
        except HTTPCallError as exc:
            raise AgentError(str(exc)) from exc
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise AgentError("malformed chat completion response") from exc
        calls = message.get("tool_calls") or []
        if not calls:
            content = message.get("content") or ""
            if self.text_tool_calls and custom:
                parsed = parse_text_tool_call(content, _offered(tools))
                if parsed is not None:
                    return parsed
            return {"message": content}
        fn = calls[0].get("function", {})
        try:
            args = loads_bounded(fn.get("arguments") or "{}")
        except ValueError as exc:
            raise AgentError("tool call arguments are not valid JSON") from exc
        if not custom and fn.get("name") == "act" and isinstance(args, dict):
            return args.get("action")
        return {"tool": fn.get("name"), "arguments": args}


def _offered(tools: Any) -> set[str]:
    names: set[str] = set()
    for t in tools if isinstance(tools, list) else []:
        fn = t.get("function") if isinstance(t, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            names.add(fn["name"])
    return names


def parse_text_tool_call(content: object, offered: set[str]) -> dict[str, Any] | None:
    """Opt-in strict fallback: the whole message is one tool call written as JSON.

    Accepted: the stripped content is exactly one JSON object, or exactly one fenced block
    (```json or untagged) holding one object, with nothing else around it. The object must be
    ``{"name": <str offered in this episode>, "arguments": {...}}``. Everything else (prose
    around JSON, several objects, other fence languages, oversized or too deeply nested JSON)
    is not a call and the text stays a final message. Non-string content (e.g. a list of
    content parts) is never a call. Never raises.
    """
    if not isinstance(content, str):
        return None
    text = content.strip()
    if len(text) > MAX_TEXT_CALL_CHARS:
        return None
    fence = _FENCE.fullmatch(text)
    if fence:
        text = fence.group(1).strip()
    if not text.startswith("{"):
        return None
    try:
        obj = loads_bounded(text, max_bytes=MAX_TEXT_CALL_CHARS)
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    name, arguments = obj.get("name"), obj.get("arguments")
    if not isinstance(name, str) or name not in offered or not isinstance(arguments, dict):
        return None
    return {"tool": name, "arguments": arguments}

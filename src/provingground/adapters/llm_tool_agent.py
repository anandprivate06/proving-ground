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
    ) -> None:
        super().__init__(ref, name or ref, model or ref)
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

        return hashlib.sha256(f"llm-tool-agent\0{self.base_url}\0{self.model}".encode()).hexdigest()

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
            return {"message": message.get("content") or ""}
        fn = calls[0].get("function", {})
        try:
            args = loads_bounded(fn.get("arguments") or "{}")
        except ValueError as exc:
            raise AgentError("tool call arguments are not valid JSON") from exc
        if not custom and fn.get("name") == "act" and isinstance(args, dict):
            return args.get("action")
        return {"tool": fn.get("name"), "arguments": args}

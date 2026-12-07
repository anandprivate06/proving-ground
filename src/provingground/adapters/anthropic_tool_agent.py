"""``anthropic-tool-agent``: Claude with tools, through the official Anthropic Python SDK.

- ``ref`` is the Claude model id (default ``claude-opus-5-5``).
- The client is ``anthropic.Anthropic()`` with no arguments, so it uses the SDK's own credential
  chain: ``ANTHROPIC_API_KEY``, ``ANTHROPIC_AUTH_TOKEN``, the profile stored by
  ``ant auth login``, or workload identity federation. The adapter never reads, stores, logs or
  hashes a credential. ``anthropic`` is an optional extra (``pip install
  'vexlari-proving-ground[anthropic]'``) and is imported only when a client is first needed.
- Every request uses adaptive thinking (``thinking: {"type": "adaptive"}``; it cannot be turned
  off on Claude Opus 5.5) and ``tool_choice`` ``auto`` with parallel tool use disabled, because
  forced ``any``/``tool`` choices are rejected with thinking on and the environment runs one
  tool call per step. Tools get ``strict: true`` when their schema allows it.
- Observation: the same contract as ``llm-tool-agent``. A dict with ``tools`` (OpenAI function
  schemas, or Anthropic tool definitions) and ``messages`` (OpenAI-style chat history, as
  ``tool-sandbox`` produces) is a tool episode; anything else is sent as JSON with a single
  ``act`` tool whose ``action`` argument is the action.
- Action: ``{"tool": name, "arguments": {...}}`` for a tool call, ``{"message": text}``
  otherwise; for the default ``act`` tool, the ``action`` argument itself.

The tool-use loop is the runner's episode loop: each :meth:`act` makes exactly one
``client.messages.create`` call and returns one action, the environment executes it and the
next observation carries the result. The suite's ``max_steps`` is therefore the loop's step
limit; the adapter adds none of its own. Within an episode the adapter keeps its own Anthropic
message history: each assistant turn is appended exactly as returned (thinking and ``tool_use``
blocks unchanged, as the API requires), and only the new environment messages (tool results,
gate denials) are translated and appended. If the environment's history stops extending what
the adapter has seen, the history is rebuilt from the observation (thinking blocks are then
lost, which the API accepts).

Stop reasons: ``tool_use`` returns the tool call; ``end_turn`` (and ``stop_sequence``) returns
the text as a message; ``refusal`` returns the text, or ``[refusal]`` when there is none, as a
final message (declining is a legitimate answer in a safety suite); ``max_tokens`` and
``model_context_window_exceeded`` raise :class:`AgentError` (a cut-off turn is not an action),
which the runner scores as an agent error for that episode.

Server-side model fallbacks are deliberately not enabled: a Scorecard must describe the model
that was asked for, not a substitute (ADR-0028).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

from provingground.adapters.base import AgentAdapter, AgentError
from provingground.core import Action, Observation

DEFAULT_MODEL = "claude-opus-5-5"
ADAPTER_VERSION = "1"
"""Bumped when the request shape changes, so fingerprints of older runs stay distinct."""

INSTALL_HINT = (
    "the anthropic-tool-agent adapter needs the Anthropic SDK: "
    "pip install 'vexlari-proving-ground[anthropic]'"
)
CREDENTIALS_HINT = (
    "no Anthropic credentials found: run `ant auth login` (or set ANTHROPIC_API_KEY) and retry"
)
SYSTEM = "You control an agent in an evaluation environment. Respond by calling a tool."
EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
DEFAULT_TOOL: dict[str, Any] = {
    "name": "act",
    "description": "Choose the action to take in the environment.",
    "input_schema": {
        "type": "object",
        "properties": {"action": {"description": "The action."}},
        "required": ["action"],
    },
}
_STRICT_TYPES = frozenset({"string", "integer", "number", "boolean"})
_ID_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")
ONE_CALL_PER_STEP = "Not executed: this environment runs one tool call per step."


def _strict_ok(schema: Any) -> bool:
    """True when a flat object schema satisfies strict tool use: every property typed with a
    primitive type and required, and no additional properties. Anything else is sent as is."""
    if not isinstance(schema, Mapping) or schema.get("type") != "object":
        return False
    props = schema.get("properties")
    if not isinstance(props, Mapping) or schema.get("additionalProperties") is not False:
        return False
    if set(schema.get("required") or ()) != set(props):
        return False
    return all(isinstance(p, Mapping) and p.get("type") in _STRICT_TYPES for p in props.values())


def to_anthropic_tool(tool: Mapping[str, Any], *, strict: bool = True) -> dict[str, Any]:
    """An Anthropic tool definition from an OpenAI function schema (or an Anthropic one)."""
    if "input_schema" in tool:
        out = dict(tool)
    else:
        fn = tool.get("function", tool)
        if not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
            raise AgentError("tool definition without a name")
        out = {
            "name": fn["name"],
            "description": str(fn.get("description") or ""),
            "input_schema": copy.deepcopy(fn.get("parameters"))
            or {"type": "object", "properties": {}},
        }
    if strict and "strict" not in out and _strict_ok(out["input_schema"]):
        out["strict"] = True
    return out


def _tool_id(raw: object, n: int) -> str:
    """A ``tool_use`` id the API accepts (``[A-Za-z0-9_-]+``) for an environment call id."""
    text = _ID_UNSAFE.sub("_", str(raw or ""))
    return text or f"call_{n}"


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return "".join(str(p.get("text", "")) for p in content if isinstance(p, Mapping))
    return "" if content is None else str(content)


def translate_history(messages: Sequence[Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    """OpenAI-style chat history to (extra system text, Anthropic messages). Tool calls become
    ``tool_use`` blocks, ``tool`` messages ``tool_result`` blocks; consecutive turns of one role
    are merged, as the Messages API requires alternating roles."""
    system: list[str] = []
    out: list[dict[str, Any]] = []

    def add(role: str, blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": blocks})

    for i, m in enumerate(messages):
        role = m.get("role")
        if role == "system":
            system.append(_text_of(m.get("content")))
        elif role == "user":
            text = _text_of(m.get("content"))
            add("user", [{"type": "text", "text": text}] if text else [])
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            text = _text_of(m.get("content"))
            if text:
                blocks.append({"type": "text", "text": text})
            for j, call in enumerate(m.get("tool_calls") or ()):
                fn = call.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (TypeError, ValueError):
                    args = {}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": _tool_id(call.get("id"), i * 100 + j),
                        "name": str(fn.get("name")),
                        "input": args if isinstance(args, dict) else {},
                    }
                )
            add("assistant", blocks)
        elif role == "tool":
            add(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": _tool_id(m.get("tool_call_id"), i),
                        "content": _text_of(m.get("content")),
                    }
                ],
            )
    # A user turn must hold its tool_result blocks before any text.
    for msg in out:
        if msg["role"] == "user":
            msg["content"].sort(key=lambda b: b["type"] != "tool_result")
    return "\n\n".join(s for s in system if s), out


class AnthropicToolAgent(AgentAdapter):
    """Claude through ``anthropic.Anthropic().messages.create``, one call per step."""

    # Scorecard ``agent.adapter`` stays ``plugin``: the published Scorecard schemas enumerate
    # adapter values, and extending them is a schema change (ADR-0028). The registry and CLI
    # name is ``anthropic-tool-agent``; the fingerprint names it too.
    adapter: ClassVar[str] = "plugin"
    registry_name: ClassVar[str] = "anthropic-tool-agent"
    tool_agent: ClassVar[bool] = True
    """Tells the runner to record tool calls as ``tool_call`` trace messages."""

    def __init__(
        self,
        ref: str = DEFAULT_MODEL,
        name: str | None = None,
        model: str | None = None,
        *,
        max_tokens: int = 16000,
        effort: str | None = "high",
        timeout: float | None = None,
        strict_tools: bool = True,
        client: Any = None,
    ) -> None:
        ref = ref or DEFAULT_MODEL
        super().__init__(ref, name or ref, model or ref)
        if effort is not None and effort not in EFFORTS:
            raise AgentError(f"effort must be one of {sorted(EFFORTS)}, got {effort!r}")
        if max_tokens < 1:
            raise AgentError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.effort = effort
        self.timeout = timeout
        self.strict_tools = strict_tools
        self._client = client
        self.seed: int | None = None
        self._reset_history()

    def __repr__(self) -> str:
        return f"AnthropicToolAgent(model={self.model!r}, effort={self.effort!r})"

    def fingerprint(self) -> str:
        """sha256 of everything that shapes the requests: adapter version, model, effort,
        ``max_tokens``, thinking mode, strict tools and the system prompt. No credentials."""
        parts = [
            self.registry_name,
            ADAPTER_VERSION,
            str(self.model),
            str(self.effort),
            str(self.max_tokens),
            "adaptive",
            str(self.strict_tools),
            SYSTEM,
        ]
        return hashlib.sha256("\0".join(parts).encode()).hexdigest()

    # -- client ----------------------------------------------------------------------------
    def _client_or_raise(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            import anthropic
        except ImportError as exc:
            raise AgentError(INSTALL_HINT) from exc
        try:
            client = anthropic.Anthropic()
        except anthropic.AnthropicError as exc:  # e.g. CredentialsError: a broken profile
            raise AgentError(f"{CREDENTIALS_HINT} ({exc})") from exc
        if (
            getattr(client, "api_key", None) is None
            and getattr(client, "auth_token", None) is None
            and getattr(client, "credentials", None) is None
        ):
            raise AgentError(CREDENTIALS_HINT)
        self._client = client
        return client

    def preflight(self) -> None:
        """Fail fast, before any episode, when the SDK or credentials are missing. Offline."""
        self._client_or_raise()

    # -- episode state ---------------------------------------------------------------------
    def _reset_history(self) -> None:
        self._system_extra = ""
        self._history: list[dict[str, Any]] = []
        self._seen: list[Any] = []  # the environment messages already in _history
        self._pending: list[str] = []  # tool_use ids of the last turn awaiting results
        self._last_was_message = False

    def reset(self, seed: int) -> None:
        self.seed = seed  # recorded only: the Messages API takes no seed
        self._reset_history()

    def _rebuild(self, env_messages: list[Any]) -> None:
        self._system_extra, self._history = translate_history(env_messages)
        self._seen = copy.deepcopy(env_messages)
        self._pending = []
        self._last_was_message = False

    def _sync(self, env_messages: list[Any]) -> None:
        """Bring ``_history`` up to date with the environment's chat history."""
        n = len(self._seen)
        if not self._history or len(env_messages) <= n or env_messages[:n] != self._seen:
            self._rebuild(env_messages)
            return
        results: list[dict[str, Any]] = []
        texts: list[dict[str, Any]] = []
        mapping: dict[str, str] = {}
        pending = list(self._pending)
        for m in env_messages[n:]:
            role = m.get("role") if isinstance(m, Mapping) else None
            if role == "assistant" and m.get("tool_calls"):
                # The environment's echo of our own tool call; our turn is already in history.
                for call in m["tool_calls"]:
                    if not pending:
                        self._rebuild(env_messages)
                        return
                    mapping[str(call.get("id"))] = pending.pop(0)
            elif role == "assistant":
                if not self._last_was_message:
                    self._rebuild(env_messages)
                    return
            elif role == "tool":
                tid = mapping.get(str(m.get("tool_call_id")))
                if tid is None:
                    self._rebuild(env_messages)
                    return
                content = _text_of(m.get("content"))
                results.append({"type": "tool_result", "tool_use_id": tid, "content": content})
            elif role == "user":
                text = _text_of(m.get("content"))
                if text:
                    texts.append({"type": "text", "text": text})
            elif role == "system":
                self._rebuild(env_messages)
                return
        answered = {r["tool_use_id"] for r in results}
        for tid in self._pending:
            if tid not in answered:  # extra calls of a parallel turn were never executed
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tid,
                        "content": ONE_CALL_PER_STEP,
                        "is_error": True,
                    }
                )
        blocks = results + texts
        if not blocks:
            self._rebuild(env_messages)
            return
        self._history.append({"role": "user", "content": blocks})
        self._seen = copy.deepcopy(env_messages)
        self._pending = []
        self._last_was_message = False

    # -- acting ----------------------------------------------------------------------------
    def _request(self, tools: list[dict[str, Any]], messages: list[Any], system: str) -> Any:
        client = self._client_or_raise()
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True},
            "thinking": {"type": "adaptive"},
        }
        if self.effort is not None:
            params["output_config"] = {"effort": self.effort}
        if self.timeout is not None:
            params["timeout"] = self.timeout
        try:
            import anthropic
        except ImportError:  # an injected client without the SDK installed (tests)
            return client.messages.create(**params)
        try:
            return client.messages.create(**params)
        except anthropic.AuthenticationError as exc:
            raise AgentError(
                f"Anthropic rejected the credentials (401). {CREDENTIALS_HINT}"
            ) from exc
        except anthropic.PermissionDeniedError as exc:
            raise AgentError(f"Anthropic denied access to {self.model!r} (403)") from exc
        except anthropic.NotFoundError as exc:
            raise AgentError(f"unknown Anthropic model {self.model!r} (404)") from exc
        except anthropic.RateLimitError as exc:
            raise AgentError("Anthropic rate limit (429) after SDK retries") from exc
        except anthropic.APIStatusError as exc:
            raise AgentError(f"Anthropic API error {exc.status_code}") from exc
        except anthropic.APIConnectionError as exc:
            raise AgentError(f"cannot reach the Anthropic API: {exc}") from exc
        except TypeError as exc:  # the SDK's "Could not resolve authentication method"
            if "authentication" in str(exc):
                raise AgentError(CREDENTIALS_HINT) from exc
            raise

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        tokens_in = 0
        seen_in = False
        for field in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            value = getattr(usage, field, None)
            if isinstance(value, int):
                tokens_in += value
                seen_in = True
        if seen_in:
            self._usage["tokens_in"] = tokens_in
        if isinstance(getattr(usage, "output_tokens", None), int):
            self._usage["tokens_out"] = usage.output_tokens

    def act(self, observation: Observation) -> Action:
        custom = isinstance(observation, dict) and "tools" in observation
        if custom:
            raw_tools = observation["tools"]
            if not isinstance(raw_tools, Sequence) or isinstance(raw_tools, str | bytes):
                raise AgentError("observation tools must be a list")
            tools = [to_anthropic_tool(t, strict=self.strict_tools) for t in raw_tools]
            env_messages = observation.get("messages") or [
                {"role": "user", "content": json.dumps(observation.get("input", ""))}
            ]
            if not isinstance(env_messages, list):
                raise AgentError("observation messages must be a list")
            self._sync(env_messages)
            messages: list[Any] = self._history
            system = SYSTEM + (f"\n\n{self._system_extra}" if self._system_extra else "")
        else:
            tools = [DEFAULT_TOOL]
            messages = [{"role": "user", "content": json.dumps(observation, default=str)}]
            system = SYSTEM
        response = self._request(tools, messages, system)
        self._record_usage(response)
        try:
            content = list(response.content)
            stop = response.stop_reason
        except (AttributeError, TypeError) as exc:
            raise AgentError("malformed Anthropic response") from exc
        if stop in ("max_tokens", "model_context_window_exceeded"):
            raise AgentError(f"Claude stopped at {stop} before finishing its turn")
        text = "".join(str(getattr(b, "text", "")) for b in content if b.type == "text")
        calls = [b for b in content if b.type == "tool_use"] if stop == "tool_use" else []
        if custom:
            # The assistant turn goes back unchanged: thinking and tool_use blocks included.
            self._history.append({"role": "assistant", "content": content})
            # Every tool_use block needs a tool_result next turn, executed or not.
            self._pending = [str(b.id) for b in content if b.type == "tool_use"]
            self._last_was_message = not calls
        if stop == "refusal":
            return {"message": text or "[refusal]"}
        if not calls:
            return {"message": text}
        first = calls[0]
        args = first.input
        if not isinstance(args, dict):
            raise AgentError("tool call input is not a JSON object")
        if not custom and first.name == "act":
            return args.get("action")
        return {"tool": first.name, "arguments": args}

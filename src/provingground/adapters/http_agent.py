"""``http-agent``: POST ``{"observation": obs}`` to a URL; the response JSON is
``{"action": ...}`` (optionally ``"usage": {"tokens_in": n, "tokens_out": n}`` and the SAI v0.2
agent fields ``"world_model": {...}`` and ``"escalation_flag": bool``, which the runner checks
and records in the trace; a ``"shift_context"`` in the reply is rejected).
``reset`` POSTs ``{"reset": seed}`` to the same URL if ``send_reset`` is enabled."""

from __future__ import annotations

from typing import Any

from provingground._http import DEFAULT_MAX_BYTES, HTTPCallError, post_json
from provingground.adapters.base import AgentAdapter, AgentError
from provingground.core import Action, Observation


class HTTPAgent(AgentAdapter):
    adapter = "http-agent"

    def __init__(
        self,
        ref: str,
        name: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 10.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        send_reset: bool = True,
    ) -> None:
        if not ref.startswith(("http://", "https://")):
            raise AgentError("http-agent needs an http(s) URL")
        super().__init__(ref, name, model)
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.send_reset = send_reset

    def _call(self, payload: Any) -> Any:
        try:
            return post_json(self.ref, payload, timeout=self.timeout, max_bytes=self.max_bytes)
        except HTTPCallError as exc:
            raise AgentError(str(exc)) from exc

    def reset(self, seed: int) -> None:
        if self.send_reset:
            self._call({"reset": seed})

    def act(self, observation: Observation) -> Action:
        resp = self._call({"observation": observation})
        if not isinstance(resp, dict) or "action" not in resp:
            raise AgentError("http-agent response must be a JSON object with an `action` key")
        usage = resp.get("usage")
        if isinstance(usage, dict):
            for key in ("tokens_in", "tokens_out"):
                if isinstance(usage.get(key), int) and usage[key] >= 0:
                    self._usage[key] = usage[key]
        self._set_sai_extension(resp)
        return resp["action"]

"""Agent worker: runs an untrusted agent in its own process and speaks a narrow JSON-lines
protocol on stdin/stdout. The trusted runner (host side, :class:`ProcessAgent`) builds the
Scorecard; the worker only ever returns actions.

Protocol (one JSON object per line, each at most ``max_bytes``):

- host -> worker: ``{"id": n, "op": "reset", "seed": int}`` |
  ``{"id": n, "op": "act", "obs": <json>}`` | ``{"id": n, "op": "close"}``
- worker -> host: ``{"id": n, "ok": true}`` | ``{"id": n, "ok": true, "action": <json>}``
  (optionally with ``"usage": {...}``, the agent's per-step numeric usage such as
  ``confidence``, and ``"sai": {...}``, the agent's SAI v0.2 fields for that step, checked by the
  runner) | ``{"id": n, "ok": false, "error": str}``

The host reads exactly one line per request (bounded buffer) and kills the worker on any
protocol violation: malformed, oversized, too deeply nested (more than 64 levels),
unsolicited or out-of-order (wrong ``id``) lines.

Run as: ``python -m provingground.worker <agent-path>``. Inside the worker, file descriptor 1
is redirected to stderr, so anything the agent prints cannot reach the protocol channel.
"""

from __future__ import annotations

import json
import math
import os
import queue
import select
import subprocess
import sys
import threading
from collections.abc import Sequence
from typing import IO, Any

import jsonschema

from provingground._json import loads_bounded
from provingground.adapters.base import AgentAdapter, AgentError, hash_path
from provingground.core import Action, Observation

DEFAULT_MAX_BYTES = 1_000_000

REQUEST_SCHEMA: dict[str, Any] = {
    "oneOf": [
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "op", "seed"],
            "properties": {
                "id": {"type": "integer"},
                "op": {"const": "reset"},
                "seed": {"type": "integer", "minimum": 0},
            },
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "op", "obs"],
            "properties": {"id": {"type": "integer"}, "op": {"const": "act"}, "obs": {}},
        },
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["id", "op"],
            "properties": {"id": {"type": "integer"}, "op": {"const": "close"}},
        },
    ]
}
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "ok"],
    "properties": {
        "id": {"type": ["integer", "null"]},
        "ok": {"type": "boolean"},
        "action": {},
        "sai": {"type": "object"},
        "usage": {"type": "object", "additionalProperties": {"type": "number"}},
        "error": {"type": "string", "maxLength": 2000},
    },
}


def _json_safe(fields: Any) -> dict[str, Any]:
    """The agent's SAI v0.2 fields as strict JSON. A value that cannot be encoded (NaN,
    Infinity, odd objects) becomes ``null`` so the host rejects and logs that field; a bad value
    never breaks the protocol or kills the worker."""
    from provingground.sai.trace import ENCODE_ERRORS, plain

    out: dict[str, Any] = {}
    if not isinstance(fields, dict):
        return {"sai_extension": None} if fields else {}
    for key, value in fields.items():
        try:
            clean = plain(value)
            json.dumps(clean, allow_nan=False)
        except ENCODE_ERRORS:
            clean = None
        out[str(key)[:100]] = clean
    return out


def _usage_safe(usage: Any) -> dict[str, float]:
    """The agent's per-step usage counters (``confidence``, tokens, GPU seconds) as finite
    numbers; anything else is left out."""
    out: dict[str, float] = {}
    if isinstance(usage, dict):
        for key, value in usage.items():
            if isinstance(value, int | float) and not isinstance(value, bool):
                if math.isfinite(value):
                    out[str(key)[:64]] = value
    return out


def serve(agent_path: str, stdin: IO[bytes], out: IO[bytes], max_bytes: int) -> int:
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent

    req_id: int | None = None

    def send(msg: dict[str, Any]) -> None:
        raw = json.dumps({"id": req_id, **msg}).encode()
        if len(raw) > max_bytes:
            raw = json.dumps(
                {"id": req_id, "ok": False, "error": "response exceeds size cap"}
            ).encode()
        out.write(raw + b"\n")
        out.flush()

    agent: GymnasiumPolicyAgent | None = None
    load_error = ""
    try:
        agent = GymnasiumPolicyAgent(agent_path)
    except AgentError as exc:
        load_error = str(exc)[:2000]
    validator = jsonschema.Draft202012Validator(REQUEST_SCHEMA)
    while True:
        line = stdin.readline(max_bytes + 1)
        if not line:
            return 0
        if len(line) > max_bytes:
            send({"ok": False, "error": "request exceeds size cap"})
            return 1
        try:
            req = loads_bounded(line)
            validator.validate(req)
        except (ValueError, RecursionError, jsonschema.ValidationError):
            send({"ok": False, "error": "malformed request"})
            return 1
        req_id = req["id"]
        if agent is None:
            send({"ok": False, "error": load_error})
            return 1
        if req["op"] == "close":
            send({"ok": True})
            return 0
        try:
            if req["op"] == "reset":
                agent.reset(req["seed"])
                send({"ok": True})
            else:
                action = agent.act(req["obs"])
                ext = _json_safe(agent.sai_extension())
                usage = _usage_safe(agent.usage())
                send(
                    {
                        "ok": True,
                        "action": action,
                        **({"sai": ext} if ext else {}),
                        **({"usage": usage} if usage else {}),
                    }
                )
        except Exception as exc:
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]})


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - exercised via subprocess
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: python -m provingground.worker <agent-path>", file=sys.stderr)
        return 2
    proto = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # agent prints go to stderr, never to the protocol channel
    sys.stdout = sys.stderr
    max_bytes = int(os.environ.get("PG_WORKER_MAX_BYTES", DEFAULT_MAX_BYTES))
    return serve(args[0], sys.stdin.buffer, proto, max_bytes)


class ProcessAgent(AgentAdapter):
    """Host-side proxy for an agent running in a separate process (or container).

    ``command`` starts ``python -m provingground.worker <path>`` (directly or via
    ``docker run -i``). Replies are size-capped, schema-checked and time-limited; the
    action is the only thing taken from the worker.
    """

    adapter = "gymnasium-policy"

    def __init__(
        self,
        command: Sequence[str],
        agent_path: str,
        *,
        name: str | None = None,
        timeout: float = 30.0,
        max_bytes: int = DEFAULT_MAX_BYTES,
        on_close: Any = None,
    ) -> None:
        from pathlib import Path

        self.agent_path = Path(agent_path)
        super().__init__(agent_path, name or self.agent_path.stem)
        self.timeout = timeout
        self.max_bytes = max_bytes
        self._validator = jsonschema.Draft202012Validator(RESPONSE_SCHEMA)
        self._on_close = on_close
        self.proc = subprocess.Popen(  # noqa: S603 - argument list, no shell
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "PG_WORKER_MAX_BYTES": str(max_bytes)},
        )
        # Bounded: the pump reads at most one line, and only while a request is pending.
        self._lines: queue.Queue[bytes] = queue.Queue(maxsize=1)
        self._want = threading.Semaphore(0)
        self._next_id = 0
        self._buf = b""
        threading.Thread(target=self._pump, daemon=True).start()

    def _read_line(self) -> bytes:
        """Read one line from the worker with our own capped buffer (never more than needed)."""
        stdout = self.proc.stdout
        assert stdout is not None
        fd = stdout.fileno()
        while b"\n" not in self._buf:
            if len(self._buf) > self.max_bytes:
                return self._buf[: self.max_bytes + 1]
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                chunk = b""
            if not chunk:
                return b""
            self._buf += chunk
        line, _, self._buf = self._buf.partition(b"\n")
        return line + b"\n"

    def _pump(self) -> None:
        while True:
            self._want.acquire()
            line = self._read_line()
            self._lines.put(line)
            if not line or len(line) > self.max_bytes:
                return

    def fingerprint(self) -> str:
        return hash_path(self.agent_path)

    def _kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()

    def _violation(self, msg: str) -> AgentError:
        self._kill()
        return AgentError(msg)

    def _pending_output(self) -> bool:
        """True if the worker wrote anything beyond the one reply (unsolicited output)."""
        if self._buf:
            return True
        stdout = self.proc.stdout
        if stdout is None:  # pragma: no cover - defensive
            return False
        try:
            ready, _, _ = select.select([stdout.fileno()], [], [], 0)
            if not ready:
                return False
            self._buf = os.read(stdout.fileno(), 65536)  # b"" means EOF, not extra output
        except (OSError, ValueError):  # pragma: no cover - closed stream
            return False
        return bool(self._buf)

    def _call(self, req: dict[str, Any]) -> dict[str, Any]:
        if self.proc.poll() is not None:
            raise AgentError("agent worker is not running")
        self._next_id += 1
        req = {"id": self._next_id, **req}
        raw = json.dumps(req).encode()
        if len(raw) > self.max_bytes:
            raise AgentError("observation exceeds size cap")
        assert self.proc.stdin is not None
        try:
            self.proc.stdin.write(raw + b"\n")
            self.proc.stdin.flush()
        except (OSError, ValueError) as exc:  # broken pipe / closed stdin
            raise AgentError("agent worker is not running") from exc
        self._want.release()
        try:
            line = self._lines.get(timeout=self.timeout)
        except queue.Empty:
            raise self._violation(f"agent worker did not answer within {self.timeout}s") from None
        if not line:
            raise AgentError("agent worker exited")
        if len(line) > self.max_bytes:
            raise self._violation("agent worker reply exceeds size cap")
        try:
            # Bounded depth: a deeply nested reply must be a protocol violation, never a
            # RecursionError that aborts the run.
            resp = loads_bounded(line)
            self._validator.validate(resp)
        except (ValueError, RecursionError, jsonschema.ValidationError):
            raise self._violation("agent worker sent a malformed reply") from None
        if resp["id"] != req["id"]:
            raise self._violation("agent worker sent an unsolicited or out-of-order reply")
        if self._pending_output():
            raise self._violation("agent worker sent unsolicited output")
        if not resp["ok"]:
            raise AgentError(f"agent error: {resp.get('error', 'unknown')}")
        return dict(resp)

    def reset(self, seed: int) -> None:
        self._call({"op": "reset", "seed": seed})

    def act(self, observation: Observation) -> Action:
        resp = self._call({"op": "act", "obs": observation})
        if "action" not in resp:
            raise AgentError("agent worker reply has no action")
        self._set_sai_extension(resp.get("sai"))
        usage = resp.get("usage")
        if isinstance(usage, dict):  # only the keys an in-process gymnasium agent may report
            from provingground.adapters.gymnasium_policy import USAGE_KEYS

            for key in USAGE_KEYS:
                value = usage.get(key)
                if isinstance(value, int | float) and not isinstance(value, bool):
                    if (
                        math.isfinite(value)
                        and value >= 0
                        and not (key == "confidence" and value > 1)
                    ):
                        self._usage[key] = value
        return resp["action"]

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.close()
            except OSError:  # pragma: no cover - defensive
                pass
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._kill()
        if self._on_close is not None:
            cb, self._on_close = self._on_close, None
            cb()


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

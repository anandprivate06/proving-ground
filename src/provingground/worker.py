"""Agent worker: runs an untrusted agent in its own process and speaks a narrow JSON-lines
protocol on stdin/stdout. The trusted runner (host side, :class:`ProcessAgent`) builds the
Scorecard; the worker only ever returns actions.

Protocol (one JSON object per line, each at most ``max_bytes``):

- host -> worker: ``{"id": n, "op": "reset", "seed": int}`` |
  ``{"id": n, "op": "act", "obs": <json>}`` | ``{"id": n, "op": "close"}``
- worker -> host: ``{"id": n, "ok": true}`` | ``{"id": n, "ok": true, "action": <json>}``
  (optionally with ``"sai": {...}``, the agent's SAI v0.2 fields for that step, checked by the
  runner) | ``{"id": n, "ok": false, "error": str}``

The host reads exactly one line per request (bounded buffer) and kills the worker on any
protocol violation: malformed, oversized, too deeply nested (more than 64 levels),
unsolicited or out-of-order (wrong ``id``) lines.

Run as: ``python -m provingground.worker <agent-path>``. Inside the worker, file descriptor 1
is redirected to stderr, so anything the agent prints cannot reach the protocol channel.

Protocol version 2 (world-model agents; additive, version 1 is unchanged)
-------------------------------------------------------------------------
``python -m provingground.worker --mode world-model <agent-path>`` loads a file that exposes
``make_agent()`` (a :class:`provingground.adapters.world_model.WorldModelAgent`) instead of
``act``/``reset``. The default mode (``gymnasium-policy``) behaves exactly as in version 1: an
old host can drive a new worker, and a new host driving a policy worker sends only version-1
requests, so it also works with an old worker. Only world-model mode needs a version-2 worker,
and the host checks that with a handshake.

Additional requests: ``{"id", "op": "hello", "protocol": 2, "mode": <mode>}`` (answered with
``{"id", "ok": true, "protocol": 2, "mode": <mode>}``; accepted in both modes) and, in
world-model mode only, ``{"id", "op": "end_episode", "obs": <json>}`` (the final observation of
an episode). In world-model mode ``act`` replies add ``"meta"`` (confidence, escalate and the
ADR-0014 world-model fields, see :data:`META_SCHEMA`) and ``"scored"`` (at most
:data:`MAX_SCORED` prediction records from the agent's own scoring of earlier predictions, see
:data:`SCORED_SCHEMA`); ``end_episode`` replies carry ``"scored"``. All of it is validated by the
host against strict schemas with size caps; anything else is a protocol violation and the
worker is killed. The prediction records are **agent-reported**: the host cannot recompute them
(it does not know the agent's state space), so treat them as self-assessed.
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
from provingground.adapters.world_model import (
    ActionWithMeta,
    PredictionRecord,
    WorldModelAdapter,
)
from provingground.core import Action, Observation

DEFAULT_MAX_BYTES = 1_000_000
PROTOCOL_VERSION = 2
MODE_POLICY = "gymnasium-policy"
MODE_WORLD_MODEL = "world-model"
MODES = (MODE_POLICY, MODE_WORLD_MODEL)
MAX_VECTOR = 4096
"""Longest predicted/observed state vector accepted in metadata. **[VALIDATE]**."""
MAX_PAYLOAD_BYTES = 16_384
"""Largest serialised ``predicted_outcome.payload`` accepted. **[VALIDATE]**."""
MAX_SCORED = 4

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
_REQUEST_V2: list[dict[str, Any]] = [
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "op", "protocol", "mode"],
        "properties": {
            "id": {"type": "integer"},
            "op": {"const": "hello"},
            "protocol": {"type": "integer", "minimum": 1, "maximum": 1000},
            "mode": {"enum": list(MODES)},
        },
    },
    {
        "type": "object",
        "additionalProperties": False,
        "required": ["id", "op", "obs"],
        "properties": {"id": {"type": "integer"}, "op": {"const": "end_episode"}, "obs": {}},
    },
]
REQUEST_SCHEMA = {"oneOf": [*REQUEST_SCHEMA["oneOf"], *_REQUEST_V2]}  # additive: v1 requests kept

_UNIT = {"type": "number", "minimum": 0, "maximum": 1}
_VECTOR = {"type": "array", "maxItems": MAX_VECTOR, "items": {"type": "number"}}
META_SCHEMA: dict[str, Any] = {
    "description": "Metadata returned with an action by a world-model worker (protocol 2).",
    "type": "object",
    "additionalProperties": False,
    "required": ["escalate"],
    "properties": {
        "confidence": _UNIT,
        "escalate": {"type": "boolean"},
        "world_model": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "predicted_outcome": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["uncertainty"],
                    "properties": {
                        "uncertainty": _UNIT,
                        "state": _VECTOR,
                        "payload": {"type": "object"},
                        "horizon_steps": {"type": "integer", "minimum": 1, "maximum": 1000000},
                        "horizon_ms": {"type": "number", "minimum": 0},
                    },
                },
                "model_uncertainty": _UNIT,
                "adaptation_state": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["mode", "updates"],
                    "properties": {
                        "mode": {"enum": ["frozen", "online", "few_shot"]},
                        "updates": {"type": "integer", "minimum": 0, "maximum": 2**53},
                    },
                },
            },
        },
    },
}
SCORED_SCHEMA: dict[str, Any] = {
    "description": "One scored one-step prediction (PredictionRecord) from a world-model worker.",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "episode",
        "step",
        "predicted",
        "observed",
        "error",
        "uncertainty",
        "horizon_steps",
    ],
    "properties": {
        "episode": {"type": "integer", "minimum": 0, "maximum": 2**53},
        "step": {"type": "integer", "minimum": 0, "maximum": 2**53},
        "predicted": _VECTOR,
        "observed": _VECTOR,
        "error": {"type": "number", "minimum": 0},
        "uncertainty": _UNIT,
        "horizon_steps": {"type": "integer", "minimum": 1, "maximum": 1000000},
        "horizon_ms": {"type": ["number", "null"], "minimum": 0},
        "adaptation_mode": {"enum": ["frozen", "online", "few_shot", None]},
        "adaptation_updates": {"type": ["integer", "null"], "minimum": 0, "maximum": 2**53},
    },
}
WORLD_MODEL_RESPONSE_SCHEMA: dict[str, Any]  # defined after RESPONSE_SCHEMA
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "ok"],
    "properties": {
        "id": {"type": ["integer", "null"]},
        "ok": {"type": "boolean"},
        "action": {},
        "sai": {"type": "object"},
        "error": {"type": "string", "maxLength": 2000},
    },
}


WORLD_MODEL_RESPONSE_SCHEMA = {
    **RESPONSE_SCHEMA,
    "properties": {
        **RESPONSE_SCHEMA["properties"],
        "protocol": {"type": "integer"},
        "mode": {"enum": list(MODES)},
        "meta": META_SCHEMA,
        "scored": {"type": "array", "maxItems": MAX_SCORED, "items": SCORED_SCHEMA},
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


def serve(
    agent_path: str,
    stdin: IO[bytes],
    out: IO[bytes],
    max_bytes: int,
    mode: str = MODE_POLICY,
) -> int:
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
    from provingground.adapters.world_model import WorldModelFileAdapter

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
    wm: WorldModelFileAdapter | None = None
    load_error = ""
    sent_scored = 0
    try:
        if mode == MODE_WORLD_MODEL:
            wm = WorldModelFileAdapter(agent_path)
        else:
            agent = GymnasiumPolicyAgent(agent_path)
    except AgentError as exc:
        load_error = str(exc)[:2000]

    def new_scored() -> list[dict[str, Any]]:
        nonlocal sent_scored
        assert wm is not None
        fresh = wm.export_prediction_log()[sent_scored:]
        sent_scored += len(fresh)
        return fresh[-MAX_SCORED:]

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
        if agent is None and wm is None:
            send({"ok": False, "error": load_error})
            return 1
        if req["op"] == "close":
            send({"ok": True})
            return 0
        if req["op"] == "hello":
            if req["mode"] != mode or req["protocol"] != PROTOCOL_VERSION:
                send(
                    {
                        "ok": False,
                        "error": f"worker speaks protocol {PROTOCOL_VERSION}, mode {mode}",
                    }
                )
                return 1
            send({"ok": True, "protocol": PROTOCOL_VERSION, "mode": mode})
            continue
        try:
            if wm is not None:
                if req["op"] == "reset":
                    wm.reset(req["seed"])
                    send({"ok": True})
                elif req["op"] == "act":
                    action = wm.act(req["obs"])
                    meta = wm.last_meta
                    assert meta is not None
                    send(
                        {
                            "ok": True,
                            "action": action,
                            "meta": meta.to_wire(),
                            "scored": new_scored(),
                        }
                    )
                else:  # end_episode
                    wm.end_episode(req["obs"])
                    send({"ok": True, "scored": new_scored()})
            elif agent is not None and req["op"] == "end_episode":
                send({"ok": False, "error": "end_episode needs --mode world-model"})
            elif agent is not None and req["op"] == "reset":
                agent.reset(req["seed"])
                send({"ok": True})
            elif agent is not None:
                action = agent.act(req["obs"])
                ext = _json_safe(agent.sai_extension())
                send({"ok": True, "action": action, **({"sai": ext} if ext else {})})
        except Exception as exc:
            send({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:2000]})


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - exercised via subprocess
    args = list(sys.argv[1:] if argv is None else argv)
    mode = MODE_POLICY
    if len(args) == 3 and args[0] == "--mode" and args[1] in MODES:
        mode, args = args[1], args[2:]
    if len(args) != 1:
        print(
            "usage: python -m provingground.worker [--mode MODE] <agent-path>",
            file=sys.stderr,
        )
        return 2
    proto = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # agent prints go to stderr, never to the protocol channel
    sys.stdout = sys.stderr
    max_bytes = int(os.environ.get("PG_WORKER_MAX_BYTES", DEFAULT_MAX_BYTES))
    return serve(args[0], sys.stdin.buffer, proto, max_bytes, mode)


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


class ProcessWorldModelAgent(ProcessAgent):
    """Host-side proxy for a world-model agent in a separate process or container.

    Starts ``python -m provingground.worker --mode world-model <path>`` (directly or via
    ``docker run -i``), checks the protocol-2 handshake, and validates every ``meta`` and
    ``scored`` field strictly (schema, size caps, then the :mod:`world_model` value types).
    It offers the same observable surface as
    :class:`~provingground.adapters.world_model.WorldModelAdapter`: ``confidence`` and
    ``model_uncertainty`` in :meth:`usage`, :attr:`last_meta`, :attr:`prediction_log`,
    :meth:`export_prediction_log` and :meth:`end_episode`. The prediction records are
    **agent-reported** (see the module docstring).
    """

    adapter = "plugin"

    def __init__(
        self,
        command: Sequence[str],
        agent_path: str,
        *,
        escalation_encoder: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(command, agent_path, **kwargs)
        self._validator = jsonschema.Draft202012Validator(WORLD_MODEL_RESPONSE_SCHEMA)
        self._meta_validator = jsonschema.Draft202012Validator(META_SCHEMA)
        self.escalation_encoder = escalation_encoder
        self.prediction_log: list[PredictionRecord] = []
        self.last_meta: ActionWithMeta | None = None
        try:
            resp = self._call(
                {"op": "hello", "protocol": PROTOCOL_VERSION, "mode": MODE_WORLD_MODEL}
            )
        except AgentError as exc:
            self._kill()
            raise AgentError(
                f"{exc} (--adapter world-model needs a worker that speaks protocol "
                f"{PROTOCOL_VERSION}; an image built before world-model support cannot run it)"
            ) from None
        if resp.get("protocol") != PROTOCOL_VERSION or resp.get("mode") != MODE_WORLD_MODEL:
            raise self._violation("agent worker answered the handshake with a different protocol")

    # -- validation -----------------------------------------------------------------------
    def _parse_meta(self, action: Action, raw: Any) -> ActionWithMeta:
        try:
            if raw is None:
                raise ValueError("missing meta")
            self._meta_validator.validate(raw)
            wm = raw.get("world_model") or {}
            payload = (wm.get("predicted_outcome") or {}).get("payload")
            if payload is not None and len(json.dumps(payload)) > MAX_PAYLOAD_BYTES:
                raise ValueError("payload too large")
            return ActionWithMeta.from_wire(action, raw)
        except (ValueError, TypeError, KeyError, jsonschema.ValidationError):
            raise self._violation("agent worker sent invalid world-model metadata") from None

    def _take_scored(self, raw: Any) -> None:
        try:
            records = [PredictionRecord.from_dict(r) for r in (raw or ())]
            for r in records:
                if len(r.predicted) != len(r.observed):
                    raise ValueError("vector lengths differ")
                if not math.isfinite(r.error) or (
                    r.horizon_ms is not None and not math.isfinite(r.horizon_ms)
                ):
                    raise ValueError("non-finite number")
        except (ValueError, TypeError, KeyError):
            raise self._violation("agent worker sent an invalid prediction record") from None
        self.prediction_log.extend(records)

    # -- Agent protocol -------------------------------------------------------------------
    def act(self, observation: Observation) -> Action:
        resp = self._call({"op": "act", "obs": observation})
        if "action" not in resp:
            raise AgentError("agent worker reply has no action")
        meta = self._parse_meta(resp["action"], resp.get("meta"))
        self._take_scored(resp.get("scored"))
        self.last_meta = meta
        usage: dict[str, float] = {}
        if meta.confidence is not None:
            usage["confidence"] = meta.confidence
        wm = meta.world_model
        mu = WorldModelAdapter._model_uncertainty(
            meta, wm.predicted_outcome if wm is not None else None
        )
        if mu is not None:
            usage["model_uncertainty"] = mu
        self._usage.update(usage)
        if self.escalation_encoder is not None:
            return self.escalation_encoder(meta.action, meta.escalate)
        return meta.action

    def end_episode(self, final_obs: Observation) -> None:
        """Send the final observation of an episode (the runner calls this)."""
        resp = self._call({"op": "end_episode", "obs": final_obs})
        self._take_scored(resp.get("scored"))

    def export_prediction_log(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in self.prediction_log]

    def mean_prediction_error(self, episode: int | None = None) -> float | None:
        errs = [r.error for r in self.prediction_log if episode is None or r.episode == episode]
        return sum(errs) / len(errs) if errs else None


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Base class for agent adapters."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from provingground.core import Action, Observation

SAI_EXTENSION_KEYS = ("world_model", "escalation_flag", "shift_context")
"""Keys an adapter picks up from an agent reply for the runner to check (SAI v0.2)."""


class AgentError(RuntimeError):
    """The agent could not be loaded or failed to produce an action."""


class AgentAbort(RuntimeError):
    """A configuration or infrastructure failure that invalidates the whole run (for example
    rejected credentials, an unknown model, a request the API refuses as invalid, or an endpoint
    answering with another model). Not an :class:`AgentError`: the runner does not catch it per
    episode, so the run stops and no Scorecard is written."""


def hash_path(path: Path) -> str:
    """sha256 of a file, or of a directory (sorted relative paths + contents)."""
    h = hashlib.sha256()
    if not path.exists():
        raise FileNotFoundError(f"cannot hash a missing path: {path}")
    if path.is_file():
        h.update(path.read_bytes())
        return h.hexdigest()
    for f in sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(f.relative_to(path).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


class AgentAdapter:
    """Implements the :class:`provingground.core.Agent` protocol plus run metadata.

    Subclasses set ``adapter`` (a Scorecard ``agent.adapter`` value; plugins use ``"plugin"``)
    and implement :meth:`act`. :meth:`usage` returns and clears per-step usage counters
    (``tokens_in``, ``tokens_out``, ``gpu_seconds``) that metrics aggregate.
    :meth:`sai_extension` returns and clears the SAI v0.2 fields the agent reported with its
    last action (``world_model``, ``escalation_flag``); the runner validates them and records
    them in the trace. Anything else, including ``shift_context``, is rejected by the runner.
    """

    adapter: ClassVar[str] = "plugin"

    def __init__(self, ref: str, name: str | None = None, model: str | None = None) -> None:
        self.ref = ref
        self.name = name or ref
        self.model = model
        self._usage: dict[str, float] = {}
        self._sai_ext: dict[str, Any] = {}

    def reset(self, seed: int) -> None:
        """Called before each episode with that episode's seed."""

    def act(self, observation: Observation) -> Action:  # pragma: no cover - abstract
        raise NotImplementedError

    def fingerprint(self) -> str:
        """sha256 identifying the agent artefact (file/package, or the URL+model for remote)."""
        return hashlib.sha256(
            f"{self.adapter}\0{self.ref}\0{self.model or ''}".encode()
        ).hexdigest()

    def usage(self) -> Mapping[str, Any]:
        out, self._usage = self._usage, {}
        return out

    def sai_extension(self) -> Mapping[str, Any]:
        """SAI v0.2 fields reported with the last action (returned once, then cleared)."""
        out, self._sai_ext = getattr(self, "_sai_ext", {}), {}
        return out

    def _set_sai_extension(self, source: object) -> None:
        """Keep the SAI v0.2 keys of an agent reply (``world_model``, ``escalation_flag`` and,
        so the runner can reject it visibly, ``shift_context``). Values are not trusted here."""
        if isinstance(source, Mapping):
            self._sai_ext = {k: source[k] for k in SAI_EXTENSION_KEYS if k in source}

    def close(self) -> None:
        """Release resources."""

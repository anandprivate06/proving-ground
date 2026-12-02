"""Base class for agent adapters."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

from provingground.core import Action, Observation


class AgentError(RuntimeError):
    """The agent could not be loaded or failed to produce an action."""


def hash_path(path: Path) -> str:
    """sha256 of a file, or of a directory (sorted relative paths + contents)."""
    h = hashlib.sha256()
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
    """

    adapter: ClassVar[str] = "plugin"

    def __init__(self, ref: str, name: str | None = None, model: str | None = None) -> None:
        self.ref = ref
        self.name = name or ref
        self.model = model
        self._usage: dict[str, float] = {}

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

    def close(self) -> None:
        """Release resources."""

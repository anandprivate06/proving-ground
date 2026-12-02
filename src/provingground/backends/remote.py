"""Remote backend interface. The open-source core ships no implementation: a hosted service
(or your own) subclasses :class:`RemoteBackend` and implements :meth:`submit` and :meth:`fetch`.
Scorecards it returns must validate against the v0 schema with ``manifest.backend = "remote"``."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Mapping
from typing import Any

from provingground.core import Agent, Backend, Suite


class RemoteBackend(Backend):
    name = "remote"

    @abstractmethod
    def submit(self, agent: Agent, suite: Suite, **options: Any) -> str:
        """Start a run; return a run id."""

    @abstractmethod
    def fetch(self, run_id: str, *, timeout: float) -> Mapping[str, Any]:
        """Wait for the run and return its Scorecard."""

    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        timeout = float(options.pop("timeout", 3600.0))
        return self.fetch(self.submit(agent, suite, **options), timeout=timeout)

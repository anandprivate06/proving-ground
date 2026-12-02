"""In-process backend."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from provingground.adapters.base import AgentAdapter
from provingground.core import Agent, Backend, Suite
from provingground.runner import Runner


class LocalBackend(Backend):
    name = "local"

    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        """``options`` are passed to :class:`provingground.runner.Runner`."""
        if not isinstance(agent, AgentAdapter):
            raise TypeError("LocalBackend needs an AgentAdapter (see provingground.adapters)")
        return Runner(suite, agent, backend="local", **options).run()

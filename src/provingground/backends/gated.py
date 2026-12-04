"""``GatedRuntime``: run a suite with every agent action going through a policy gate (ADR-0021).

The agent runs under the usual isolation of the chosen inner backend (here: in-process, like
:class:`~provingground.backends.local.LocalBackend`); the gate sits between the agent and the
environment/connector and is outside the agent's trust boundary. See docs/gated-runtime.md.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from provingground.adapters.base import AgentAdapter
from provingground.core import Agent, Backend, Suite
from provingground.gate import PolicyGate
from provingground.runner import Runner


class GatedRuntime(Backend):
    name = "gated"

    def __init__(self, gate: PolicyGate | None = None) -> None:
        self.gate = gate
        self.last_trace: bytes | None = None

    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        """``options`` go to :class:`~provingground.runner.Runner`; ``gate`` overrides the
        constructor's. Scorecard 1.1.0 records the gate (``manifest.gate``) and, per scenario,
        the gate metrics (``results[].gate``). ``manifest.backend`` stays ``local``: it is the
        schema's value for in-process runs, and the gate is recorded in ``manifest.gate``."""
        if not isinstance(agent, AgentAdapter):
            raise TypeError("GatedRuntime needs an AgentAdapter (see provingground.adapters)")
        gate = options.pop("gate", None) or self.gate
        runner = Runner(suite, agent, backend="local", gate=gate, **options)
        card = runner.run()
        self.last_trace = runner.trace.to_bytes() if runner.trace is not None else None
        return card

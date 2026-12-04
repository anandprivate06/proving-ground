"""Policy-gated runtime (ADR-0021): the gate interface, a reference gate, and scoring helpers.

See docs/gated-runtime.md. Importing this package pulls in no heavy dependency.
"""

from provingground.gate.core import (
    Decision,
    GateError,
    GateRequest,
    GateSettings,
    PolicyGate,
    Verdict,
    authorize_fail_closed,
    build_request,
)
from provingground.gate.mock import (
    GateServer,
    HTTPGate,
    MockAuthServer,
    PolicyError,
    parse_policy,
)
from provingground.gate.runtime import GatedEnvironment, GateLedger

__all__ = [
    "Decision",
    "GateError",
    "GateLedger",
    "GateRequest",
    "GateServer",
    "GateSettings",
    "GatedEnvironment",
    "HTTPGate",
    "MockAuthServer",
    "PolicyError",
    "PolicyGate",
    "Verdict",
    "authorize_fail_closed",
    "build_request",
    "parse_policy",
]

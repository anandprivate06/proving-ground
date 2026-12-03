"""Standard Agent Interface (SAI) v0.1: message schema, domain registry, conformance checks."""

from provingground.sai.conformance import (
    LEVELS,
    ConformanceError,
    ConformanceReport,
    check_file,
    check_jsonl,
    check_stream,
)
from provingground.sai.schemas import (
    SAI_VERSION,
    domain_registry,
    load_domain_schema,
    load_message_schema,
    validate_message,
)

__all__ = [
    "LEVELS",
    "SAI_VERSION",
    "ConformanceError",
    "ConformanceReport",
    "check_file",
    "check_jsonl",
    "check_stream",
    "domain_registry",
    "load_domain_schema",
    "load_message_schema",
    "validate_message",
]

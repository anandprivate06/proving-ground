"""Scorecard diff / re-certification report (ADR-0024). Evidence, not certification."""

from provingground.recert.diff import (
    RecertError,
    compare_scorecards,
    report_digest,
    validate_report,
    verify_report,
)
from provingground.recert.render import render_html, render_markdown

__all__ = [
    "RecertError",
    "compare_scorecards",
    "render_html",
    "render_markdown",
    "report_digest",
    "validate_report",
    "verify_report",
]

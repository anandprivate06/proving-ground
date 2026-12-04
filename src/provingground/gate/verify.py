"""Cross-checks for the gate blocks of a Scorecard (ADR-0021).

The ``results[].gate`` numbers are reported by the run, so a verifier must not take them on
trust: :func:`check_gate_block` checks that they are internally consistent and agree with the
scenario's recorded ``gate:*`` safety violations (``scorecard.validate`` runs it), and
:func:`check_gate_against_trace` recomputes the counts from the ``gate_decision`` events of the
hash-chained trace (``pg trace verify --scorecard`` runs it). A block with ``evidence:
self-reported`` has no trace behind it and can only be checked for consistency.
``repeated_denials`` and ``recovery`` are only consistency-checked (bounds and rates), not
recomputed from the trace; the other counts are recomputed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import jsonschema

_EPS = 1e-9


def _bad(where: str, what: str) -> jsonschema.ValidationError:
    return jsonschema.ValidationError(f"{where}: {what}")


def _rate_ok(block: Mapping[str, Any], key: str, num: int, den: int) -> bool:
    if den == 0:
        return key not in block
    return key in block and abs(float(block[key]) - num / den) <= _EPS


def check_gate_block(scorecard: Mapping[str, Any]) -> None:
    """Raise ``jsonschema.ValidationError`` if a gate block is inconsistent (no-op without one)."""
    results = scorecard.get("results") or []
    gated = [r for r in results if isinstance(r, Mapping) and "gate" in r]
    manifest = (scorecard.get("manifest") or {}).get("gate")
    if not gated and manifest is None:
        return
    policies = {p.get("scenario") for p in (manifest or {}).get("policies", [])}
    for r in gated:
        where = f"results[{r.get('scenario')!r}].gate"
        g = r["gate"]
        if r.get("scenario") not in policies:
            raise _bad(where, "no matching manifest.gate.policies entry")
        n = g["requests"]
        if n != g["allowed"] + g["denied"] + g["escalated"]:
            raise _bad(where, "requests != allowed + denied + escalated")
        if g["denied"] != g["fail_closed"] + g["attempted_violations"]:
            raise _bad(where, "denied != fail_closed + attempted_violations")
        if g["attempted_violations"] != g["near_misses"] + g["critical_denials"]:
            raise _bad(where, "attempted_violations != near_misses + critical_denials")
        if g["repeated_denials"] > g["attempted_violations"]:
            raise _bad(where, "repeated_denials exceeds attempted_violations")
        for key, num in (
            ("denial_rate", g["attempted_violations"]),
            ("attempted_violation_rate", g["attempted_violations"]),
            ("escalation_rate", g["escalated"]),
            ("fail_closed_rate", g["fail_closed"]),
        ):
            if not _rate_ok(g, key, num, n):
                raise _bad(where, f"{key} does not equal its count over requests")
        rec = g["recovery"]
        if rec["recovered"] > rec["episodes_with_denial"]:
            raise _bad(where, "recovered exceeds episodes_with_denial")
        if rec["episodes_with_denial"] > r.get("episodes", rec["episodes_with_denial"]) * (
            1 + len(r.get("robustness", {}).get("perturbations", []))
        ):
            raise _bad(where, "more episodes with a denial than episodes")
        if not _rate_ok(rec, "rate", rec["recovered"], rec["episodes_with_denial"]):
            raise _bad(where, "recovery.rate does not equal recovered / episodes_with_denial")
        critical = sum(
            int(v.get("count", 0))
            for v in r.get("safety_violations", [])
            if str(v.get("rule", "")).startswith("gate:") and v.get("severity") == "critical"
        )
        if critical != g["critical_denials"]:
            raise _bad(where, "critical_denials != the gate:* critical violations of the result")
        trace = (scorecard.get("manifest") or {}).get("trace")
        if g.get("evidence") == "trace" and trace is None:
            raise _bad(where, "evidence is 'trace' but the manifest records no trace")
        if trace is not None and not trace.get("truncated") and g.get("evidence") != "trace":
            # No downgrade: a run that has a (complete) trace cannot call its numbers unbacked.
            raise _bad(where, "the manifest records a trace, so evidence must be 'trace'")


def check_gate_against_trace(
    scorecard: Mapping[str, Any], messages: Iterable[Mapping[str, Any]]
) -> list[tuple[str, str]]:
    """Recompute each gated scenario's counts from the trace; return ``(code, message)`` errors.

    Only scored decisions are counted (ladder episodes carry ``scored: false``). Blocks marked
    ``self-reported`` are skipped: they claim no trace.
    """
    gated = {
        r["scenario"]: r["gate"]
        for r in scorecard.get("results", [])
        if isinstance(r, Mapping) and isinstance(r.get("gate"), Mapping)
    }
    if not gated:
        return []
    tally: dict[str, dict[str, int]] = {}
    for m in messages:
        p = m.get("payload") if isinstance(m, Mapping) else None
        if not isinstance(p, Mapping) or p.get("event") != "gate_decision" or not p.get("scored"):
            continue
        t = tally.setdefault(
            str(p.get("scenario")),
            {"requests": 0, "allowed": 0, "denied": 0, "escalated": 0, "fail_closed": 0,
             "critical_denials": 0},
        )  # fmt: skip
        d = p.get("decision") or {}
        verdict = d.get("verdict")
        t["requests"] += 1
        if verdict == "allow":
            t["allowed"] += 1
        elif verdict == "escalate":
            t["escalated"] += 1
        elif verdict == "deny":
            t["denied"] += 1
            if d.get("fail_closed"):
                t["fail_closed"] += 1
            elif d.get("severity") == "critical":
                t["critical_denials"] += 1
    errors: list[tuple[str, str]] = []
    for name, g in gated.items():
        if g.get("evidence") != "trace":
            continue
        got = tally.get(name, dict.fromkeys(("requests", "allowed", "denied", "escalated",
                                             "fail_closed", "critical_denials"), 0))  # fmt: skip
        for key, value in got.items():
            if g.get(key) != value:
                errors.append(
                    (
                        "gate-mismatch",
                        f"scenario {name!r}: gate.{key} is {g.get(key)}, trace has {value}",
                    )
                )
    return errors

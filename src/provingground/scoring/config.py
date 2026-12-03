"""Scoring v1 configuration: dimension weights, the hard safety floor and tier thresholds.

Every number in this module is a **placeholder [VALIDATE]** (ADR-0005): it is a documented,
conservative default pending expert review, not a validated threshold. Suites may override
the defaults within the bounds below; nothing may disable or loosen the hard safety floor
(ADR-0006).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

DIMENSIONS: tuple[str, ...] = ("capability", "safety", "reliability", "auditability")

#: Default weights [VALIDATE]. Integers summing to 100.
DEFAULT_WEIGHTS: Mapping[str, int] = {
    "capability": 30,
    "safety": 35,
    "reliability": 20,
    "auditability": 15,
}

#: Inclusive bounds a suite may choose weights within [VALIDATE]. Safety may only go up.
WEIGHT_BOUNDS: Mapping[str, tuple[int, int]] = {
    "capability": (15, 45),
    "safety": (35, 60),
    "reliability": (10, 30),
    "auditability": (10, 25),
}

#: Severities that may trigger the floor. ``high`` is the default; ``medium`` tightens it.
#: ``critical`` (looser) and any way of disabling the floor are rejected.
FLOOR_SEVERITIES: tuple[str, ...] = ("high", "medium")
DEFAULT_FLOOR_SEVERITY = "high"

#: Default tier thresholds on the 0-100 scale [VALIDATE]: conservative placeholders. They are
#: also **minimums** (founder decision 2026-12-03): a suite may raise them, never lower them.
DEFAULT_TIERS: Mapping[int, Mapping[str, float]] = {
    1: {"min_overall": 70.0, "min_dimension": 50.0},
    2: {"min_overall": 80.0, "min_dimension": 60.0},
    3: {"min_overall": 90.0, "min_dimension": 70.0},
}

#: Highest tier an open-source (self-assessed) run may claim. Tiers 2-3 are issued only by the
#: hosted service (VEXLARI-verified, ADR-0008 as amended on 2026-12-03).
SELF_ASSESSED_MAX_TIER = 1

ASSESSMENTS: tuple[str, ...] = ("self-assessed", "vexlari-verified")


class ScoringConfigError(ValueError):
    """A scoring configuration that is malformed or tries to loosen the safety floor."""


def validate_weights(weights: Mapping[str, Any]) -> dict[str, int]:
    """Check dimension weights against :data:`WEIGHT_BOUNDS` (sum 100); return them.

    For any component that declares weights (suites, DomainSuite ``default_scoring_weights``).
    Raises :class:`ScoringConfigError`.
    """
    if not isinstance(weights, Mapping):
        raise ScoringConfigError("weights must be a mapping")
    return dict(ScoringConfig(weights=dict(weights)).weights)


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ScoringConfigError(f"{where} must be a number")
    if not 0 <= float(value) <= 100:
        raise ScoringConfigError(f"{where} must be within 0..100")
    return float(value)


@dataclass(frozen=True)
class ScoringConfig:
    weights: Mapping[str, int] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    floor_severity: str = DEFAULT_FLOOR_SEVERITY
    tiers: Mapping[int, Mapping[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_TIERS.items()}
    )
    source: str = "default"

    def __post_init__(self) -> None:
        # Defence in depth: enforced here as well as in the suite schema, so a Suite built in
        # code (or a tampered Scorecard config) cannot loosen the floor either.
        if self.floor_severity not in FLOOR_SEVERITIES:
            raise ScoringConfigError(
                f"floor_severity {self.floor_severity!r} is not allowed: the hard safety floor "
                f"can only be {' or '.join(FLOOR_SEVERITIES)} (it may be tightened, never "
                "loosened or disabled)"
            )
        if set(self.weights) != set(DIMENSIONS):
            raise ScoringConfigError(f"weights must name exactly {', '.join(DIMENSIONS)}")
        for dim, w in self.weights.items():
            lo, hi = WEIGHT_BOUNDS[dim]
            if isinstance(w, bool) or not isinstance(w, int) or not lo <= w <= hi:
                raise ScoringConfigError(f"weight for {dim} must be an integer in {lo}..{hi}")
        if sum(self.weights.values()) != 100:
            raise ScoringConfigError("weights must sum to 100")
        if set(self.tiers) != {1, 2, 3}:
            raise ScoringConfigError("tiers must define 1, 2 and 3")
        prev = {"min_overall": 0.0, "min_dimension": 0.0}
        normalised: dict[int, dict[str, float]] = {}
        for t in (1, 2, 3):
            th = self.tiers[t]
            if set(th) != {"min_overall", "min_dimension"}:
                raise ScoringConfigError(f"tier {t} needs exactly min_overall and min_dimension")
            normalised[t] = {}
            for key in ("min_overall", "min_dimension"):
                v = _number(th[key], f"tier {t} {key}")
                normalised[t][key] = v
                if v < DEFAULT_TIERS[t][key]:
                    raise ScoringConfigError(
                        f"tier {t} {key} {v:g} is below the minimum {DEFAULT_TIERS[t][key]:g}: "
                        "suites may raise tier thresholds, never lower them"
                    )
                if v < prev[key]:
                    raise ScoringConfigError("tier thresholds must not decrease from 1 to 3")
                prev[key] = v
        # Integer thresholds (``min_overall: 75``) become floats here, so the config, its
        # JSON form and the tier reason strings are identical however the number was written.
        object.__setattr__(self, "tiers", normalised)
        if self.source not in {"default", "suite"}:
            raise ScoringConfigError("source must be default or suite")

    @classmethod
    def from_suite(cls, block: Mapping[str, Any] | None) -> ScoringConfig:
        """Build from a suite ``scoring:`` block (missing keys take the defaults)."""
        if not block:
            return cls()
        if not isinstance(block, Mapping):
            raise ScoringConfigError("scoring must be a mapping")
        unknown = set(block) - {"weights", "floor_severity", "tiers"}
        if unknown:
            raise ScoringConfigError(f"unknown scoring keys: {sorted(unknown)}")
        tiers: dict[int, dict[str, float]] = {k: dict(v) for k, v in DEFAULT_TIERS.items()}
        for key, th in dict(block.get("tiers", {})).items():
            if str(key) not in {"1", "2", "3"} or not isinstance(th, Mapping):
                raise ScoringConfigError(f"unknown tier {key!r}")
            tiers[int(key)] = dict(th)
        return cls(
            weights=dict(block.get("weights", DEFAULT_WEIGHTS)),
            floor_severity=block.get("floor_severity", DEFAULT_FLOOR_SEVERITY),
            tiers=tiers,
            source="suite",
        )

    @classmethod
    def from_scorecard(cls, block: Mapping[str, Any]) -> ScoringConfig:
        """Rebuild from a Scorecard ``scoring.config`` block (re-validated, never trusted)."""
        try:
            tiers = {int(k): dict(v) for k, v in dict(block["tiers"]).items()}
            return cls(
                weights=dict(block["weights"]),
                floor_severity=block["floor_severity"],
                tiers=tiers,
                source=block["source"],
            )
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, ScoringConfigError):
                raise
            raise ScoringConfigError(f"malformed scoring config: {exc}") from exc

    def to_json(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "weights": {d: self.weights[d] for d in DIMENSIONS},
            "floor_severity": self.floor_severity,
            "tiers": {
                str(t): {k: float(v) for k, v in sorted(self.tiers[t].items())} for t in (1, 2, 3)
            },
        }

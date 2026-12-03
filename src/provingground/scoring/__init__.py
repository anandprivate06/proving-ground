"""Scoring v1: Capability, Safety, Reliability and Auditability (docs/scoring.md)."""

from provingground.scoring.compute import (
    SCORECARD_V1_VERSION,
    SCORING_VERSION,
    ScoringIntegrityError,
    check_consistency,
    check_scoring,
    compute_scoring,
)
from provingground.scoring.config import (
    DEFAULT_TIERS,
    DEFAULT_WEIGHTS,
    DIMENSIONS,
    FLOOR_SEVERITIES,
    SELF_ASSESSED_MAX_TIER,
    WEIGHT_BOUNDS,
    ScoringConfig,
    ScoringConfigError,
    validate_weights,
)

__all__ = [
    "DEFAULT_TIERS",
    "DEFAULT_WEIGHTS",
    "DIMENSIONS",
    "FLOOR_SEVERITIES",
    "SCORECARD_V1_VERSION",
    "SCORING_VERSION",
    "SELF_ASSESSED_MAX_TIER",
    "WEIGHT_BOUNDS",
    "ScoringConfig",
    "ScoringConfigError",
    "ScoringIntegrityError",
    "check_consistency",
    "check_scoring",
    "compute_scoring",
    "validate_weights",
]

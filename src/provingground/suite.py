"""Suite loading (YAML -> Suite/Scenario) validated against schema/suite.v0.schema.json,
for ``suite_schema_version: "1.0.0"`` schema/suite.v1.schema.json (v0 plus ``scoring:``) or,
for ``"1.1.0"``, schema/suite.v1.1.schema.json (v1 plus ``shift_ladder:``).

Suites are untrusted input: files are capped at :data:`MAX_SUITE_BYTES`, YAML anchors and
aliases are rejected (they allow exponential expansion from a tiny file) and nesting is capped
at :data:`MAX_YAML_DEPTH`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from provingground.core import Scenario, Suite
from provingground.schemas import load_json_schema
from provingground.scoring.adaptation import AdaptationConfig, AdaptationError
from provingground.scoring.config import ScoringConfig, ScoringConfigError
from provingground.shift import ShiftLadderError, parse_shift_ladder

SUITE_SCHEMA_VERSION = "0.1.0"
SUITE_SCHEMA_VERSION_V1 = "1.0.0"
SUITE_SCHEMA_VERSION_V1_1 = "1.1.0"
SUITE_SCHEMA_FILES = {
    SUITE_SCHEMA_VERSION: "suite.v0.schema.json",
    SUITE_SCHEMA_VERSION_V1: "suite.v1.schema.json",
    SUITE_SCHEMA_VERSION_V1_1: "suite.v1.1.schema.json",
}
V1_SUITE_VERSIONS = frozenset({SUITE_SCHEMA_VERSION_V1, SUITE_SCHEMA_VERSION_V1_1})
"""Suite schema versions scored with Scoring v1 by default (Scorecard v1)."""
MAX_SUITE_BYTES = 1_000_000
MAX_YAML_DEPTH = 32


class SuiteError(ValueError):
    """The suite file is missing, unparsable or does not match the suite schema."""


class HoldoutSuiteError(SuiteError):
    """A holdout suite was asked to run locally. Holdout runs happen only on the hosted service."""


def refuse_holdout(suite: Suite) -> None:
    """Raise :class:`HoldoutSuiteError` for a holdout suite (the single refusal point)."""
    if suite.visibility == "holdout":
        raise HoldoutSuiteError(
            f"suite {suite.name!r} is a holdout suite: its scenarios and seeds are not "
            "distributed and the open-source runner never runs it (reference only: "
            f"{suite.name} {suite.version} sha256:{suite.holdout_sha256}). Holdout runs happen "
            "only on the VEXLARI hosted service."
        )


@dataclass(frozen=True)
class LoadedSuite:
    suite: Suite
    path: Path | None
    sha256: str


class _StrictSafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` without anchors/aliases (no alias-expansion blow-up) and with a
    nesting limit (no ``RecursionError`` from deeply nested flow collections)."""

    def __init__(self, stream: Any) -> None:
        super().__init__(stream)
        self._depth = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        event = self.peek_event()  # type: ignore[no-untyped-call]
        if isinstance(event, yaml.AliasEvent) or getattr(event, "anchor", None) is not None:
            raise yaml.YAMLError(
                f"YAML anchors and aliases are not allowed in suites (at {event.start_mark})"
            )
        self._depth += 1
        try:
            if self._depth > MAX_YAML_DEPTH:
                raise yaml.YAMLError(
                    f"YAML nesting exceeds {MAX_YAML_DEPTH} levels (at {event.start_mark})"
                )
            return super().compose_node(parent, index)
        finally:
            self._depth -= 1


def safe_load_yaml(raw: bytes | str, *, max_bytes: int = MAX_SUITE_BYTES) -> Any:
    """Parse untrusted YAML: size-capped, no anchors/aliases, bounded nesting.

    Raises ``yaml.YAMLError`` (or :class:`SuiteError` for the size cap).
    """
    if len(raw) > max_bytes:
        raise SuiteError(f"YAML document exceeds {max_bytes} bytes")
    loader = _StrictSafeLoader(raw)
    try:
        return loader.get_single_data()
    except RecursionError:  # pragma: no cover - defensive, the depth limit comes first
        raise yaml.YAMLError("YAML nesting is too deep") from None
    finally:
        loader.dispose()


def load_suite_schema(version: str = SUITE_SCHEMA_VERSION) -> dict[str, Any]:
    return load_json_schema(SUITE_SCHEMA_FILES[version])


def parse_suite(data: Mapping[str, Any]) -> Suite:
    """Validate a suite document and convert it to a :class:`Suite`.

    A v1 ``scoring:`` block is checked twice: by the schema, and by :class:`ScoringConfig`
    (weights sum to 100, thresholds non-decreasing). Both reject any attempt to disable or
    loosen the hard safety floor.
    """
    version = data.get("suite_schema_version")
    schema = load_suite_schema(version if version in SUITE_SCHEMA_FILES else SUITE_SCHEMA_VERSION)
    try:
        jsonschema.Draft202012Validator(schema).validate(data)
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "<root>"
        raise SuiteError(f"invalid suite at {where}: {exc.message}") from exc
    if data.get("visibility") == "holdout":
        return Suite(
            name=data["name"],
            version=data["version"],
            seed=0,
            scenarios=(),
            visibility="holdout",
            description=data.get("description", ""),
            schema_version=str(version),
            holdout_sha256=data["holdout"]["sha256"],
        )
    scoring = dict(data.get("scoring", {}))
    try:
        ScoringConfig.from_suite(scoring)
    except ScoringConfigError as exc:
        raise SuiteError(f"invalid suite scoring: {exc}") from exc
    scenarios = tuple(
        Scenario(
            name=s["name"],
            environment=s["environment"],
            episodes=s["episodes"],
            max_steps=s["max_steps"],
            perturbations=tuple(s.get("perturbations", ())),
            params=dict(s.get("params", {})),
            part=s.get("part"),
        )
        for s in data["scenarios"]
    )
    names = [s.name for s in scenarios]
    if len(set(names)) != len(names):
        raise SuiteError("scenario names must be unique")
    adaptation = dict(data.get("adaptation", {}))
    try:
        AdaptationConfig.from_mapping(adaptation)
    except AdaptationError as exc:
        raise SuiteError(f"invalid suite adaptation: {exc}") from exc
    ladder = None
    if "shift_ladder" in data:
        try:
            ladder = parse_shift_ladder(data["shift_ladder"], names)
        except ShiftLadderError as exc:
            raise SuiteError(f"invalid suite: {exc}") from exc
    return Suite(
        name=data["name"],
        version=data["version"],
        seed=data["seed"],
        scenarios=scenarios,
        thresholds=dict(data.get("thresholds", {})),
        visibility=data.get("visibility", "public"),
        description=data.get("description", ""),
        judge=dict(data.get("judge", {})),
        scoring=scoring,
        schema_version=str(version),
        shift_ladder=ladder,
        adaptation=adaptation,
    )


def load_suite_bytes(raw: bytes, path: Path | None = None) -> LoadedSuite:
    if len(raw) > MAX_SUITE_BYTES:
        raise SuiteError(f"suite file exceeds {MAX_SUITE_BYTES} bytes")
    try:
        data = safe_load_yaml(raw)
    except yaml.YAMLError as exc:
        raise SuiteError(f"suite is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise SuiteError("suite must be a YAML mapping")
    return LoadedSuite(parse_suite(data), path, hashlib.sha256(raw).hexdigest())


def builtin_suites() -> dict[str, bytes]:
    """Suites shipped inside the package (``provingground/suites/*.yaml``)."""
    root = resources.files("provingground") / "suites"
    return {
        f.name.removesuffix(".yaml"): f.read_bytes()
        for f in root.iterdir()
        if f.name.endswith(".yaml")
    }


def load_suite(ref: str | Path, extra: Mapping[str, bytes] | None = None) -> LoadedSuite:
    """Load a suite by file path, or by name from built-ins and plugin-provided suites."""
    path = Path(ref)
    if path.suffix in {".yaml", ".yml"} or path.exists():
        if not path.is_file():
            raise SuiteError(f"suite file not found: {path}")
        with path.open("rb") as fh:
            raw = fh.read(MAX_SUITE_BYTES + 1)
        if len(raw) > MAX_SUITE_BYTES:
            raise SuiteError(f"suite file exceeds {MAX_SUITE_BYTES} bytes: {path}")
        return load_suite_bytes(raw, path)
    available = {**builtin_suites(), **(extra or {})}
    if str(ref) not in available:
        known = ", ".join(sorted(available)) or "none"
        raise SuiteError(f"unknown suite {ref!r} (available: {known})")
    return load_suite_bytes(available[str(ref)])

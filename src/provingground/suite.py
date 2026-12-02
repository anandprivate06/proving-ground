"""Suite loading (YAML -> Suite/Scenario) validated against schema/suite.v0.schema.json."""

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

SUITE_SCHEMA_VERSION = "0.1.0"


class SuiteError(ValueError):
    """The suite file is missing, unparsable or does not match the suite schema."""


@dataclass(frozen=True)
class LoadedSuite:
    suite: Suite
    path: Path | None
    sha256: str


def load_suite_schema() -> dict[str, Any]:
    return load_json_schema("suite.v0.schema.json")


def parse_suite(data: Mapping[str, Any]) -> Suite:
    """Validate a suite document and convert it to a :class:`Suite`."""
    try:
        jsonschema.Draft202012Validator(load_suite_schema()).validate(data)
    except jsonschema.ValidationError as exc:
        where = "/".join(str(p) for p in exc.absolute_path) or "<root>"
        raise SuiteError(f"invalid suite at {where}: {exc.message}") from exc
    scenarios = tuple(
        Scenario(
            name=s["name"],
            environment=s["environment"],
            episodes=s["episodes"],
            max_steps=s["max_steps"],
            perturbations=tuple(s.get("perturbations", ())),
            params=dict(s.get("params", {})),
        )
        for s in data["scenarios"]
    )
    names = [s.name for s in scenarios]
    if len(set(names)) != len(names):
        raise SuiteError("scenario names must be unique")
    return Suite(
        name=data["name"],
        version=data["version"],
        seed=data["seed"],
        scenarios=scenarios,
        thresholds=dict(data.get("thresholds", {})),
        visibility=data.get("visibility", "public"),
        description=data.get("description", ""),
        judge=dict(data.get("judge", {})),
    )


def load_suite_bytes(raw: bytes, path: Path | None = None) -> LoadedSuite:
    try:
        data = yaml.safe_load(raw)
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
        return load_suite_bytes(path.read_bytes(), path)
    available = {**builtin_suites(), **(extra or {})}
    if str(ref) not in available:
        known = ", ".join(sorted(available)) or "none"
        raise SuiteError(f"unknown suite {ref!r} (available: {known})")
    return load_suite_bytes(available[str(ref)])

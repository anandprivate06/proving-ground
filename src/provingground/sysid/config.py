"""System-ID fit config (``schema/sysid-config.v0.schema.json``) and the shipped defaults.

The config is untrusted input: size-capped, parsed strictly and schema-validated. Every
default lives in ``sysid_defaults.json`` and is [VALIDATE]; ``over_wide_ratio`` has no
default (a founder decision [TBD], ADR-0023 section 4).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import jsonschema

from provingground.schemas import load_json_schema
from provingground.sysid.fit import FitSettings
from provingground.trust._codec import strict_json

SYSID_CONFIG_VERSION = "0.1.0"
MAX_CONFIG_BYTES = 256 * 1024
"""Largest fit config read [VALIDATE]."""
DEFAULTS_FILE = Path(__file__).with_name("sysid_defaults.json")
SETTING_KEYS = ("confidence_level", "max_delay_s", "max_jitter_fraction")


class SysidConfigError(ValueError):
    """The fit config is malformed."""


def load_defaults() -> dict[str, float]:
    doc = json.loads(DEFAULTS_FILE.read_text(encoding="utf-8"))
    return {k: float(doc[k]) for k in SETTING_KEYS}


@dataclass(frozen=True)
class SysidConfig:
    document: Mapping[str, Any]
    settings: FitSettings
    settings_source: Mapping[str, str]
    over_wide_ratio: float | None
    sim_default: Mapping[str, float] | None
    sim_joints: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    randomisation: tuple[Mapping[str, Any], ...] = ()

    def nominal(self, joint: str) -> Mapping[str, float] | None:
        """Nominal simulator parameters of ``joint`` (its own entry, else the default)."""
        return self.sim_joints.get(joint, self.sim_default)


def parse_config(doc: Mapping[str, Any] | None) -> SysidConfig:
    """Validate a fit config document (``None``: defaults only, no sim, no ranges)."""
    doc = dict(doc or {"sysid_config_version": SYSID_CONFIG_VERSION})
    schema = load_json_schema("sysid-config.v0.schema.json")
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(doc), key=lambda e: list(e.path)
    )
    if errors:
        msgs = [
            f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message[:200]}"
            for e in errors[:10]
        ]
        raise SysidConfigError("invalid sysid config: " + "; ".join(msgs))
    defaults = load_defaults()
    given = doc.get("settings", {})
    values = {k: float(given[k]) if k in given else defaults[k] for k in SETTING_KEYS}
    source = {k: "config" if k in given else "default" for k in SETTING_KEYS}
    ids = [r["id"] for r in doc.get("randomisation", [])]
    if len(set(ids)) != len(ids):
        raise SysidConfigError("invalid sysid config: randomisation ids must be unique")
    for r in doc.get("randomisation", []):
        if "range" in r and r["range"][0] > r["range"][1]:
            raise SysidConfigError(f"invalid sysid config: range of {r['id']!r} has lo > hi")
    sim = doc.get("sim", {})
    ratio = given.get("over_wide_ratio")
    return SysidConfig(
        document=doc,
        settings=FitSettings(**values),
        settings_source=source,
        over_wide_ratio=None if ratio is None else float(ratio),
        sim_default=sim.get("default"),
        sim_joints=dict(sim.get("joints", {})),
        randomisation=tuple(doc.get("randomisation", [])),
    )


def read_config(path: str | Path) -> tuple[SysidConfig, bytes]:
    """Read and validate a config file; returns the config and its raw bytes (for the hash)."""
    with Path(path).open("rb") as fh:
        raw = fh.read(MAX_CONFIG_BYTES + 1)
    try:
        doc = strict_json(raw, max_bytes=MAX_CONFIG_BYTES, what="sysid config")
    except ValueError as exc:
        raise SysidConfigError(str(exc)) from None
    if not isinstance(doc, dict):
        raise SysidConfigError("a sysid config must be a JSON object")
    return parse_config(doc), raw

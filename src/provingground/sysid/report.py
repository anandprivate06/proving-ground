"""System-ID report (ADR-0023 section 5): a separate, hashed, optionally signed artefact.

``digest`` is the SHA-256 of the RFC 8785 (JCS) form of the report without ``digest`` and
``signature``; a ``signature`` uses the Scorecard scheme (ES256/PS256 over the JCS form
without ``signature``), so :func:`provingground.verify.verify_scorecard` checks it. The same
inputs and settings give a byte-identical report. Scorecards are not changed.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import jsonschema

from provingground import __version__
from provingground.jcs import canonicalize
from provingground.schemas import load_json_schema
from provingground.suite import MAX_SUITE_BYTES, builtin_suites, load_suite_bytes, safe_load_yaml
from provingground.sysid.config import SysidConfig
from provingground.sysid.fit import (
    EQUATION,
    MAX_REPORT_WORK,
    MODEL_NAME,
    MODEL_VERSION,
    FitError,
    estimated_work,
    fit_joint,
    round_sig,
)
from provingground.sysid.log import ActuatorLog
from provingground.trust._codec import strict_json

SYSID_REPORT_VERSION = "0.1.0"
MAX_REPORT_BYTES = 16 * 2**20
"""Largest report ``pg sysid verify`` reads [VALIDATE]."""
NOTICE = (
    "Evidence, not certification: how well a first-order actuator model with dead time and "
    "Coulomb friction, and the simulator's nominal parameters, reproduce the supplied logs. "
    "It does not show that the simulator is correct or that a policy is safe on the robot. "
    "Settings and limits are [VALIDATE]; the over-wide ratio is a founder decision [TBD]."
)
LIMITS = (
    "no saturation, backlash, Stribeck or viscous friction term "
    "(viscous losses are absorbed into a)",
    "equation-error least squares is biased when the measurement itself is noisy",
    "intervals assume white residuals and are optimistic otherwise",
    "the delay is searched in whole samples only",
)


POSITION_UNITS = frozenset({"rad", "deg", "m", "mm"})
"""Measured units for which ``sgn(y)`` is not a Coulomb friction term (review of #72)."""


class SysidReportError(ValueError):
    """A report is invalid, or its digest or signature does not match."""


class SuiteRanges:
    """Randomisation values read from a suite v1.1 file (raw YAML, after full validation)."""

    def __init__(self, raw: bytes) -> None:
        loaded = load_suite_bytes(raw)
        self.name = loaded.suite.name
        self.version = loaded.suite.version
        self.sha256 = loaded.sha256
        self._doc = safe_load_yaml(raw)

    @classmethod
    def load(cls, ref: str | Path) -> SuiteRanges:
        path = Path(ref)
        if path.suffix in {".yaml", ".yml"} or path.exists():
            with path.open("rb") as fh:
                raw = fh.read(MAX_SUITE_BYTES + 1)
            return cls(raw)
        suites = builtin_suites()
        if str(ref) not in suites:
            raise SysidReportError(f"unknown suite {ref!r}")
        return cls(suites[str(ref)])

    def lookup(self, level: str, perturbation: str, param: str) -> tuple[float, float]:
        where = f"suite {self.name}: {level}/{perturbation}/{param}"
        ladder = self._doc.get("shift_ladder") or {}
        for lv in ladder.get("levels", []):
            if lv.get("level") != level:
                continue
            for p in lv.get("perturbations", []) or []:
                if p.get("id") != perturbation:
                    continue
                params = p.get("params") or {}
                if param not in params:
                    break
                value = params[param]
                if isinstance(value, int | float):
                    return float(value), float(value)
                if isinstance(value, Mapping) and isinstance(value.get("$sample"), Mapping):
                    uni = value["$sample"].get("uniform")
                    if (
                        isinstance(uni, list)
                        and len(uni) == 2
                        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in uni)
                    ):
                        return float(uni[0]), float(uni[1])
                raise SysidReportError(f"{where} is not a number or a $sample uniform range")
        raise SysidReportError(f"{where} not found")


def report_digest(report: Mapping[str, Any]) -> str:
    body = {k: v for k, v in report.items() if k not in ("digest", "signature")}
    return hashlib.sha256(canonicalize(body)).hexdigest()


def _entry(log_index: int, log: ActuatorLog, joint: str, config: SysidConfig) -> dict[str, Any]:
    j = log.joints[joint]
    base: dict[str, Any] = {
        "log": log_index,
        "joint": joint,
        "component": j.component,
        "command_unit": j.command_unit,
        "measured_unit": j.measured_unit,
    }
    try:
        fitted = fit_joint(j.t_s, j.command, j.measured, config.settings, config.nominal(joint))
    except (FitError, ArithmeticError) as exc:
        # One bad joint is reported without a fit; the rest of the report still builds.
        why = str(exc) if isinstance(exc, FitError) else f"numerical error: {type(exc).__name__}"
        return {
            **base,
            "samples": len(j.t_s),
            "rows": 0,
            "sample_period_s": None,
            "delays_searched": 0,
            "fit": {
                "available": False,
                "reason": why[:300],
                "physical": None,
                "raw": None,
                "parameters": None,
                "notes": [],
            },
            "errors": None,
            "sim": {
                "available": False,
                "reason": "no fit",
                "nominal": None,
                "free_run_rmse": None,
                "free_run_nrmse": None,
                "parameters": None,
            },
        }
    params = fitted["fit"]["parameters"]
    if params:
        if params.get("strength"):
            params["strength"]["unit"] = f"{j.measured_unit}/{j.command_unit}"
        if params.get("friction"):
            params["friction"]["unit"] = j.measured_unit
    if j.measured_unit in POSITION_UNITS and fitted["fit"]["available"]:
        fitted["fit"]["notes"].append(
            f"the response is a position ({j.measured_unit}): sgn(y) is Coulomb friction only "
            "for velocity- or torque-like responses, so read friction as a model term, not as "
            "joint friction"
        )
    return {**base, **fitted}


def _real_interval(
    entry: Mapping[str, Any], parameter: str, scale: str, config: SysidConfig
) -> tuple[list[float] | None, str | None]:
    fit = entry["fit"]
    if not fit["available"] or not fit["parameters"] or fit["parameters"].get(parameter) is None:
        return None, "no fitted interval"
    lo, hi = fit["parameters"][parameter]["ci"]
    if lo is None or hi is None:
        return None, "no fitted interval"
    if scale == "absolute":
        return [lo, hi], None
    nominal = config.nominal(entry["joint"]) or {}
    key = {"delay": "delay_s", "time_constant": "time_constant_s"}.get(parameter, parameter)
    nom = nominal.get(key)
    if nom is None or nom <= 0:
        return None, "a relative range needs a positive nominal value"
    return [lo / nom, hi / nom], None


def evaluate_range(
    spec: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
    config: SysidConfig,
    suite: SuiteRanges | None,
) -> dict[str, Any]:
    """Apply the over-wide rule of ADR-0023 section 4 to one randomisation range."""
    if "range" in spec:
        lo, hi = float(spec["range"][0]), float(spec["range"][1])
        source = "config"
    else:
        if suite is None:
            raise SysidReportError(f"range {spec['id']!r} has a suite_ref: pass --suite")
        ref = spec["suite_ref"]
        lo, hi = suite.lookup(ref["level"], ref["perturbation"], ref["param"])
        source = "suite"
        if lo > hi:
            raise SysidReportError(f"range {spec['id']!r}: the suite gives lo > hi")
    wanted = spec.get("joints")
    used: list[str] = []
    skipped: list[dict[str, str]] = []
    lows: list[float] = []
    highs: list[float] = []
    for e in entries:
        if wanted is not None and e["joint"] not in wanted:
            continue
        name = f"{e['log']}:{e['joint']}"
        interval, why = _real_interval(e, spec["parameter"], spec["scale"], config)
        if interval is None:
            skipped.append({"joint": name, "reason": why or ""})
            continue
        used.append(name)
        lows.append(interval[0])
        highs.append(interval[1])
    out: dict[str, Any] = {
        "id": spec["id"],
        "parameter": spec["parameter"],
        "scale": spec["scale"],
        "source": source,
        "suite_ref": dict(spec["suite_ref"]) if "suite_ref" in spec else None,
        "range": [round_sig(lo), round_sig(hi)],
        "joints": used,
        "skipped": skipped,
        "envelope": None,
        "width_ratio": None,
        "margin_low": None,
        "margin_high": None,
        "over_wide_ratio": config.over_wide_ratio,
        "status": "unavailable",
        "reason": None,
    }
    if wanted is not None:
        missing = sorted(set(wanted) - {e["joint"] for e in entries})
        for j in missing:
            skipped.append({"joint": j, "reason": "not in any log"})
    if not used:
        out["reason"] = "no fitted interval for the listed joints"
        return out
    e_lo, e_hi = min(lows), max(highs)
    out["envelope"] = [round_sig(e_lo), round_sig(e_hi)]
    out["margin_low"] = round_sig(e_lo - lo)
    out["margin_high"] = round_sig(hi - e_hi)
    width, e_width = hi - lo, e_hi - e_lo
    if e_width > 0:
        out["width_ratio"] = round_sig(width / e_width)
    if hi < e_lo or lo > e_hi:
        out["status"], out["reason"] = "disjoint", "the range never reaches the measured envelope"
    elif lo > e_lo or hi < e_hi:
        out["status"], out["reason"] = (
            "does_not_cover",
            "part of the measured envelope is outside the range",
        )
    elif config.over_wide_ratio is None:
        out["status"], out["reason"] = (
            "contains",
            "over_wide_ratio not configured [TBD]: no width judgement",
        )
    elif e_width == 0:
        # A zero-width envelope (for example an exact fit) gives no width to compare with:
        # no width judgement, whatever the ratio (review of #72).
        out["status"] = "contains"
        out["reason"] = "the measured envelope has zero width: no width judgement"
    else:
        over = width / e_width > config.over_wide_ratio
        out["status"] = "over_wide" if over else "ok"
        out["reason"] = (
            f"the range is {width / e_width:.4g} times as wide as the measured envelope"
            if over
            else None
        )
    return out


def _worst(entries: Sequence[Mapping[str, Any]], path: tuple[str, str]) -> dict[str, Any] | None:
    best: tuple[float, str] | None = None
    for e in entries:
        block = e.get(path[0])
        value = block.get(path[1]) if isinstance(block, Mapping) else None
        if value is None:
            continue
        name = f"{e['log']}:{e['joint']}"
        if best is None or value > best[0]:
            best = (value, name)
    return None if best is None else {"joint": best[1], "value": best[0]}


def build_report(
    logs: Sequence[ActuatorLog],
    config: SysidConfig,
    *,
    config_sha256: str | None = None,
    embodiment: Mapping[str, Any] | None = None,
    suite: SuiteRanges | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Fit every joint of every log and assemble a schema-valid, digested report."""
    if not logs:
        raise SysidReportError("at least one actuator log is needed")
    if embodiment is not None:
        _check_components(logs, embodiment)
    work = sum(
        estimated_work(j.t_s, config.settings.max_delay_s)
        for log in logs
        for j in log.joints.values()
    )
    if work > MAX_REPORT_WORK:
        raise SysidReportError(
            f"about {work} rows x candidate delays in total, more than {MAX_REPORT_WORK}: "
            "split the logs or lower max_delay_s"
        )
    entries = [
        _entry(i, log, joint, config) for i, log in enumerate(logs) for joint in sorted(log.joints)
    ]
    ranges = [evaluate_range(spec, entries, config, suite) for spec in config.randomisation]
    flags: dict[str, int] = {}
    for r in ranges:
        flags[r["status"]] = flags.get(r["status"], 0) + 1
    report: dict[str, Any] = {
        "sysid_report_version": SYSID_REPORT_VERSION,
        "tool": {"name": "vexlari-proving-ground", "version": __version__},
        "notice": NOTICE,
        "model": {
            "name": MODEL_NAME,
            "version": MODEL_VERSION,
            "equation": EQUATION,
            "method": (
                "ordinary least squares per delay over a common window; exhaustive "
                "whole-sample delay search; Wald, delta-method and profile-likelihood "
                "(delay) intervals"
            ),
            "limits": list(LIMITS),
        },
        "inputs": {
            "logs": [
                {
                    "sha256": log.sha256,
                    "format": log.format,
                    "bytes": log.bytes,
                    "samples": log.samples,
                    "joints": sorted(log.joints),
                }
                for log in logs
            ],
            "config_sha256": config_sha256,
            "config": json.loads(json.dumps(config.document)),
            "embodiment": None
            if embodiment is None
            else {k: embodiment[k] for k in ("name", "version", "sha256")},
            "suite": None
            if suite is None
            else {"name": suite.name, "version": suite.version, "sha256": suite.sha256},
        },
        "settings": {
            "confidence_level": config.settings.confidence_level,
            "max_delay_s": config.settings.max_delay_s,
            "max_jitter_fraction": config.settings.max_jitter_fraction,
            "over_wide_ratio": config.over_wide_ratio,
            "source": dict(config.settings_source),
        },
        "components": entries,
        "randomisation": ranges,
        "summary": {
            "joints": len(entries),
            "fitted": sum(1 for e in entries if e["fit"]["available"]),
            "physical": sum(1 for e in entries if e["fit"]["physical"]),
            "worst_free_run_nrmse": _worst(entries, ("errors", "free_run_nrmse")),
            "worst_sim_free_run_nrmse": _worst(entries, ("sim", "free_run_nrmse")),
            "range_status": dict(sorted(flags.items())),
            "grade": None,
            "grade_note": "no grade bands are defined [TBD]",
        },
    }
    if created_at is not None:
        report["created_at"] = created_at
    report["digest"] = report_digest(report)
    validate_report(report)
    return report


def _check_components(logs: Sequence[ActuatorLog], embodiment: Mapping[str, Any]) -> None:
    components = {c["id"]: c for c in embodiment["document"].get("components", [])}
    for log in logs:
        for j in log.joints.values():
            if j.component is None:
                continue
            comp = components.get(j.component)
            if comp is None:
                raise SysidReportError(
                    f"joint {j.id!r}: component {j.component!r} is not in the embodiment manifest"
                )
            if comp.get("kind") != "actuator":
                raise SysidReportError(
                    f"joint {j.id!r}: component {j.component!r} is a {comp.get('kind')}, "
                    "not an actuator"
                )


def validate_report(report: Mapping[str, Any]) -> None:
    schema = load_json_schema("sysid-report.v0.schema.json")
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(report), key=lambda e: list(e.path)
    )
    if errors:
        msgs = [
            f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message[:200]}"
            for e in errors[:10]
        ]
        raise SysidReportError("invalid sysid report: " + "; ".join(msgs))


def load_report(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as fh:
        raw = fh.read(MAX_REPORT_BYTES + 1)
    try:
        doc = strict_json(raw, max_bytes=MAX_REPORT_BYTES, what="sysid report")
    except ValueError as exc:
        raise SysidReportError(str(exc)) from None
    if not isinstance(doc, dict):
        raise SysidReportError("a sysid report must be a JSON object")
    return doc


def verify_report(report: Mapping[str, Any], public_key_pem: bytes | None = None) -> str:
    """Check the schema and the digest, and the signature when a key is given.

    Returns a one-line status. Raises :class:`SysidReportError` on any mismatch, and when the
    report is signed but no key is given (a signature is never silently skipped).
    """
    validate_report(report)
    if report["digest"] != report_digest(report):
        raise SysidReportError("digest does not match the report content")
    if "signature" not in report:
        if public_key_pem is not None:
            raise SysidReportError("the report is not signed")
        return "digest valid; unsigned (self-assessed)"
    if public_key_pem is None:
        raise SysidReportError("signed report: pass --public-key to check the signature")
    from provingground.verify import SignatureError, verify_scorecard

    try:
        key_id = verify_scorecard(report, public_key_pem)
    except SignatureError as exc:
        raise SysidReportError(str(exc)) from None
    return f"digest valid; signature valid (key_id={key_id}; self-assessed)"


def sign_report(
    report: Mapping[str, Any],
    private_key_pem: bytes,
    *,
    key_id: str,
    verify_url: str,
    password: bytes | None = None,
) -> dict[str, Any]:
    """Self-sign a report (same key rules as ``pg sign``); it stays self-assessed."""
    verify_report({k: v for k, v in report.items() if k != "signature"})
    from provingground.verify import SignatureError, sign_json_document

    try:
        return sign_json_document(
            {k: v for k, v in report.items() if k != "signature"},
            private_key_pem,
            key_id=key_id,
            verify_url=verify_url,
            password=password,
        )
    except SignatureError as exc:
        raise SysidReportError(str(exc)) from None

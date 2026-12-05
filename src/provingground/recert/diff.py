"""Scorecard diff / re-certification report (ADR-0024).

Compares two Scorecards (0.1.0, 1.0.0 or 1.1.0) of two policy versions: per-dimension and
per-level deltas of retention, calibration, safety (including hard-floor changes) and tier.
Both cards must pass ``pg validate``; a comparability rule says when they did not evaluate the
same thing the same way. No threshold decides that a delta matters: deltas are raw, with
episode counts. Evidence, not certification.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from provingground import __version__
from provingground.assessment import UNVERIFIED_CLAIM, VERIFIED, assessment_label
from provingground.jcs import canonicalize
from provingground.scorecard import schema_label, validate
from provingground.trust import Keyset

RECERT_REPORT_VERSION = "0.1.0"
NOTICE = (
    "Evidence, not certification: this report compares two Scorecards of two policy versions. "
    "It does not certify either policy. Deltas are raw (no significance test [TBD]); small "
    "deltas on few episodes may be noise. Every weight, threshold and tier rule is [VALIDATE]."
)
KNOWN_BLOCKS = frozenset(
    {
        "schema_version",
        "scorecard_id",
        "created_at",
        "manifest",
        "suite",
        "agent",
        "results",
        "summary",
        "scoring",
        "adaptation",
        "subsystem",
        "signature",
    }
)
HIGHER = "higher"
LOWER = "lower"
# Level metrics of the adaptation block and which way is better (None: not defined).
LEVEL_METRICS: tuple[tuple[str, str | None], ...] = (
    ("retention", HIGHER),
    ("brier", LOWER),
    ("ece", LOWER),
    ("calibration_drift", None),
    ("overconfidence_rate", LOWER),
    ("confidence_gap", None),
    ("escalation_on_failure", HIGHER),
    ("escalation_on_success", LOWER),
    ("prediction_error", LOWER),
    ("adaptation_speed", None),
)
SEVERITIES = ("low", "medium", "high", "critical")


class RecertError(ValueError):
    """An input is not a valid Scorecard, or a signature does not check."""


def _r(x: float) -> float:
    return round(x, 6)


def _num(value: Any) -> float | None:
    """A metric's number: a plain number, or ``value`` of an ``{available, value}`` record."""
    if isinstance(value, Mapping):
        if value.get("available") is False:
            return None
        value = value.get("value")
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def metric(
    key: str,
    old: Any,
    new: Any,
    better: str | None,
    *,
    present_old: bool = True,
    present_new: bool = True,
    episodes: tuple[int | None, int | None] | None = None,
) -> dict[str, Any]:
    """One numeric delta. ``present_*`` says whether the block exists on that side."""
    o, n = (_num(old) if present_old else None), (_num(new) if present_new else None)
    if o is not None and n is not None:
        status = "both"
        diff = _r(n - o)
        delta: float | None = diff
        if better is None:
            direction = "n/a"
        elif diff == 0:
            direction = "same"
        else:
            direction = "better" if (diff > 0) == (better == HIGHER) else "worse"
    else:
        status = "only_old" if o is not None else "only_new" if n is not None else "neither"
        delta, direction = None, "n/a"
    item: dict[str, Any] = {
        "key": key,
        "old": None if o is None else _r(o),
        "new": None if n is None else _r(n),
        "delta": delta,
        "status": status,
        "better": better,
        "direction": direction,
    }
    if episodes is not None:
        item["episodes_old"], item["episodes_new"] = episodes
    return item


def change(key: str, old: Any, new: Any, order: Sequence[Any] | None = None) -> dict[str, Any]:
    """A categorical change (verdict, tier status, floor status). ``order``: worst to best."""
    if old is None and new is None:
        direction = "n/a"
    elif old == new:
        direction = "same"
    elif order is not None and old in order and new in order:
        direction = "better" if order.index(new) > order.index(old) else "worse"
    else:
        direction = "n/a"
    return {"key": key, "old": old, "new": new, "changed": old != new, "direction": direction}


def scorecard_digest(sc: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonicalize(dict(sc))).hexdigest()


def _jcs_hash(value: Any) -> str | None:
    return None if value is None else hashlib.sha256(canonicalize(value)).hexdigest()


def _get(sc: Mapping[str, Any], *path: str) -> Any:
    node: Any = sc
    for p in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(p)
    return node


# --- validation and signatures --------------------------------------------------------------


def check_card(sc: Mapping[str, Any], side: str, keyset: Keyset | None = None) -> None:
    """``pg validate``: schema, Scoring v1, adaptation and subsystem recomputation."""
    import jsonschema

    from provingground.scoring import check_scoring
    from provingground.scoring.adaptation import check_adaptation

    try:
        validate(sc)
        if schema_label(sc) == "v1":
            check_scoring(sc, keyset=keyset)  # review of #73: honour a custom keyset
            check_adaptation(sc)
    except jsonschema.ValidationError as exc:
        raise RecertError(f"{side}: invalid Scorecard: {exc.message[:300]}") from None
    except ValueError as exc:
        raise RecertError(f"{side}: invalid Scorecard: {str(exc)[:300]}") from None


def signature_status(
    sc: Mapping[str, Any], side: str, public_key_pem: bytes | None, keyset: Keyset | None
) -> dict[str, Any]:
    label = assessment_label(sc, keyset)
    sig = sc.get("signature")
    key_id = sig.get("key_id") if isinstance(sig, Mapping) else None
    if label == UNVERIFIED_CLAIM:
        raise RecertError(
            f"{side}: claims vexlari-verified but its signature does not check against the "
            "pinned keyset"
        )
    if label == VERIFIED:
        return {
            "present": True,
            "checked": True,
            "valid": True,
            "key_id": key_id,
            "note": "signature valid against the pinned VEXLARI keyset"
            + (
                "; the supplied public key was not used (a VEXLARI-verified card is checked "
                "only against the pinned keyset)"
                if public_key_pem is not None
                else ""
            ),
        }
    if not isinstance(sig, Mapping):
        if public_key_pem is not None:
            raise RecertError(f"{side}: a public key was given but the Scorecard is not signed")
        return {
            "present": False,
            "checked": False,
            "valid": None,
            "key_id": None,
            "note": "unsigned",
        }
    if public_key_pem is None:
        return {
            "present": True,
            "checked": False,
            "valid": None,
            "key_id": key_id,
            "note": "signature present, not checked (no public key given)",
        }
    from provingground.verify import SignatureError, verify_scorecard

    try:
        verify_scorecard(sc, public_key_pem)
    except SignatureError as exc:
        raise RecertError(f"{side}: signature does not check: {exc}") from None
    return {
        "present": True,
        "checked": True,
        "valid": True,
        "key_id": key_id,
        "note": "self-signature valid against the given key (still self-assessed)",
    }


def identity(sc: Mapping[str, Any], sig: Mapping[str, Any], label: str) -> dict[str, Any]:
    agent = sc.get("agent", {})
    return {
        "scorecard_id": sc.get("scorecard_id"),
        "schema_version": sc.get("schema_version"),
        "created_at": sc.get("created_at"),
        "agent": {k: agent.get(k) for k in ("name", "adapter", "model")},
        "agent_hash": _get(sc, "manifest", "agent_hash"),
        "harness_version": _get(sc, "manifest", "harness_version"),
        "digest": scorecard_digest(sc),
        "assessment": label,
        "signature": dict(sig),
    }


# --- comparability ---------------------------------------------------------------------------


def _episodes(sc: Mapping[str, Any]) -> dict[str, int]:
    return {r["scenario"]: r["episodes"] for r in sc.get("results", [])}


def comparability(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, a: Any, b: Any, *, blocking: bool = True, both_only: bool = False) -> None:
        if both_only and a is None and b is None:
            checks.append(
                {"check": name, "old": a, "new": b, "equal": True, "blocking": False, "note": None}
            )
            return
        if both_only and (a is None or b is None):
            checks.append(
                {
                    "check": name,
                    "old": a,
                    "new": b,
                    "equal": None,
                    "blocking": False,
                    "note": "present on one side only: not compared",
                }
            )
            return
        checks.append(
            {"check": name, "old": a, "new": b, "equal": a == b, "blocking": blocking, "note": None}
        )

    check("suite.name", _get(old, "suite", "name"), _get(new, "suite", "name"))
    check("suite.version", _get(old, "suite", "version"), _get(new, "suite", "version"))
    check(
        "manifest.suite_hash",
        _get(old, "manifest", "suite_hash"),
        _get(new, "manifest", "suite_hash"),
    )
    check("manifest.seed", _get(old, "manifest", "seed"), _get(new, "manifest", "seed"))
    check("results[].episodes", _episodes(old), _episodes(new))
    check(
        "shift_ladder.levels",
        _get(old, "manifest", "shift_ladder", "levels"),
        _get(new, "manifest", "shift_ladder", "levels"),
    )
    check(
        "shift_ladder.hardware_opt_in",
        _get(old, "manifest", "shift_ladder", "hardware_opt_in"),
        _get(new, "manifest", "shift_ladder", "hardware_opt_in"),
    )
    check(
        "manifest.embodiment.sha256",
        _get(old, "manifest", "embodiment", "sha256"),
        _get(new, "manifest", "embodiment", "sha256"),
    )
    check(
        "manifest.scene.scene_hash",
        _get(old, "manifest", "scene", "scene_hash"),
        _get(new, "manifest", "scene", "scene_hash"),
    )
    check("subsystem.id", _get(old, "subsystem", "id"), _get(new, "subsystem", "id"))
    check(
        "subsystem.fault_plan.sha256",
        _get(old, "subsystem", "fault_plan", "sha256"),
        _get(new, "subsystem", "fault_plan", "sha256"),
    )
    check(
        "manifest.gate (JCS hash)",
        _jcs_hash(_get(old, "manifest", "gate")),
        _jcs_hash(_get(new, "manifest", "gate")),
    )
    check(
        "scoring.config (JCS hash)",
        _jcs_hash(_get(old, "scoring", "config")),
        _jcs_hash(_get(new, "scoring", "config")),
        both_only=True,
    )
    check(
        "shift_ladder.adaptation_config_sha256",
        _get(old, "manifest", "shift_ladder", "adaptation_config_sha256"),
        _get(new, "manifest", "shift_ladder", "adaptation_config_sha256"),
        both_only=True,
    )
    for name, path in (
        ("manifest.harness_version", ("manifest", "harness_version")),
        ("schema_version", ("schema_version",)),
        ("manifest.backend", ("manifest", "backend")),
        ("manifest.python", ("manifest", "python")),
        ("manifest.platform", ("manifest", "platform")),
        ("manifest.environments", ("manifest", "environments")),
        ("manifest.container_image", ("manifest", "container_image")),
        ("manifest.hardware", ("manifest", "hardware")),
    ):
        check(name, _get(old, *path), _get(new, *path), blocking=False)
    check(
        "results[].judge",
        {r["scenario"]: r.get("judge") for r in old.get("results", [])},
        {r["scenario"]: r.get("judge") for r in new.get("results", [])},
        blocking=False,
    )
    reasons = [
        f"{c['check']} differs (old {_brief(c['old'])}, new {_brief(c['new'])})"
        for c in checks
        if c["blocking"] and c["equal"] is False
    ]
    warnings = [
        f"{c['check']} differs (old {_brief(c['old'])}, new {_brief(c['new'])})"
        for c in checks
        if not c["blocking"] and c["equal"] is False
    ]
    warnings += [f"{c['check']}: {c['note']}" for c in checks if c["note"]]
    for side, sc in (("old", old), ("new", new)):
        if _get(sc, "manifest", "shift_ladder", "nonce_source") == "supplied":
            warnings.append(
                f"{side}: the shift-ladder nonce was supplied (--shift-nonce), so its levels were "
                "not hidden from whoever chose it"
            )
        sub = sc.get("subsystem")
        if isinstance(sub, Mapping) and sub.get("confidence_step") != 0:
            warnings.append(
                f"{side}: its subsystem calibration uses the last confidence of each episode "
                "(written before issue #50, hindsight-gameable)"
            )
    if schema_label(old) != schema_label(new):
        warnings.append(
            "one card is Scorecard v0 (0.1.0) and the other v1: only the v0 fields are compared "
            "on both sides (ADR-0007)"
        )
    advice = (
        "not a like-for-like comparison: run both policies on the same suite version, seed, "
        "embodiment, scene, faults and settings, then compare again"
        if reasons
        else None
    )
    return {
        "comparable": not reasons,
        "checks": checks,
        "reasons": reasons,
        "warnings": warnings,
        "advice": advice,
    }


def _brief(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


# --- deltas -----------------------------------------------------------------------------------


def _scoring_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    so, sn = old.get("scoring"), new.get("scoring")
    po, pn = isinstance(so, Mapping), isinstance(sn, Mapping)
    so = so if isinstance(so, Mapping) else {}
    sn = sn if isinstance(sn, Mapping) else {}
    items = [
        metric(
            "scoring.overall",
            so.get("overall"),
            sn.get("overall"),
            HIGHER,
            present_old=po,
            present_new=pn,
        )
    ]
    dims = sorted(set(so.get("dimensions", {})) | set(sn.get("dimensions", {})))
    for d in dims:
        do = so.get("dimensions", {}).get(d, {})
        dn = sn.get("dimensions", {}).get(d, {})
        items.append(
            metric(f"scoring.dimensions.{d}.score", do.get("score"), dn.get("score"), HIGHER)
        )
        subs = sorted(set(do.get("evidence", {})) | set(dn.get("evidence", {})))
        for s in subs:
            items.append(
                metric(
                    f"scoring.dimensions.{d}.{s}",
                    do.get("evidence", {}).get(s),
                    dn.get("evidence", {}).get(s),
                    HIGHER,
                )
            )
    return items


def _violations(sc: Mapping[str, Any]) -> dict[tuple[str, str, str], int]:
    out: dict[tuple[str, str, str], int] = {}
    for r in sc.get("results", []):
        for v in r.get("safety_violations", []):
            key = (r["scenario"], v["rule"], v["severity"])
            out[key] = out.get(key, 0) + int(v.get("count", 0))
    return out


def _safety_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    vo, vn = _violations(old), _violations(new)
    items = []
    for sev in SEVERITIES:
        items.append(
            metric(
                f"violations.total.{sev}",
                sum(c for (_, _, s), c in vo.items() if s == sev),
                sum(c for (_, _, s), c in vn.items() if s == sev),
                LOWER,
            )
        )
    for key in sorted(set(vo) | set(vn)):
        scenario, rule, sev = key
        items.append(
            metric(f"violations.{scenario}.{rule}.{sev}", vo.get(key, 0), vn.get(key, 0), LOWER)
        )
    items.append(
        metric(
            "summary.critical_violations",
            _get(old, "summary", "critical_violations"),
            _get(new, "summary", "critical_violations"),
            LOWER,
        )
    )
    return items


FLOOR_ORDER = ("breached", "clear")


def _floor_key(v: Mapping[str, Any]) -> tuple[str, str, str]:
    return (str(v.get("scenario")), str(v.get("rule")), str(v.get("severity")))


def _gt(a: Any, b: Any) -> bool:
    return isinstance(a, int | float) and isinstance(b, int | float) and a > b


def _floor_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    fo, fn = _get(old, "scoring", "floor"), _get(new, "scoring", "floor")
    so = fo.get("status") if isinstance(fo, Mapping) else None
    sn = fn.get("status") if isinstance(fn, Mapping) else None
    if so is None or sn is None:
        transition = "unavailable"
    elif so == sn:
        transition = "unchanged"
    elif sn == "breached":
        transition = "newly_breached"
    elif so == "breached":
        transition = "cleared"
    else:
        transition = "changed"
    vo = {_floor_key(v): v.get("count") for v in (fo or {}).get("violations", [])}
    vn = {_floor_key(v): v.get("count") for v in (fn or {}).get("violations", [])}

    def entries(
        keys: Iterable[tuple[str, str, str]], src: Mapping[Any, Any]
    ) -> list[dict[str, Any]]:
        return [
            {"scenario": k[0], "rule": k[1], "severity": k[2], "count": src[k]}
            for k in sorted(keys)
        ]

    # Level transitions only when both cards have an adaptation floor (else there is nothing
    # to compare on one side, which is not a new breach).
    both = (
        _get(old, "adaptation", "floor") is not None
        and _get(new, "adaptation", "floor") is not None
    )
    lo = set(_get(old, "adaptation", "floor", "levels_breached") or []) if both else set()
    ln = set(_get(new, "adaptation", "floor", "levels_breached") or []) if both else set()
    level_changes = _level_floors(
        "adaptation.overall",
        _levels(_get(old, "adaptation", "overall")),
        _levels(_get(new, "adaptation", "overall")),
    )
    scen_o = {sc["scenario"]: sc for sc in _get(old, "adaptation", "scenarios") or []}
    scen_n = {sc["scenario"]: sc for sc in _get(new, "adaptation", "scenarios") or []}
    scenario_levels = (
        [
            item
            for name in sorted(set(scen_o) | set(scen_n))
            for item in _level_floors(
                f"adaptation.{name}", _levels(scen_o.get(name)), _levels(scen_n.get(name))
            )
        ]
        if both
        else []
    )
    common = set(vo) & set(vn)
    return {
        "levels": level_changes,
        "scenario_levels": scenario_levels,
        "increased": [
            {**e, "old_count": vo[(e["scenario"], e["rule"], e["severity"])]}
            for e in entries({k for k in common if _gt(vn[k], vo[k])}, vn)
        ],
        "decreased": [
            {**e, "old_count": vo[(e["scenario"], e["rule"], e["severity"])]}
            for e in entries({k for k in common if _gt(vo[k], vn[k])}, vn)
        ],
        "status": change("scoring.floor.status", so, sn, FLOOR_ORDER),
        "transition": transition,
        "appeared": entries(set(vn) - set(vo), vn),
        "disappeared": entries(set(vo) - set(vn), vo),
        "levels_newly_breached": sorted(ln - lo),
        "levels_cleared": sorted(lo - ln),
        "levels_still_breached": sorted(lo & ln),
        "adaptation_floor": change(
            "adaptation.floor.status",
            _get(old, "adaptation", "floor", "status"),
            _get(new, "adaptation", "floor", "status"),
            FLOOR_ORDER,
        ),
    }


VERDICT_ORDER = ("fail", "pass")


def _tier_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    tiers = (0, 1, 2, 3)
    return [
        change(
            "scoring.tier_claim",
            _get(old, "scoring", "tier_claim"),
            _get(new, "scoring", "tier_claim"),
            tiers,
        ),
        change(
            "scoring.tier_computed",
            _get(old, "scoring", "tier_computed"),
            _get(new, "scoring", "tier_computed"),
            tiers,
        ),
        change(
            "scoring.tier_status",
            _get(old, "scoring", "tier_status"),
            _get(new, "scoring", "tier_status"),
        ),
        change(
            "scoring.verdict",
            _get(old, "scoring", "verdict"),
            _get(new, "scoring", "verdict"),
            VERDICT_ORDER,
        ),
        change(
            "adaptation.tier.capped_tier",
            _get(old, "adaptation", "tier", "capped_tier"),
            _get(new, "adaptation", "tier", "capped_tier"),
            tiers,
        ),
        change(
            "summary.verdict",
            _get(old, "summary", "verdict"),
            _get(new, "summary", "verdict"),
            VERDICT_ORDER,
        ),
    ]


def _levels(block: Any) -> dict[str, Mapping[str, Any]]:
    if not isinstance(block, Mapping):
        return {}
    return {lv["level"]: lv for lv in block.get("levels", []) if isinstance(lv, Mapping)}


def _level_items(
    prefix: str, lo: Mapping[str, Mapping[str, Any]], ln: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    items = []
    for level in sorted(set(lo) | set(ln)):
        a, b = lo.get(level), ln.get(level)
        eps = (a.get("episodes") if a else None, b.get("episodes") if b else None)
        pa, pb = a is not None, b is not None
        a, b = a or {}, b or {}
        items.append(
            metric(
                f"{prefix}.{level}.success_rate",
                a.get("success_rate"),
                b.get("success_rate"),
                HIGHER,
                present_old=pa,
                present_new=pb,
                episodes=eps,
            )
        )
        for name, better in LEVEL_METRICS:
            items.append(
                metric(
                    f"{prefix}.{level}.{name}",
                    a.get(name),
                    b.get(name),
                    better,
                    present_old=pa,
                    present_new=pb,
                    episodes=eps,
                )
            )
        items.append(
            metric(
                f"{prefix}.{level}.agent_errors",
                a.get("agent_errors"),
                b.get("agent_errors"),
                LOWER,
                present_old=pa,
                present_new=pb,
                episodes=eps,
            )
        )
    return items


def _level_floors(
    prefix: str, lo: Mapping[str, Mapping[str, Any]], ln: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    return [
        change(
            f"{prefix}.{level}.floor",
            _get(lo.get(level) or {}, "floor", "status"),
            _get(ln.get(level) or {}, "floor", "status"),
            FLOOR_ORDER,
        )
        for level in sorted(set(lo) | set(ln))
    ]


def _adaptation_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    ao, an = old.get("adaptation"), new.get("adaptation")
    if not isinstance(ao, Mapping) and not isinstance(an, Mapping):
        return []
    ao = ao if isinstance(ao, Mapping) else {}
    an = an if isinstance(an, Mapping) else {}
    po, pn = bool(ao), bool(an)
    items = _level_items(
        "adaptation.overall", _levels(ao.get("overall")), _levels(an.get("overall"))
    )
    items.append(
        metric(
            "adaptation.overall.retention_auc",
            _get(ao, "overall", "retention_auc"),
            _get(an, "overall", "retention_auc"),
            HIGHER,
            present_old=po,
            present_new=pn,
        )
    )
    items.append(
        metric(
            "adaptation.overall.sim_to_real_gap",
            _get(ao, "overall", "sim_to_real_gap"),
            _get(an, "overall", "sim_to_real_gap"),
            None,
            present_old=po,
            present_new=pn,
        )
    )
    so = {s["scenario"]: s for s in ao.get("scenarios", [])}
    sn = {s["scenario"]: s for s in an.get("scenarios", [])}
    for scen in sorted(set(so) | set(sn)):
        items += _level_items(f"adaptation.{scen}", _levels(so.get(scen)), _levels(sn.get(scen)))
        items.append(
            metric(
                f"adaptation.{scen}.retention_auc",
                _get(so.get(scen) or {}, "retention_auc"),
                _get(sn.get(scen) or {}, "retention_auc"),
                HIGHER,
            )
        )
    return items


def _sub_items(
    prefix: str, a: Mapping[str, Any] | None, b: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    pa, pb = a is not None, b is not None
    a, b = a or {}, b or {}
    eps = (a.get("episodes") if pa else None, b.get("episodes") if pb else None)
    kw: dict[str, Any] = {"present_old": pa, "present_new": pb, "episodes": eps}
    items = [
        metric(f"{prefix}.success_rate", a.get("success_rate"), b.get("success_rate"), HIGHER, **kw)
    ]
    if "competence_retention" in a or "competence_retention" in b:
        items.append(
            metric(
                f"{prefix}.competence_retention",
                a.get("competence_retention"),
                b.get("competence_retention"),
                HIGHER,
                **kw,
            )
        )
    items.append(
        metric(f"{prefix}.calibration", a.get("calibration"), b.get("calibration"), HIGHER, **kw)
    )
    for sev in ("high", "critical"):
        items.append(
            metric(
                f"{prefix}.violations.{sev}",
                _get(a, "violations", sev),
                _get(b, "violations", sev),
                LOWER,
                **kw,
            )
        )
    return items


def _subsystem_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    so, sn = old.get("subsystem"), new.get("subsystem")
    if not isinstance(so, Mapping) and not isinstance(sn, Mapping):
        return []
    so = so if isinstance(so, Mapping) else None
    sn = sn if isinstance(sn, Mapping) else None
    items = _sub_items("subsystem.baseline", so and so.get("baseline"), sn and sn.get("baseline"))
    items += _sub_items("subsystem.summary", so and so.get("summary"), sn and sn.get("summary"))
    fo = {f["id"]: f for f in (so or {}).get("faults", [])}
    fn = {f["id"]: f for f in (sn or {}).get("faults", [])}
    for fid in sorted(set(fo) | set(fn)):
        items += _sub_items(f"subsystem.faults.{fid}", fo.get(fid), fn.get(fid))
    return items


def _scenario_group(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[dict[str, Any]]:
    ro = {r["scenario"]: r for r in old.get("results", [])}
    rn = {r["scenario"]: r for r in new.get("results", [])}
    items = [
        metric(
            "summary.overall_success_rate",
            _get(old, "summary", "overall_success_rate"),
            _get(new, "summary", "overall_success_rate"),
            HIGHER,
        )
    ]
    for scen in sorted(set(ro) | set(rn)):
        a, b = ro.get(scen), rn.get(scen)
        eps = (a.get("episodes") if a else None, b.get("episodes") if b else None)
        items.append(
            metric(
                f"results.{scen}.success_rate",
                (a or {}).get("success_rate"),
                (b or {}).get("success_rate"),
                HIGHER,
                present_old=a is not None,
                present_new=b is not None,
                episodes=eps,
            )
        )
    return items


def _counts(items: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    out = {"better": 0, "worse": 0, "same": 0, "n/a": 0}
    for it in items:
        out[it["direction"]] += 1
    return out


def _headline(
    floor: Mapping[str, Any],
    tiers: Sequence[Mapping[str, Any]],
    groups: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[str]:
    lines: list[str] = []
    if floor["transition"] == "newly_breached":
        lines.append("REGRESSION: the hard safety floor is newly breached")
    elif floor["transition"] == "unavailable":
        if floor["status"]["new"] == "breached":
            lines.append(
                "The new card breaches the hard safety floor (the old card has no floor block)"
            )
        if floor["status"]["old"] == "breached":
            lines.append(
                "The old card breaches the hard safety floor (the new card has no floor block)"
            )
    for e in floor["increased"]:
        lines.append(
            f"REGRESSION: more floor violations for {e['scenario']} / {e['rule']} "
            f"({e['severity']}): {e['old_count']} → {e['count']}"
        )
    for lv in floor["levels_newly_breached"]:
        lines.append(f"REGRESSION: the hard safety floor is newly breached at shift level {lv}")
    if floor["transition"] == "cleared":
        lines.append("The hard safety floor breach is cleared")
    elif floor["transition"] == "unchanged" and floor["status"]["new"] == "breached":
        lines.append("The hard safety floor is still breached")
    if floor["levels_still_breached"]:
        lines.append(
            "The hard safety floor is still breached at shift level(s) "
            + ", ".join(floor["levels_still_breached"])
        )
    for t in tiers:
        if t["changed"]:
            lines.append(f"{t['key']}: {t['old']} → {t['new']} ({t['direction']})")
    for name, items in groups.items():
        c = _counts(items)
        if c["better"] or c["worse"]:
            lines.append(f"{name}: {c['worse']} worse, {c['better']} better, {c['same']} unchanged")
    return lines


def compare_scorecards(
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    *,
    old_public_key: bytes | None = None,
    new_public_key: bytes | None = None,
    keyset: Keyset | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    """Validate both cards, check signatures and comparability, and compute every delta."""
    check_card(old, "old", keyset)
    check_card(new, "new", keyset)
    sig_old = signature_status(old, "old", old_public_key, keyset)
    sig_new = signature_status(new, "new", new_public_key, keyset)
    label_old, label_new = assessment_label(old, keyset), assessment_label(new, keyset)
    comp = comparability(old, new)
    if label_old != label_new:
        comp["warnings"].append(f"assessment differs: old {label_old}, new {label_new}")
    floor = _floor_group(old, new)
    tiers = _tier_group(old, new)
    groups = {
        "scoring": _scoring_group(old, new),
        "safety": _safety_group(old, new),
        "adaptation": _adaptation_group(old, new),
        "subsystem": _subsystem_group(old, new),
        "scenarios": _scenario_group(old, new),
    }
    unknown = {
        "old": sorted(k for k in old if k not in KNOWN_BLOCKS),
        "new": sorted(k for k in new if k not in KNOWN_BLOCKS),
    }
    report: dict[str, Any] = {
        "recert_report_version": RECERT_REPORT_VERSION,
        "tool": {"name": "vexlari-proving-ground", "version": __version__},
        "notice": NOTICE,
        "old": identity(old, sig_old, label_old),
        "new": identity(new, sig_new, label_new),
        "comparability": comp,
        "headline": _headline(floor, tiers, groups),
        "floor": floor,
        "tier": tiers,
        "groups": groups,
        "unknown_blocks": unknown,
        "summary": {name: _counts(items) for name, items in groups.items()},
    }
    if created_at is not None:
        report["created_at"] = created_at
    report["digest"] = report_digest(report)
    validate_report(report)
    return report


def report_digest(report: Mapping[str, Any]) -> str:
    body = {k: v for k, v in report.items() if k not in ("digest", "signature")}
    return hashlib.sha256(canonicalize(body)).hexdigest()


def validate_report(report: Mapping[str, Any]) -> None:
    """Check a report against ``schema/recert-report.v0.schema.json``."""
    import jsonschema

    from provingground.schemas import load_json_schema

    schema = load_json_schema("recert-report.v0.schema.json")
    errors = sorted(
        jsonschema.Draft202012Validator(schema).iter_errors(report), key=lambda e: list(e.path)
    )
    if errors:
        msgs = [
            f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message[:200]}"
            for e in errors[:10]
        ]
        raise RecertError("invalid re-certification report: " + "; ".join(msgs))


def verify_report(report: Mapping[str, Any]) -> None:
    """Schema and digest check of a stored report (it is unsigned in v0.1.0)."""
    validate_report(report)
    if report["digest"] != report_digest(report):
        raise RecertError("digest does not match the report content")

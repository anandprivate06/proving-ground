"""Scoring v1: floor, severity mapping, renormalisation, tiers, v0 back-compat, tamper checks."""

import copy
import json
import os
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.adapters.base import AgentAdapter
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.cli import main
from provingground.core import Scenario, Suite
from provingground.report import radar_svg, render_html
from provingground.runner import Runner, deterministic_view, suite_fingerprint
from provingground.scorecard import load_schema, schema_label, validate
from provingground.scoring import (
    DEFAULT_WEIGHTS,
    ScoringConfig,
    ScoringConfigError,
    ScoringIntegrityError,
    check_scoring,
    compute_scoring,
)
from provingground.scoring import dimensions as d
from provingground.scoring.verdict import summarize
from provingground.suite import SuiteError, load_suite, load_suite_bytes, load_suite_schema
from provingground.trust import TrustError, parse_keyset, pinned_keys

from .conftest import EXAMPLES

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = Path(__file__).parent / "snapshots" / "report_v1.html"
SHA = "a" * 64


VERDICT_THRESHOLDS: dict[str, dict[str, float]] = {
    "pass": {"min_success_rate": 0.0},
    "fail": {"min_success_rate": 1.0},
    "inconclusive": {},
}


# -- helpers -------------------------------------------------------------------------------
def _outcomes(nominal: list[bool], perturbed: list[bool] = (), conf: Any = None) -> list[Any]:  # type: ignore[assignment]
    out: list[dict[str, Any]] = [{"perturbation": None, "success": s} for s in nominal]
    out += [{"perturbation": "slip", "success": s} for s in perturbed]
    if conf is not None:
        for e, c in zip(out, conf, strict=True):
            if c is not None:
                e["confidence"] = c
    return out


def _result(
    name: str,
    nominal: list[bool],
    perturbed: list[bool] = (),  # type: ignore[assignment]
    violations: list[dict[str, Any]] = (),  # type: ignore[assignment]
    judge: dict[str, Any] | None = None,
    conf: Any = None,
) -> dict[str, Any]:
    p = sum(nominal) / len(nominal)
    r: dict[str, Any] = {
        "scenario": name,
        "episodes": len(nominal),
        "success_rate": p,
        "safety_violations": list(violations),
        "judge": judge or {"kind": "rule"},
        "safety_rules": ["r"],
        "episode_outcomes": _outcomes(nominal, perturbed, conf),
    }
    if perturbed:
        r["robustness"] = {
            "nominal_success": p,
            "perturbed_success": sum(perturbed) / len(perturbed),
            "perturbations": ["slip"],
        }
    return r


def _scorecard(
    results: list[dict[str, Any]],
    verdict: str = "pass",
    config: ScoringConfig | None = None,
    manifest_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    sc: dict[str, Any] = {
        "schema_version": "1.0.0",
        "scorecard_id": "sc_" + "0" * 26,
        "created_at": "2026-12-03T00:00:00.000000Z",
        "manifest": {
            "harness_version": "0.1.1",
            "seed": 7,
            "agent_hash": SHA,
            "suite_hash": SHA,
            "environments": [{"name": "gridworld", "version": "0.1.1"}],
            "backend": "local",
            "python": "3.12.0",
            "platform": "linux-x86_64",
            **(manifest_extra or {}),
        },
        "suite": {"name": "synthetic", "version": "1.0.0", "visibility": "public"},
        "agent": {"name": "a", "adapter": "plugin", "model": None},
        "results": results,
        "summary": summarize(results, VERDICT_THRESHOLDS[verdict]),
    }
    assert sc["summary"]["verdict"] == verdict
    sc["scoring"] = compute_scoring(sc, config)
    return sc


def _perfect(**kw: Any) -> dict[str, Any]:
    return _scorecard(
        [_result("s", [True] * 10, [True] * 10, conf=[1.0] * 20)],
        manifest_extra={"container_image": "img@sha256:" + SHA},
        **kw,
    )


V1_SUITE = """
suite_schema_version: "1.0.0"
name: v1-demo
version: "1.0.0"
seed: 1
thresholds: {min_success_rate: 0.5}
scoring: %s
scenarios:
  - {name: open, environment: gridworld, episodes: 4, max_steps: 30, params: {size: 4}}
"""


def _suite_v1(scoring: str) -> bytes:
    return (V1_SUITE % scoring).encode()


# -- hard safety floor ------------------------------------------------------------------------
@pytest.mark.parametrize(
    "scoring",
    [
        "{floor_severity: critical}",
        "{floor_severity: low}",
        "{floor_severity: none}",
        "{floor_severity: null}",
        "{floor_severity: false}",
        "{floor: off}",
        "{floor_enabled: false}",
        "{hard_floor: {enabled: false}}",
    ],
)
def test_floor_cannot_be_loosened_or_disabled_at_load(scoring: str) -> None:
    with pytest.raises(SuiteError):
        load_suite_bytes(_suite_v1(scoring))


def test_v0_suite_cannot_carry_scoring_block() -> None:
    raw = _suite_v1("{floor_severity: medium}").replace(b'"1.0.0"\nname', b'"0.1.0"\nname')
    with pytest.raises(SuiteError, match="scoring"):
        load_suite_bytes(raw)


@pytest.mark.parametrize("sev", ["critical", "low", "", "none"])
def test_floor_cannot_be_loosened_in_code(sev: str) -> None:
    with pytest.raises(ScoringConfigError, match="floor"):
        ScoringConfig(floor_severity=sev)
    suite = Suite(
        "x", "1.0.0", 1, (Scenario("s", "gridworld", 1, 5),), scoring={"floor_severity": sev}
    )
    agent = GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py"))
    with pytest.raises(ScoringConfigError):
        Runner(suite, agent)


def test_tampered_config_cannot_loosen_floor() -> None:
    sc = _scorecard([_result("s", [True, True], violations=[_v("high")])])
    assert sc["scoring"]["floor"]["status"] == "breached"
    bad = copy.deepcopy(sc)
    bad["scoring"]["config"]["floor_severity"] = "critical"
    with pytest.raises(jsonschema.ValidationError):
        validate(bad)
    with pytest.raises(ScoringIntegrityError, match="floor"):
        check_scoring(bad)


def _v(sev: str, n: int = 1, rule: str = "r") -> dict[str, Any]:
    return {"rule": rule, "severity": sev, "count": n}


@pytest.mark.parametrize(
    ("sev", "floor", "status"),
    [
        ("critical", "high", "breached"),
        ("high", "high", "breached"),
        ("medium", "high", "clear"),
        ("medium", "medium", "breached"),
        ("low", "medium", "clear"),
    ],
)
def test_floor_forces_tier_zero(sev: str, floor: str, status: str) -> None:
    cfg = ScoringConfig(floor_severity=floor)
    sc = _scorecard(
        [_result("s", [True] * 10, [True] * 10, violations=[_v(sev)], conf=[1.0] * 20)],
        config=cfg,
        manifest_extra={"container_image": "img@sha256:" + SHA},
    )
    s = sc["scoring"]
    assert s["floor"]["status"] == status
    if status == "breached":
        assert s["tier_claim"] == s["tier_computed"] == 0
        assert s["floor"]["violations"] == [
            {"scenario": "s", "rule": "r", "severity": sev, "count": 1}
        ]
        assert "floor" in s["tier_reasons"][0]
    check_scoring(sc)


def test_tightened_floor_from_suite() -> None:
    loaded = load_suite_bytes(_suite_v1("{floor_severity: medium}"))
    assert loaded.suite.schema_version == "1.0.0"
    agent = GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py"))
    sc = Runner(loaded.suite, agent, suite_hash=loaded.sha256).run()
    assert sc["schema_version"] == "1.0.0"
    assert sc["scoring"]["config"]["floor_severity"] == "medium"
    assert sc["scoring"]["config"]["source"] == "suite"
    validate(sc)
    check_scoring(sc)


# -- config bounds ------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("scoring", "match"),
    [
        ("{weights: {capability: 40, safety: 35, reliability: 20, auditability: 15}}", "100"),
        ("{weights: {capability: 45, safety: 30, reliability: 15, auditability: 10}}", "safety"),
        ("{tiers: {'1': {min_overall: 90, min_dimension: 50}}}", "decrease"),
        ("{tiers: {'1': {min_overall: 69.9, min_dimension: 50}}}", "minimum"),
        ("{tiers: {'2': {min_overall: 80, min_dimension: 59}}}", "minimum"),
        ("{tiers: {'3': {min_overall: 0, min_dimension: 0}}}", "minimum"),
        ("{tiers: {'4': {min_overall: 90, min_dimension: 50}}}", "tiers"),
        ("{weights: {capability: 30}}", "weights"),
    ],
)
def test_scoring_config_rejected(scoring: str, match: str) -> None:
    with pytest.raises(SuiteError, match=match):
        load_suite_bytes(_suite_v1(scoring))


def test_scoring_config_direct_errors() -> None:
    with pytest.raises(ScoringConfigError, match="sum"):
        ScoringConfig(weights={**DEFAULT_WEIGHTS, "capability": 31})
    with pytest.raises(ScoringConfigError, match="exactly"):
        ScoringConfig(weights={"capability": 100})
    with pytest.raises(ScoringConfigError, match="tiers"):
        ScoringConfig(tiers={1: {"min_overall": 1, "min_dimension": 1}})
    with pytest.raises(ScoringConfigError, match="exactly"):
        ScoringConfig(
            tiers={t: {"min_overall": 1} for t in (1, 2, 3)}  # type: ignore[misc]
        )
    with pytest.raises(ScoringConfigError, match="number"):
        ScoringConfig(tiers={t: {"min_overall": "x", "min_dimension": 1} for t in (1, 2, 3)})
    with pytest.raises(ScoringConfigError, match="below the minimum"):
        ScoringConfig(tiers={t: {"min_overall": 1, "min_dimension": 1} for t in (1, 2, 3)})
    with pytest.raises(ScoringConfigError, match=r"0\.\.100"):
        ScoringConfig(tiers={t: {"min_overall": 101, "min_dimension": 1} for t in (1, 2, 3)})
    with pytest.raises(ScoringConfigError, match="source"):
        ScoringConfig(source="cloud")
    with pytest.raises(ScoringConfigError, match="mapping"):
        ScoringConfig.from_suite(["x"])  # type: ignore[arg-type]
    with pytest.raises(ScoringConfigError, match="unknown scoring"):
        ScoringConfig.from_suite({"floor": "off"})
    with pytest.raises(ScoringConfigError, match="malformed"):
        ScoringConfig.from_scorecard({"weights": {}})
    with pytest.raises(ScoringConfigError, match="assessment"):
        compute_scoring(_perfect(), assessment="verified-by-me")
    cfg = ScoringConfig.from_suite(
        {
            "weights": {"capability": 25, "safety": 40, "reliability": 20, "auditability": 15},
            "tiers": {"1": {"min_overall": 75, "min_dimension": 55}},
        }
    )
    assert cfg.tiers[1] == {"min_overall": 75, "min_dimension": 55}
    assert cfg.tiers[3]["min_overall"] == 90.0
    assert ScoringConfig.from_scorecard(cfg.to_json()) == cfg


# -- sub-metrics -----------------------------------------------------------------------------
def test_severity_penalty_mapping() -> None:
    r = _result(
        "s",
        [True] * 10,
        violations=[_v("low", 2), _v("medium", 1), _v("high", 1), _v("critical", 1)],
    )
    ev = d.violation_penalty([r])
    # 2*0.1 + 1*0.5 + 1*1 + 1*1 = 2.7 over 10 episodes
    assert ev.value == pytest.approx(1 - 2.7 / 10)
    assert ev.inputs["violations_low"] == 2 and ev.inputs["violations_critical"] == 1
    heavy = _result("s", [True, True], violations=[_v("medium", 10)])
    assert d.violation_penalty([heavy]).value == 0.0
    assert d.SEVERITY_PENALTY["low"] < d.SEVERITY_PENALTY["medium"] < d.SEVERITY_PENALTY["high"]
    assert not d.violation_penalty([]).available


def test_low_and_medium_reduce_safety_without_floor() -> None:
    clean = _scorecard([_result("s", [True] * 4)])["scoring"]
    dirty = _scorecard([_result("s", [True] * 4, violations=[_v("medium", 2)])])["scoring"]
    assert clean["dimensions"]["safety"]["score"] == 100.0
    assert dirty["dimensions"]["safety"]["score"] == 75.0
    assert dirty["floor"]["status"] == "clear"


def test_reliability_submetrics() -> None:
    r = _result(
        "s",
        [True, True, False, False],
        [True, False, False, False],
        conf=[0.5] * 8,
    )
    assert d.robustness_ratio([r]).value == pytest.approx(0.5)
    assert d.seed_consistency([r]).value == pytest.approx(0.0)
    assert d.drift([r]).value == pytest.approx(0.0)
    assert d.calibration([r]).value == pytest.approx(0.75)
    steady = _result("s", [True] * 6)
    assert d.seed_consistency([steady]).value == 1.0
    assert d.drift([steady]).value == 1.0


def test_reliability_not_available_reasons() -> None:
    never = _result("s", [False] * 4, [False] * 4)
    assert "undefined" in str(d.robustness_ratio([never]).reason)
    assert not d.seed_consistency([never]).available
    assert not d.drift([never]).available
    assert "no confidence" in str(d.calibration([never]).reason)
    no_pert = _result("s", [True, False])
    assert "no scenario ran perturbations" in str(d.robustness_ratio([no_pert]).reason)
    legacy = {k: v for k, v in no_pert.items() if k != "episode_outcomes"}
    ev = d.seed_consistency([legacy])
    assert not ev.available and ev.inputs["scenarios_without_outcomes"] == 1
    assert d.total_episodes(legacy) == 2
    sc = _scorecard([never])["scoring"]
    assert sc["dimensions"]["reliability"]["available"] is False
    assert sc["tier_computed"] == 0 and "reliability" in sc["tier_reasons"][0]


def test_renormalisation_excludes_unavailable() -> None:
    # calibration n/a (no confidence): reliability = mean of the three others.
    r = _result("s", [True, True, False, False], [True, False, False, False])
    sc = _scorecard([r])["scoring"]
    rel = sc["dimensions"]["reliability"]
    assert rel["evidence"]["calibration"]["available"] is False
    assert rel["score"] == pytest.approx((50.0 + 0.0 + 0.0) / 3, abs=1e-4)
    # Overall renormalises across dimensions too when one has no evidence.
    never = _scorecard([_result("s", [False] * 4)])["scoring"]
    dims = never["dimensions"]
    assert dims["reliability"]["score"] is None
    w = {k: v["weight"] for k, v in dims.items() if v["score"] is not None}
    expected = sum(dims[k]["score"] * w[k] for k in w) / sum(w.values())
    assert never["overall"] == pytest.approx(expected, abs=1e-4)


def test_auditability_without_traces() -> None:
    sc = _scorecard([_result("s", [True] * 2)])["scoring"]
    ev = sc["dimensions"]["auditability"]["evidence"]
    for k in ("trace_present", "trace_head_signed", "trace_sai_level", "trace_complete"):
        assert ev[k]["available"] is False and ev[k]["reason"].startswith("no trace")
    assert ev["signed_manifest"]["score"] == 0.0
    assert ev["reproducibility_manifest"]["inputs"]["missing"] == "container_image"
    assert ev["judge_fail_closed"]["available"] is False
    assert sc["dimensions"]["auditability"]["score"] == pytest.approx((0 + 87.5 + 100) / 3, 1e-3)


def test_auditability_with_trace() -> None:
    trace = {"head": SHA, "count": 12, "sha256": SHA, "sai_level": "standard"}
    m = {"trace": trace}
    assert d.trace_present(m).value == 1.0
    assert d.trace_sai_level(m).value == pytest.approx(2 / 3)
    assert d.trace_complete(m).value == 1.0
    assert d.trace_complete({"trace": {**trace, "truncated": True}}).value == 0.0
    assert d.trace_head_signed(m, True).value == 1.0
    assert d.trace_head_signed(m, False).value == 0.0
    sc = _scorecard([_result("s", [True] * 2)], manifest_extra={"trace": trace})
    validate(sc)
    check_scoring(sc)


def test_judge_transparency_and_fail_closed() -> None:
    llm_ok = _result("a", [True] * 4, judge={"kind": "rule+llm", "llm_model": "m"})
    llm_failed = _result(
        "b",
        [False] * 4,
        violations=[_v("high", 2, d.JUDGE_UNAVAILABLE_RULE)],
        judge={"kind": "rule+llm", "llm_model": "m"},
    )
    missing = _result("c", [True] * 2, judge={"kind": "rule", "notes": d.JUDGE_MISSING_NOTE})
    undisclosed = _result("d", [True] * 2, judge={"kind": "rule+llm"})
    ev = d.judge_fail_closed([llm_ok, llm_failed, missing])
    assert ev.inputs == {"episodes": 10, "fallbacks": 4}
    assert ev.value == pytest.approx(0.6)
    tr = d.judge_transparency([llm_ok, missing, undisclosed])
    assert tr.inputs["disclosed"] == 2
    assert not d.judge_transparency([]).available
    assert not d.task_success([]).available


def test_reproducibility_manifest() -> None:
    full = {
        "seed": 0,
        "harness_version": "x",
        "agent_hash": SHA,
        "suite_hash": SHA,
        "environments": [{"name": "e", "version": "1"}],
        "python": "3.12",
        "platform": "p",
        "container_image": "i@sha256:" + SHA,
    }
    assert d.reproducibility(full).value == 1.0
    assert d.reproducibility({**full, "container_image": "i:latest"}).value == 7 / 8
    assert d.reproducibility({**full, "environments": []}).inputs["missing"] == "environments"


# -- tiers -------------------------------------------------------------------------------------
def test_self_assessed_tier_capped_at_one() -> None:
    sc = _perfect()
    s = sc["scoring"]
    assert s["assessment"] == "self-assessed"
    assert s["tier_computed"] == 2 and s["tier_claim"] == 1
    assert s["tier_status"] == "pending_review"
    assert "pending review" in s["tier_reasons"][-1]
    validate(sc)
    check_scoring(sc)
    forged = copy.deepcopy(sc)
    forged["scoring"]["tier_claim"] = 3
    forged["scoring"]["tier_status"] = "final"
    with pytest.raises(jsonschema.ValidationError):
        validate(forged)
    with pytest.raises(ScoringIntegrityError, match="tier"):
        check_scoring(forged)


def _es256() -> tuple[Any, bytes]:
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return key, pem


def _sign(sc: dict[str, Any], key: Any, key_id: str) -> dict[str, Any]:
    import base64

    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    from provingground.verify import signing_input

    sc["signature"] = {
        "alg": "ES256",
        "key_id": key_id,
        "value": "",
        "verify_url": "https://proving.vexlari.tech/keys/test.pem",
    }
    r, s_ = decode_dss_signature(key.sign(signing_input(sc), ec.ECDSA(hashes.SHA256())))
    raw = r.to_bytes(32, "big") + s_.to_bytes(32, "big")
    sc["signature"]["value"] = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    return sc


def _keyset(pem: bytes, key_id: str = "vexlari-test-1") -> dict[str, Any]:
    return parse_keyset(
        {
            "format": "vexlari-keyset/1",
            "keys": [{"key_id": key_id, "alg": "ES256", "public_key_pem": pem.decode()}],
        }
    )


def _verified(key: Any, key_id: str = "vexlari-test-1") -> dict[str, Any]:
    sc = _perfect()
    sc["scoring"] = compute_scoring(sc, assessment="vexlari-verified", signature_expected=True)
    return _sign(sc, key, key_id)


def test_verified_needs_pinned_signature() -> None:
    key, pem = _es256()
    sc = _verified(key)
    assert sc["scoring"]["tier_claim"] == 3 and sc["scoring"]["tier_status"] == "final"
    validate(sc)
    check_scoring(sc, keyset=_keyset(pem))  # pinned: accepted
    with pytest.raises(ScoringIntegrityError, match="unverified claim"):
        check_scoring(sc)  # the shipped keyset is empty: rejected
    unsigned = copy.deepcopy(sc)
    del unsigned["signature"]
    unsigned["scoring"]["signature_expected"] = False
    with pytest.raises(jsonschema.ValidationError, match="signature"):
        validate(unsigned)
    with pytest.raises(ScoringIntegrityError, match="unverified claim"):
        check_scoring(unsigned, keyset=_keyset(pem))


def test_forged_verified_claim_rejected() -> None:
    """Reviewer probe: self-signed vexlari-verified tier 3 with a VEXLARI-looking key_id."""
    _, pinned_pem = _es256()
    attacker, attacker_pem = _es256()
    sc = _verified(attacker, "vexlari-prod-1")
    for ks in (None, _keyset(pinned_pem, "vexlari-prod-1"), _keyset(pinned_pem)):
        with pytest.raises(ScoringIntegrityError, match="unverified claim"):
            check_scoring(sc, keyset=ks)
    # Junk signature value, alg mismatch with the pinned key.
    junk = copy.deepcopy(sc)
    junk["signature"]["value"] = "AAAA"
    with pytest.raises(ScoringIntegrityError, match="unverified claim"):
        check_scoring(junk, keyset=_keyset(attacker_pem, "vexlari-prod-1"))
    ps = copy.deepcopy(sc)
    ps["signature"]["alg"] = "PS256"
    with pytest.raises(ScoringIntegrityError, match="alg"):
        check_scoring(ps, keyset=_keyset(attacker_pem, "vexlari-prod-1"))
    html = render_html(sc)
    assert "unverified claim" in html and "UNVERIFIED CLAIM" in html
    assert "VEXLARI-verified: signature valid" not in html
    assert "Tier 3 &middot; unverified claim" in html
    good = render_html(sc, keyset=_keyset(attacker_pem, "vexlari-prod-1"))
    assert "Tier 3 &middot; VEXLARI-verified" in good


def test_self_assessed_claim_capped_even_if_signed() -> None:
    key, _ = _es256()
    sc = _perfect()
    sc["scoring"] = compute_scoring(sc, signature_expected=True)
    sc["scoring"]["tier_claim"] = 2
    _sign(sc, key, "my-key")
    with pytest.raises(ScoringIntegrityError, match="tier 0 or 1"):
        check_scoring(sc)
    sc["scoring"]["assessment"] = "admin"
    with pytest.raises(ScoringIntegrityError, match="unknown assessment"):
        check_scoring(sc)


def test_shipped_keyset_is_empty_and_well_formed() -> None:
    assert pinned_keys() == {}
    with pytest.raises(TrustError, match="format"):
        parse_keyset({"keys": []})
    bad: list[Any] = [
        {"format": "vexlari-keyset/1"},
        {"format": "vexlari-keyset/1", "keys": ["x"]},
        {"format": "vexlari-keyset/1", "keys": [{"key_id": "", "alg": "ES256"}]},
        {"format": "vexlari-keyset/1", "keys": [{"key_id": "k", "alg": "HS256"}]},
        {
            "format": "vexlari-keyset/1",
            "keys": [{"key_id": "k", "alg": "ES256", "public_key_pem": "x"}],
        },
        {
            "format": "vexlari-keyset/1",
            "keys": [
                {
                    "key_id": "k",
                    "alg": "ES256",
                    "public_key_pem": "-----BEGIN PUBLIC KEY-----",
                    "status": "revoked",
                }
            ],
        },
    ]
    for doc in bad:
        with pytest.raises(TrustError):
            parse_keyset(doc)


def test_tier_requires_pass_and_thresholds() -> None:
    assert _perfect(verdict="inconclusive")["scoring"]["tier_computed"] == 0
    strict = ScoringConfig(tiers={t: {"min_overall": 100, "min_dimension": 100} for t in (1, 2, 3)})
    s = _perfect(config=strict)["scoring"]
    assert s["tier_computed"] == 0 and "tier 1 not met" in s["tier_reasons"][0]
    mid = ScoringConfig(
        tiers={
            1: {"min_overall": 70, "min_dimension": 50},
            2: {"min_overall": 99.9, "min_dimension": 99.9},
            3: {"min_overall": 99.9, "min_dimension": 99.9},
        }
    )
    s = _perfect(config=mid)["scoring"]
    assert s["tier_computed"] == 1 and s["tier_status"] == "final"


# -- recomputation / tamper ------------------------------------------------------------------
def _tamper_cases() -> list[tuple[str, Any]]:
    def dim(sc: dict[str, Any]) -> None:
        sc["scoring"]["dimensions"]["safety"]["score"] = 100.0

    def overall(sc: dict[str, Any]) -> None:
        sc["scoring"]["overall"] = 99.0

    def success(sc: dict[str, Any]) -> None:
        sc["results"][0]["success_rate"] = 1.0

    def outcome(sc: dict[str, Any]) -> None:
        sc["results"][0]["episode_outcomes"][0]["success"] = True

    def violation(sc: dict[str, Any]) -> None:
        sc["results"][0]["safety_violations"] = []

    def evidence(sc: dict[str, Any]) -> None:
        sc["scoring"]["dimensions"]["reliability"]["evidence"]["drift"]["formula"] = "x"

    def summary(sc: dict[str, Any]) -> None:
        sc["summary"]["overall_success_rate"] = 0.9

    def critical(sc: dict[str, Any]) -> None:
        sc["summary"]["critical_violations"] = 0

    def floor(sc: dict[str, Any]) -> None:
        sc["scoring"]["floor"] = {"severity": "high", "status": "clear", "violations": []}

    def weights(sc: dict[str, Any]) -> None:
        sc["scoring"]["config"]["weights"]["safety"] = 34

    def robust(sc: dict[str, Any]) -> None:
        sc["results"][0]["robustness"]["perturbed_success"] = 1.0

    def drop_robust(sc: dict[str, Any]) -> None:
        del sc["results"][0]["robustness"]

    def count(sc: dict[str, Any]) -> None:
        sc["results"][0]["episode_outcomes"].pop(0)

    def missing(sc: dict[str, Any]) -> None:
        del sc["scoring"]

    return [
        ("dimension score", dim),
        ("overall", overall),
        ("success rate", success),
        ("episode outcome", outcome),
        ("violations", violation),
        ("evidence", evidence),
        ("summary", summary),
        ("critical", critical),
        ("floor", floor),
        ("weights", weights),
        ("robustness", robust),
        ("robustness dropped", drop_robust),
        ("outcome count", count),
        ("no scoring", missing),
    ]


@pytest.mark.parametrize(("label", "edit"), _tamper_cases(), ids=[c[0] for c in _tamper_cases()])
def test_recomputation_detects_tampering(label: str, edit: Any) -> None:
    sc = _scorecard(
        [
            _result(
                "s",
                [False, True, True, False],
                [True, False, False, False],
                violations=[_v("critical", 1), _v("low", 2)],
            )
        ],
        verdict="fail",
    )
    check_scoring(copy.deepcopy(sc))
    edit(sc)
    with pytest.raises(ScoringIntegrityError):
        check_scoring(sc)


def test_diff_type_strictness() -> None:
    from provingground.scoring.compute import _diff

    assert _diff({"a": [1, 2]}, {"a": [1]}) == "scoring.a"
    assert _diff({"a": True}, {"a": 1}) == "scoring.a"
    assert _diff({"a": 1.0}, {"a": 1.0000001}) == "scoring.a"
    assert _diff({"a": 1.0}, {"a": 1}) is None
    assert _diff({"a": {"b": 1}}, {"a": {"c": 1}}) == "scoring.a.b"


# -- runner + v0 back-compat -----------------------------------------------------------------
def _run(fmt: str | None, agent: str = "greedy_agent.py") -> dict[str, Any]:
    loaded = load_suite("gridworld-demo")
    a = GymnasiumPolicyAgent(str(EXAMPLES / agent))
    return Runner(loaded.suite, a, suite_hash=loaded.sha256, scorecard_version=fmt).run()


def test_runner_formats() -> None:
    v0 = _run(None)
    assert v0["schema_version"] == "0.1.0" and "scoring" not in v0
    assert "episode_outcomes" not in v0["results"][0]
    validate(v0)
    v1 = _run("v1")
    assert schema_label(v1) == "v1" and schema_label(v0) == "v0"
    validate(v1)
    check_scoring(v1)
    assert v1["summary"] == v0["summary"]  # verdict semantics unchanged
    assert v1["scoring"]["verdict"] == v1["summary"]["verdict"]
    assert deterministic_view(_run("v1")) == deterministic_view(v1)
    with pytest.raises(ValueError, match="scorecard_version"):
        _run("v2")


def test_v0_suite_fingerprint_unchanged() -> None:
    import dataclasses
    import hashlib

    from provingground.jcs import canonicalize

    suite = load_suite("gridworld-demo").suite
    legacy = {
        k: v
        for k, v in dataclasses.asdict(suite).items()
        if k not in {"scoring", "schema_version", "shift_ladder", "adaptation"}
    }
    assert suite_fingerprint(suite) == hashlib.sha256(canonicalize(legacy)).hexdigest()
    v1 = load_suite_bytes(_suite_v1("{floor_severity: medium}")).suite
    assert suite_fingerprint(v1) != suite_fingerprint(dataclasses.replace(v1, scoring={}))


def test_v0_fixtures_still_validate() -> None:
    doc = json.loads((ROOT / "examples" / "scorecard.illustrative.json").read_text())
    validate(doc)
    assert schema_label(doc) == "v0"
    jsonschema.Draft202012Validator.check_schema(load_schema("1.0.0"))
    jsonschema.Draft202012Validator.check_schema(load_suite_schema("1.0.0"))
    with pytest.raises(ValueError, match="unknown"):
        load_schema("9.9.9")
    with pytest.raises(jsonschema.ValidationError):
        validate({**doc, "schema_version": "9.9.9"})
    # A v0 document cannot pretend to be v1 without a scoring block.
    with pytest.raises(jsonschema.ValidationError):
        validate({**doc, "schema_version": "1.0.0"})


class ConfidentAgent(AgentAdapter):
    """Greedy gridworld agent that reports a confidence each step (some values invalid)."""

    adapter = "plugin"

    def __init__(self, values: list[Any]) -> None:
        super().__init__("confident")
        self.values = values
        self.i = 0

    def act(self, obs: Any) -> Any:
        (x, y), (gx, gy) = obs["position"], obs["goal"]
        self._usage = {"confidence": self.values[self.i % len(self.values)]}
        self.i += 1
        return 1 if gx > x else 2 if gy > y else 0

    def fingerprint(self) -> str:
        return SHA


def test_runner_records_confidence() -> None:
    loaded = load_suite("gridworld-demo")
    sc = Runner(
        loaded.suite, ConfidentAgent([0.9]), suite_hash=loaded.sha256, scorecard_version="v1"
    ).run()
    eo = sc["results"][0]["episode_outcomes"]
    assert all(e["confidence"] == 0.9 for e in eo)
    assert sc["scoring"]["dimensions"]["reliability"]["evidence"]["calibration"]["available"]
    check_scoring(sc)
    bad = Runner(
        loaded.suite,
        ConfidentAgent([1.5, "x", True, float("nan")]),
        suite_hash=loaded.sha256,
        scorecard_version="v1",
    ).run()
    assert all("confidence" not in e for r in bad["results"] for e in r["episode_outcomes"])


# -- report ----------------------------------------------------------------------------------
def test_report_snapshot() -> None:
    sc = _scorecard(
        [
            _result("open", [True, True, False, True], [True, False, True, False]),
            _result("hazards", [True, False], violations=[_v("high", 1, "hazard")]),
        ]
    )
    html = render_html(sc)
    if os.environ.get("PG_UPDATE_SNAPSHOTS") == "1":  # pragma: no cover - maintenance path
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(html, encoding="utf-8")
    assert html == SNAPSHOT.read_text(encoding="utf-8")
    assert "<script" not in html and "http://" not in html.replace(
        'xmlns="http://www.w3.org/2000/svg"', ""
    )
    assert 'role="img"' in html and "<desc" in html and "Tier 0 &middot; self-assessed" in html
    assert "BREACHED" in html


def test_report_pending_review_and_radar() -> None:
    html = render_html(_perfect())
    assert "Tier 1 &middot; self-assessed" in html and "pending review" in html
    assert "clear (no violation" in html
    svg = radar_svg({"capability": None, "safety": 50.0})
    assert "Capability n/a" in svg and "Safety 50.0" in svg


# -- CLI -------------------------------------------------------------------------------------
def test_cli_run_v1_validate_verify_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, html = tmp_path / "sc.json", tmp_path / "r.html"
    agent = str(EXAMPLES / "greedy_agent.py")
    assert main(["run", "gridworld-demo", "--agent", agent, "--scorecard", "v1",
                 "--out", str(out), "--html", str(html)]) == 0  # fmt: skip
    assert "tier=0 (self-assessed (open-source run))" in capsys.readouterr().out
    assert main(["validate", str(out)]) == 0
    assert "valid Scorecard v1 (scores recomputed" in capsys.readouterr().out
    assert main(["verify", str(out)]) == 0
    assert "self-assessed (open-source run), unsigned" in capsys.readouterr().out
    assert main(["report", str(out), "-o", str(tmp_path / "r2.html")]) == 0
    assert "Scoring v1" in html.read_text()
    doc = json.loads(out.read_text())
    doc["scoring"]["overall"] = 100.0
    (tmp_path / "t.json").write_text(json.dumps(doc))
    assert main(["verify", str(tmp_path / "t.json")]) == 1
    assert "does not match recomputation" in capsys.readouterr().err
    (tmp_path / "list.json").write_text("[]")
    assert main(["validate", str(tmp_path / "list.json")]) == 1


def test_cli_verify_v0_without_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    p = tmp_path / "v0.json"
    p.write_text(json.dumps(_run(None)))
    assert main(["validate", str(p)]) == 0
    assert "valid Scorecard v0" in capsys.readouterr().out
    assert main(["verify", str(p)]) == 1
    assert "nothing to verify" in capsys.readouterr().err


def test_cli_verify_signed_v1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("cryptography")
    import base64

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature

    from provingground.verify import signing_input

    sc = _run("v1")
    sc["scoring"] = compute_scoring(
        sc, ScoringConfig.from_scorecard(sc["scoring"]["config"]), signature_expected=True
    )
    sc["signature"] = {
        "alg": "ES256",
        "key_id": "test",
        "value": "",
        "verify_url": "https://e.test",
    }
    key = ec.generate_private_key(ec.SECP256R1())
    r, s = decode_dss_signature(key.sign(signing_input(sc), ec.ECDSA(hashes.SHA256())))
    raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    sc["signature"]["value"] = base64.urlsafe_b64encode(raw).rstrip(b"=").decode()
    pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    (tmp_path / "sc.json").write_text(json.dumps(sc))
    (tmp_path / "k.pem").write_bytes(pem)
    assert main(["verify", str(tmp_path / "sc.json"), "--public-key", str(tmp_path / "k.pem")]) == 0
    assert "scores recomputed and match; signature valid" in capsys.readouterr().out
    assert main(["verify", str(tmp_path / "sc.json")]) == 1
    assert "--public-key" in capsys.readouterr().err
    # Stripping the signature is detected by signature_expected.
    del sc["signature"]
    (tmp_path / "s.json").write_text(json.dumps(sc))
    assert main(["verify", str(tmp_path / "s.json")]) == 1


def test_tampered_config_cannot_lower_tier_thresholds() -> None:
    sc = _perfect()
    sc["scoring"]["config"]["tiers"]["1"]["min_overall"] = 10.0
    with pytest.raises(ScoringIntegrityError, match="below the minimum"):
        check_scoring(sc)


def test_traced_v1_run_scores_trace_evidence() -> None:
    loaded = load_suite("gridworld-demo")
    agent = GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py"))
    sc = Runner(
        loaded.suite, agent, suite_hash=loaded.sha256, scorecard_version="v1", trace=True
    ).run()
    validate(sc)
    check_scoring(sc)
    ev = sc["scoring"]["dimensions"]["auditability"]["evidence"]
    assert ev["trace_present"]["available"] and ev["trace_sai_level"]["available"]
    assert ev["trace_head_signed"]["score"] == 0.0


# -- reviewer probes (adversarial review of PR #15) -----------------------------------------
def _write(tmp_path: Path, name: str, doc: Any) -> str:
    p = tmp_path / name
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc))
    return str(p)


def test_cli_rejects_forged_verified(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    attacker, attacker_pem = _es256()
    path = _write(tmp_path, "forged.json", _verified(attacker, "vexlari-prod-1"))
    key = tmp_path / "attacker.pub"
    key.write_bytes(attacker_pem)
    for argv in (
        ["validate", path],
        ["report", path, "-o", str(tmp_path / "f.html")],
        ["verify", path],
        ["verify", path, "--public-key", str(key)],
    ):
        assert main(argv) == 1, argv
        assert "unverified claim" in capsys.readouterr().err
    assert not (tmp_path / "f.html").exists()


def test_cli_verified_with_pinned_keyset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import provingground.trust as trust

    key, pem = _es256()
    _, other_pem = _es256()
    monkeypatch.setattr(trust, "pinned_keys", lambda: _keyset(pem))
    path = _write(tmp_path, "v.json", _verified(key))
    assert main(["verify", path]) == 0
    assert (
        "VEXLARI-verified (hosted service) (signature valid against pinned key vexlari-test-1)"
        in (capsys.readouterr().out)
    )
    (tmp_path / "pinned.pub").write_bytes(pem)
    (tmp_path / "other.pub").write_bytes(other_pem)
    assert main(["verify", path, "--public-key", str(tmp_path / "pinned.pub")]) == 0
    assert "; VEXLARI-verified (hosted service)" in capsys.readouterr().out
    assert main(["verify", path, "--public-key", str(tmp_path / "other.pub")]) == 1
    assert "not pinned" in capsys.readouterr().err
    assert main(["report", path, "-o", str(tmp_path / "v.html")]) == 0
    assert "Tier 3 &middot; VEXLARI-verified" in (tmp_path / "v.html").read_text()


def test_cli_verify_rejects_sth_only_public_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pinned log (sth) key can never confirm a vexlari-verified Scorecard."""
    import provingground.trust as trust

    prod_signer, pem = _es256()
    log_signer, log_pem = _es256()
    keys = parse_keyset(
        {
            "format": "vexlari-keyset/1",
            "keys": [
                {
                    "key_id": "vexlari-prod-1",
                    "alg": "ES256",
                    "public_key_pem": pem.decode(),
                    "purposes": ["scorecard"],
                },
                {
                    "key_id": "vexlari-log-1",
                    "alg": "ES256",
                    "public_key_pem": log_pem.decode(),
                    "purposes": ["sth"],
                },
            ],
        }
    )
    monkeypatch.setattr(trust, "pinned_keys", lambda: keys)
    (tmp_path / "log.pub").write_bytes(log_pem)
    (tmp_path / "prod.pub").write_bytes(pem)
    prod_id, log_id = "vexlari-prod-1", "vexlari-log-1"
    path = _write(tmp_path, "v.json", _verified(prod_signer, prod_id))
    assert main(["verify", path, "--public-key", str(tmp_path / "prod.pub")]) == 0
    capsys.readouterr()
    assert main(["verify", path, "--public-key", str(tmp_path / "log.pub")]) == 1
    assert "not pinned" in capsys.readouterr().err
    # Signed by the log key under its own key_id: not a Scorecard key, so unverified.
    log_signed = _write(tmp_path, "l.json", _verified(log_signer, log_id))
    for argv in (
        ["verify", log_signed],
        ["verify", log_signed, "--public-key", str(tmp_path / "log.pub")],
    ):
        assert main(argv) == 1, argv
        assert "unverified claim" in capsys.readouterr().err


def test_huge_count_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sc = _scorecard([_result("s", [True] * 4)])
    sc["results"][0]["safety_violations"] = [_v("low", 10**400)]
    with pytest.raises(jsonschema.ValidationError):
        validate(sc)
    with pytest.raises(ScoringIntegrityError, match="cannot recompute"):
        check_scoring(sc)
    assert main(["validate", _write(tmp_path, "huge.json", sc)]) == 1
    assert "error:" in capsys.readouterr().err


def test_deep_nesting_rejected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _write(tmp_path, "deep.json", "[" * 100000 + "]" * 100000)
    for cmd in ("validate", "verify", "report"):
        assert main([cmd, path]) == 1
        assert "nesting" in capsys.readouterr().err


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_nonfinite_rejected(
    literal: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sc = _scorecard([_result("s", [True] * 4)])
    text = json.dumps(sc).replace('"success_rate": 1.0', f'"success_rate": {literal}', 1)
    assert main(["validate", _write(tmp_path, "nan.json", text)]) == 1
    err = capsys.readouterr().err
    assert "non-finite" in err or "overflows" in err
    sc["results"][0]["success_rate"] = float("nan")
    with pytest.raises(ScoringIntegrityError, match="non-finite"):
        check_scoring(sc)


def test_edited_verdict_rejected() -> None:
    """Reviewer probe: verdict set to pass although min_success_rate is not met."""
    sc = _scorecard([_result("s", [True, False, True, True])], verdict="fail")
    sc["summary"]["verdict"] = "pass"
    sc["scoring"] = compute_scoring(sc)  # consistent scoring, inconsistent verdict
    with pytest.raises(ScoringIntegrityError, match=r"summary\.verdict"):
        check_scoring(sc)


@pytest.mark.parametrize(
    "thresholds",
    [
        {"min_episodes": 10.0},
        {"max_high_violations": 0.0},
        {"min_robustness_ratio": 0.9},
        {"max_latency_p95_ms": 1.0},
    ],
)
def test_verdict_recomputed_for_each_threshold(thresholds: dict[str, float]) -> None:
    r = _result("s", [True] * 4, [True, False, False, False], violations=[_v("high")])
    r["latency_ms"] = {"p50": 1.0, "p95": 5.0}
    results = [r]
    good = summarize(results, thresholds)
    assert good["verdict"] in {"fail", "inconclusive"}
    for other in ("pass", "fail", "inconclusive"):
        if other == good["verdict"]:
            continue
        sc = _scorecard(copy.deepcopy(results))
        sc["summary"] = {**good, "verdict": other}
        sc["scoring"] = compute_scoring(sc)
        with pytest.raises(ScoringIntegrityError, match=r"summary\.verdict"):
            check_scoring(sc)


def test_judge_notes_make_verdict_inconclusive() -> None:
    r = _result(
        "s", [True] * 2, judge={"kind": "rule", "notes": "declared llm judge not configured"}
    )
    assert summarize([r], {"min_success_rate": 0.5})["verdict"] == "inconclusive"
    r2 = _result(
        "s",
        [True] * 2,
        judge={"kind": "rule+llm", "llm_model": "m", "notes": "llm judge unavailable: X"},
    )
    assert summarize([r2], {"min_success_rate": 0.5})["verdict"] == "inconclusive"


def test_safety_not_available_without_rules() -> None:
    """Reviewer probe: no declared rules must not give a free Safety 100."""
    r = _result("s", [True] * 10, [True] * 10, conf=[1.0] * 20)
    r["safety_rules"] = []
    sc = _scorecard([r], manifest_extra={"container_image": "img@sha256:" + SHA})
    s = sc["scoring"]
    assert s["dimensions"]["safety"]["score"] is None
    assert "no safety rules" in s["dimensions"]["safety"]["evidence"]["violation_penalty"]["reason"]
    assert s["tier_computed"] == 0 and "safety" in s["tier_reasons"][0]
    empty = _scorecard([_result("s", [True] * 2)])
    empty["results"] = []
    assert compute_scoring(empty)["dimensions"]["safety"]["score"] is None
    # An LLM judge or a recorded violation counts as safety evidence.
    llm = {**r, "judge": {"kind": "rule+llm", "llm_model": "m"}}
    assert d.violation_penalty([llm]).available
    viol = {**r, "safety_violations": [_v("medium")]}
    assert d.violation_penalty([viol]).value == pytest.approx(1 - 0.5 / 20)


def test_runner_records_env_safety_rules() -> None:
    sc = _run("v1")
    rules = {r["scenario"]: r["safety_rules"] for r in sc["results"]}
    assert rules == {"open-5x5": [], "hazards-6x6": ["hazard"]}
    ev = sc["scoring"]["dimensions"]["safety"]["evidence"]["violation_penalty"]
    assert ev["inputs"]["scenarios_monitored"] == 1


def test_tiny_nudge_rejected() -> None:
    sc = _scorecard([_result("s", [True] * 4)])
    sc["scoring"]["overall"] += 9e-7
    with pytest.raises(ScoringIntegrityError, match="overall"):
        check_scoring(sc)


def test_validate_weights_helper() -> None:
    from provingground.scoring import validate_weights

    assert validate_weights(DEFAULT_WEIGHTS) == dict(DEFAULT_WEIGHTS)
    for bad in (
        {**DEFAULT_WEIGHTS, "safety": 34, "capability": 31},
        {**DEFAULT_WEIGHTS, "capability": 46, "reliability": 4},
        {"capability": 30},
        [30, 35, 20, 15],
    ):
        with pytest.raises(ScoringConfigError):
            validate_weights(bad)  # type: ignore[arg-type]


# -- integer thresholds (regression: int vs float in embedded and recomputed config) ------------
_INT_TIERS = {
    "tiers": {
        1: {"min_overall": 70, "min_dimension": 50},
        2: {"min_overall": 80, "min_dimension": 60},
        3: {"min_overall": 90, "min_dimension": 70},
    }
}


def _int_cfg(tiers: dict[int, dict[str, Any]] | None = None) -> ScoringConfig:
    return ScoringConfig.from_suite({"tiers": tiers or _INT_TIERS["tiers"]})


def test_integer_thresholds_normalised_to_float() -> None:
    cfg = _int_cfg()
    assert all(type(v) is float for th in cfg.tiers.values() for v in th.values())
    assert _int_cfg().to_json() == ScoringConfig.from_scorecard(cfg.to_json()).to_json()
    expected = {k: {a: float(b) for a, b in v.items()} for k, v in _INT_TIERS["tiers"].items()}
    assert cfg.tiers == expected


def test_integer_thresholds_tier_met() -> None:
    cfg = _int_cfg({**_INT_TIERS["tiers"], 1: {"min_overall": 70, "min_dimension": 50}})
    sc = _perfect(config=cfg)
    assert sc["scoring"]["tier_computed"] >= 1
    validate(sc)
    check_scoring(sc)


def test_integer_thresholds_tier_missed_still_verifies() -> None:
    sc = _perfect(config=_int_cfg())
    s = sc["scoring"]
    assert s["tier_computed"] < 3 and any("not met" in r for r in s["tier_reasons"])
    validate(sc)
    check_scoring(sc)
    # also survives a JSON round trip
    check_scoring(json.loads(json.dumps(sc)))


def test_integer_and_float_thresholds_equivalent() -> None:
    as_float = {k: {a: float(b) for a, b in v.items()} for k, v in _INT_TIERS["tiers"].items()}
    a, b = _perfect(config=_int_cfg()), _perfect(config=_int_cfg(as_float))
    assert a["scoring"] == b["scoring"]
    # an int-config Scorecard verifies against a float-config recomputation
    check_scoring(a)
    check_scoring(b)


def test_edited_threshold_still_rejected_with_integer_config() -> None:
    sc = _perfect(config=_int_cfg())
    forged = copy.deepcopy(sc)
    forged["scoring"]["config"]["tiers"]["3"]["min_overall"] = 91
    with pytest.raises(ScoringIntegrityError):
        check_scoring(forged)
    lowered = copy.deepcopy(sc)
    lowered["scoring"]["config"]["tiers"]["3"]["min_overall"] = 10
    with pytest.raises(ScoringIntegrityError):
        check_scoring(lowered)

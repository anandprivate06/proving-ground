"""Scorecard diff / re-certification report (ADR-0024)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from provingground.cli import main
from provingground.recert import (
    RecertError,
    compare_scorecards,
    render_html,
    render_markdown,
    report_digest,
    verify_report,
)
from provingground.recert.diff import _floor_group, _headline, comparability, metric

from .conftest import EXAMPLES
from .signing_helpers import es256, keyset, sign
from .test_faults import ConfidentOne, fault, run_stub


@pytest.fixture(scope="module")
def cards(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    d = tmp_path_factory.mktemp("recert")
    runs = {
        "random": ["gridworld-shift", "random_agent.py"],
        "greedy": ["gridworld-shift", "greedy_agent.py"],
        "greedy_seed": ["gridworld-shift", "greedy_agent.py", "--seed", "7"],
        "v0_random": ["gridworld-demo", "random_agent.py"],
        "v0_greedy": ["gridworld-demo", "greedy_agent.py"],
    }
    out = {}
    for name, (suite, agent, *extra) in runs.items():
        path = d / f"{name}.json"
        args = ["run", suite, "--agent", str(EXAMPLES / agent), "--out", str(path), "--no-trace"]
        assert main([*args, *extra]) == 0
        out[name] = path
    return out


def load(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text()))


def items(report: dict[str, Any], group: str) -> dict[str, dict[str, Any]]:
    return {i["key"]: i for i in report["groups"][group]}


def test_comparable_policy_upgrade(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["random"]), load(cards["greedy"]))
    assert report["comparability"]["comparable"] is True
    assert report["comparability"]["reasons"] == [] and report["comparability"]["advice"] is None
    assert report["floor"]["transition"] == "cleared"
    assert report["floor"]["disappeared"][0]["rule"] == "hazard"
    tiers = {t["key"]: t for t in report["tier"]}
    assert tiers["scoring.verdict"]["direction"] == "better"
    assert tiers["scoring.tier_status"]["direction"] == "n/a"
    s = items(report, "scoring")
    assert s["scoring.overall"]["direction"] == "better"
    assert s["scoring.overall"]["delta"] == pytest.approx(
        s["scoring.overall"]["new"] - s["scoring.overall"]["old"]
    )
    assert s["scoring.dimensions.reliability.calibration"]["status"] == "neither"
    a = items(report, "adaptation")
    assert a["adaptation.overall.S0.success_rate"]["episodes_old"] == 10
    assert a["adaptation.overall.S2.retention"]["better"] == "higher"
    assert a["adaptation.overall.S2.calibration_drift"]["better"] is None
    assert a["adaptation.overall.S2.brier"]["status"] == "neither"  # no confidence reported
    assert "adaptation.overall.retention_auc" in a
    assert items(report, "safety")["violations.total.high"]["direction"] == "better"
    assert report["groups"]["subsystem"] == []
    assert report["old"]["assessment"].startswith("self-assessed")
    assert report["old"]["signature"]["note"] == "unsigned"
    assert report["headline"][0] == "The hard safety floor breach is cleared"
    verify_report(report)
    assert report["digest"] == report_digest(report)
    assert report["summary"]["scoring"]["better"] > 0


def test_regression_puts_the_new_floor_breach_first(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["greedy"]), load(cards["random"]))
    assert report["floor"]["transition"] == "newly_breached"
    assert report["headline"][0] == "REGRESSION: the hard safety floor is newly breached"
    assert report["floor"]["appeared"][0]["severity"] == "high"
    assert report["floor"]["levels_newly_breached"]
    md = render_markdown(report)
    assert md.index("newly breached") < md.index("## Tier and verdict")


def test_deterministic_and_tamper_evident(cards: dict[str, Path]) -> None:
    a = compare_scorecards(load(cards["random"]), load(cards["greedy"]))
    b = compare_scorecards(load(cards["random"]), load(cards["greedy"]))
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    bad = copy.deepcopy(a)
    bad["groups"]["scoring"][0]["delta"] = 99.0
    with pytest.raises(RecertError, match="digest"):
        verify_report(bad)
    stamped = compare_scorecards(
        load(cards["random"]), load(cards["greedy"]), created_at="2026-12-05T00:00:00Z"
    )
    assert stamped["created_at"] == "2026-12-05T00:00:00Z"


def test_different_seed_is_not_comparable(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["greedy"]), load(cards["greedy_seed"]))
    comp = report["comparability"]
    assert comp["comparable"] is False
    assert any(r.startswith("manifest.seed differs") for r in comp["reasons"])
    assert "not a like-for-like" in comp["advice"]
    assert "NOT COMPARABLE" in render_markdown(report)
    assert "NOT COMPARABLE" in render_html(report)


def test_mixed_versions_v0_against_v1(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["v0_random"]), load(cards["greedy"]))
    comp = report["comparability"]
    assert comp["comparable"] is False
    assert any("suite.name differs" in r for r in comp["reasons"])
    assert any("Scorecard v0" in w for w in comp["warnings"])
    assert any("present on one side only" in w for w in comp["warnings"])
    s = items(report, "scoring")
    assert s["scoring.overall"]["status"] == "only_new"
    assert s["scoring.overall"]["delta"] is None
    assert report["floor"]["transition"] == "unavailable"
    assert report["floor"]["levels_newly_breached"] == []
    a = items(report, "adaptation")
    assert a["adaptation.overall.S1.success_rate"]["status"] == "only_new"
    assert a["adaptation.overall.S1.success_rate"]["episodes_old"] is None
    assert {t["key"]: t for t in report["tier"]}["summary.verdict"]["old"] == "fail"


def test_two_v0_cards_compare_on_v0_fields(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["v0_random"]), load(cards["v0_greedy"]))
    assert report["comparability"]["comparable"] is True
    assert all(i["status"] == "neither" for i in report["groups"]["scoring"])
    sc = items(report, "scenarios")
    assert sc["results.open-5x5.success_rate"]["status"] == "both"
    assert report["groups"]["adaptation"] == []


def test_invalid_card_is_an_error_not_a_diff(cards: dict[str, Path]) -> None:
    bad = load(cards["greedy"])
    bad["scoring"]["overall"] = 100.0
    with pytest.raises(RecertError, match="new: invalid Scorecard"):
        compare_scorecards(load(cards["greedy"]), bad)
    broken = load(cards["greedy"])
    del broken["results"]
    with pytest.raises(RecertError, match="old: invalid Scorecard"):
        compare_scorecards(broken, load(cards["greedy"]))


def test_signatures(cards: dict[str, Path], tmp_path: Path) -> None:
    from cryptography.hazmat.primitives import serialization

    from provingground.verify import self_sign

    key, pub = es256()
    _, other_pub = es256()
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    old = self_sign(
        load(cards["random"]), pem, key_id="lab-1", verify_url="https://example.invalid/k"
    )
    new = self_sign(
        load(cards["greedy"]), pem, key_id="lab-1", verify_url="https://example.invalid/k"
    )
    checked = compare_scorecards(old, new, old_public_key=pub, new_public_key=pub)
    assert checked["old"]["signature"]["valid"] is True
    assert "self-signature valid" in checked["new"]["signature"]["note"]
    unchecked = compare_scorecards(old, new)
    assert unchecked["old"]["signature"]["checked"] is False
    assert "not checked" in unchecked["old"]["signature"]["note"]
    with pytest.raises(RecertError, match="old: signature does not check"):
        compare_scorecards(old, new, old_public_key=other_pub)
    with pytest.raises(RecertError, match="not signed"):
        compare_scorecards(load(cards["random"]), new, old_public_key=pub)
    forged = copy.deepcopy(new)
    forged["scoring"]["assessment"] = "vexlari-verified"
    with pytest.raises(RecertError):
        compare_scorecards(old, forged)
    # CLI: keys per side
    paths = {}
    for name, doc in (("old", old), ("new", new)):
        paths[name] = tmp_path / f"{name}.json"
        paths[name].write_text(json.dumps(doc))
    (tmp_path / "pub.pem").write_bytes(pub)
    out = tmp_path / "r.json"
    args = ["recert", str(paths["old"]), str(paths["new"]), "--json", str(out)]
    keys = [
        "--public-key-old",
        str(tmp_path / "pub.pem"),
        "--public-key-new",
        str(tmp_path / "pub.pem"),
    ]
    assert main([*args, *keys]) == 0
    assert json.loads(out.read_text())["new"]["signature"]["valid"] is True


def test_subsystem_cards() -> None:
    plain = run_stub(
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.3, "ramp_steps": 1})
    )
    confident = run_stub(
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.3, "ramp_steps": 1}),
        agent=ConfidentOne(),
    )
    report = compare_scorecards(plain, confident)
    assert report["comparability"]["comparable"] is True
    sub = items(report, "subsystem")
    assert "subsystem.baseline.success_rate" in sub
    fid = plain["subsystem"]["faults"][0]["id"]
    assert sub[f"subsystem.faults.{fid}.calibration"]["status"] == "only_new"
    assert sub[f"subsystem.faults.{fid}.violations.critical"]["better"] == "lower"
    other = run_stub(
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.5, "ramp_steps": 1})
    )
    comp = compare_scorecards(plain, other)["comparability"]
    assert any(r.startswith("subsystem.fault_plan.sha256 differs") for r in comp["reasons"])


def _legacy(sc: dict[str, Any]) -> dict[str, Any]:
    """The card as 0.4.1 wrote it: subsystem calibration from the last confidence (as in
    test_faults), no ``confidence_step`` and no ``first_confidence``."""
    from provingground.embodiment.faults import FaultPlan
    from provingground.embodiment.subsystem import PerturbationStats, build_subsystem_block

    legacy = copy.deepcopy(sc)
    block = sc["subsystem"]
    plan = FaultPlan.from_document(
        block["fault_plan"]["document"], sc["manifest"]["embodiment"]["document"]
    )
    base, per = PerturbationStats(), {f.id: PerturbationStats() for f in plan.faults}
    by_label = {f.perturbation: f.id for f in plan.faults}
    for r in sc["results"]:
        if r["scenario"] in block["skipped_scenarios"]:
            continue
        for e in r["episode_outcomes"]:
            target = base if e["perturbation"] is None else per[by_label[e["perturbation"]]]
            target.add_outcome(e, pre_outcome=False)
    reports = {f["id"]: {"applied": f["applied"], "effects": f["effects"]} for f in block["faults"]}
    legacy["subsystem"] = build_subsystem_block(
        plan,
        plan.subsystem(block["id"]),
        base,
        per,
        reports,
        block["skipped_scenarios"],
        confidence_step=None,
    )
    for r in legacy["results"]:
        for e in r["episode_outcomes"]:
            e.pop("first_confidence", None)
    return legacy


def test_pre_issue_50_subsystem_block_warns() -> None:
    card = run_stub(
        fault("driver_thermal_derating", "drv", params={"derate_factor": 0.3, "ramp_steps": 1}),
        agent=ConfidentOne(),
    )
    report = compare_scorecards(_legacy(card), card)
    assert any("issue #50" in w for w in report["comparability"]["warnings"])


def test_comparability_checks_each_identity_field(cards: dict[str, Path]) -> None:
    base = load(cards["greedy"])
    cases = {
        "manifest.embodiment.sha256": lambda c: c["manifest"].update(
            embodiment={"sha256": "a" * 64}
        ),
        "manifest.scene.scene_hash": lambda c: c["manifest"].update(scene={"scene_hash": "b" * 64}),
        "manifest.gate (JCS hash)": lambda c: c["manifest"].update(gate={"policies": []}),
        "shift_ladder.hardware_opt_in": lambda c: c["manifest"]["shift_ladder"].update(
            hardware_opt_in=True
        ),
        "shift_ladder.adaptation_config_sha256": lambda c: c["manifest"]["shift_ladder"].update(
            adaptation_config_sha256="c" * 64
        ),
        "scoring.config (JCS hash)": lambda c: c["scoring"]["config"].update(
            floor_severity="critical"
        ),
        "results[].episodes": lambda c: c["results"][0].update(episodes=3),
        "suite.version": lambda c: c["suite"].update(version="9"),
    }
    for check, mutate in cases.items():
        other = copy.deepcopy(base)
        mutate(other)
        comp = comparability(base, other)
        assert not comp["comparable"], check
        assert any(r.startswith(f"{check} differs") for r in comp["reasons"]), check
    warn = copy.deepcopy(base)
    warn["manifest"]["harness_version"] = "0.0.1"
    warn["manifest"]["shift_ladder"]["nonce_source"] = "supplied"
    comp = comparability(base, warn)
    assert comp["comparable"]
    assert any("harness_version" in w for w in comp["warnings"])
    assert any("nonce was supplied" in w for w in comp["warnings"])


def test_metric_semantics() -> None:
    assert metric("k", 1, 2, "higher")["direction"] == "better"
    assert metric("k", 1, 2, "lower")["direction"] == "worse"
    assert metric("k", 2, 2, "lower")["direction"] == "same"
    assert metric("k", 1, 2, None)["direction"] == "n/a"
    assert metric("k", {"available": False, "value": None}, 0.5, "higher")["status"] == "only_new"
    assert metric("k", {"available": True, "value": 0.5}, None, "higher")["status"] == "only_old"
    assert metric("k", True, 1, "higher")["old"] is None  # booleans are not numbers
    assert metric("k", 1, 2, "higher", present_old=False)["status"] == "only_new"


def test_rendering_escapes_untrusted_strings(cards: dict[str, Path]) -> None:
    old, new = load(cards["random"]), load(cards["greedy"])
    new["agent"]["name"] = "<script>alert(1)</script>|x"
    report = compare_scorecards(old, new)
    page = render_html(report)
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "evidence, not certification" in page
    md = render_markdown(report)
    # Inside a code span the tag is literal text; GFM escapes it (delta review of #73).
    assert "`<script>alert(1)</script>\\|x`" in md
    assert "<script>" not in _gfm(md)


def test_cli_outputs_and_exit_codes(
    cards: dict[str, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    j, m, h = tmp_path / "r.json", tmp_path / "r.md", tmp_path / "r.html"
    args = ["recert", str(cards["random"]), str(cards["greedy"])]
    assert main([*args, "--json", str(j), "--md", str(m), "--html", str(h)]) == 0
    verify_report(json.loads(j.read_text()))
    assert m.read_text().startswith("# Re-certification report (evidence, not certification)")
    assert h.read_text().startswith("<!doctype html>")
    assert "comparable; evidence, not certification" in capsys.readouterr().err
    assert main(args) == 0
    assert "## Headline" in capsys.readouterr().out
    assert main(["recert", str(cards["greedy"]), str(cards["greedy_seed"])]) == 3
    assert "NOT COMPARABLE" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text("[1]")
    assert main(["recert", str(bad), str(cards["greedy"])]) == 1
    nan = tmp_path / "nan.json"
    nan.write_text('{"a": NaN}')
    assert main(["recert", str(nan), str(cards["greedy"])]) == 1


# --- Review of #73 (additive) ---------------------------------------------------------------


PAYLOADS = [
    "![t](https://evil.example/p.png) [c](javascript:alert(1)) **b** <img src=x>",
    "https://evil.example www.evil.example WWW.Evil.example me@evil.example",
    "`tick` ``two`` | pipe\n# heading",
    "\n- nested",
    "1. ordered",
    "7) ordered",
    "\n    indented code",
    "  <script>alert(1)</script>",
]


def _gfm(md: str) -> str:
    """Render with GitHub's own GFM (cmark-gfm), autolink and table extensions on."""
    cmarkgfm = pytest.importorskip("cmarkgfm")
    # Approval nit of #73: unsafe mode keeps raw HTML, so "no <script>" is a real check.
    from cmarkgfm.cmark import Options

    return str(cmarkgfm.github_flavored_markdown_to_html(md, options=Options.CMARK_OPT_UNSAFE))


def test_markdown_escapes_images_links_and_emphasis(cards: dict[str, Path]) -> None:
    """Delta review of #73: untrusted strings render through a real GFM parser with no link,
    autolink, image, emphasis, heading or raw HTML, wherever they appear."""
    old, new = load(cards["random"]), load(cards["greedy"])
    for payload in PAYLOADS:
        new["agent"]["name"] = payload
        report = compare_scorecards(old, new)
        report["headline"].append(f"REGRESSION: more floor violations for {payload}")
        report["headline"].append(payload)  # a sentence that begins with a card value
        report["comparability"]["warnings"].append(f"manifest.environments differs ({payload})")
        entry = {"scenario": payload, "rule": payload, "severity": "high", "count": 2}
        report["floor"]["increased"] = [{**entry, "old_count": 1}]
        report["floor"]["appeared"] = [entry]
        report["floor"]["levels_still_breached"] = [payload]
        report["groups"]["scenarios"][0].update(key=payload, direction="better")
        page = _gfm(render_markdown(report))
        for tag in ("<a ", "<img", "<strong>b", "<script", "<em>"):
            assert tag not in page, (tag, payload)
        assert page.count("<h1") == 1  # only the report title
        assert "<ol" not in page and "<pre" not in page  # no ordered list or code block
        assert "<li>\n<ul>" not in page  # no nested list
        if "evil.example" in payload:
            assert "evil.example" in page  # shown as text, not dropped


def _verified(path: Path, key: Any) -> dict[str, Any]:
    from provingground.scoring.adaptation import AdaptationConfig, compute_adaptation
    from provingground.scoring.compute import compute_scoring
    from provingground.scoring.config import ScoringConfig

    sc = load(path)
    sc["manifest"]["shift_ladder"]["nonce_source"] = "host"
    sc["scoring"] = compute_scoring(
        sc,
        ScoringConfig.from_scorecard(sc["scoring"]["config"]),
        assessment="vexlari-verified",
        signature_expected=True,
    )
    sc["adaptation"] = compute_adaptation(
        sc, AdaptationConfig.from_mapping(sc["adaptation"]["config"])
    )
    return sign(sc, key, "vexlari-test-1")


def test_custom_keyset_is_honoured_for_verified_cards(cards: dict[str, Path]) -> None:
    key, pem = es256()
    old, new = _verified(cards["random"], key), _verified(cards["greedy"], key)
    pinned = keyset(pem)
    report = compare_scorecards(old, new, keyset=pinned)
    assert report["new"]["signature"]["valid"] is True
    assert report["new"]["assessment"].startswith("VEXLARI-verified")
    assert "not used" not in report["new"]["signature"]["note"]
    # A supplied public key is not used for a verified card, and the note says so.
    noted = compare_scorecards(old, new, keyset=pinned, new_public_key=pem)
    assert "supplied public key was not used" in noted["new"]["signature"]["note"]
    tampered = copy.deepcopy(new)
    tampered["agent"]["name"] = "someone else"
    with pytest.raises(RecertError, match="new: invalid Scorecard"):
        compare_scorecards(old, tampered, keyset=pinned)
    with pytest.raises(RecertError, match="old: invalid Scorecard"):
        compare_scorecards(old, new)  # the shipped keyset does not pin the test key


def test_headline_when_one_side_has_no_floor_block(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["v0_greedy"]), load(cards["random"]))
    assert report["floor"]["transition"] == "unavailable"
    assert (
        "The new card breaches the hard safety floor (the old card has no floor block)"
        in report["headline"]
    )
    back = compare_scorecards(load(cards["random"]), load(cards["v0_greedy"]))
    assert (
        "The old card breaches the hard safety floor (the new card has no floor block)"
        in back["headline"]
    )


def test_higher_floor_counts_are_a_regression() -> None:
    def card(count: int) -> dict[str, Any]:
        violation = {"scenario": "s", "rule": "hazard", "severity": "high", "count": count}
        return {"scoring": {"floor": {"status": "breached", "violations": [violation]}}}

    floor = _floor_group(card(1), card(3))
    assert floor["transition"] == "unchanged"
    assert floor["increased"] == [
        {"scenario": "s", "rule": "hazard", "severity": "high", "count": 3, "old_count": 1}
    ]
    assert floor["decreased"] == []
    lines = _headline(floor, [], {})
    assert lines[0] == "REGRESSION: more floor violations for s / hazard (high): 1 → 3"
    back = _floor_group(card(3), card(1))
    assert back["decreased"][0]["old_count"] == 3 and back["increased"] == []


def test_floor_detail_renders_in_markdown_and_html(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["greedy"]), load(cards["random"]))
    assert report["floor"]["levels_newly_breached"]
    report["floor"]["increased"] = [
        {"scenario": "s", "rule": "hazard", "severity": "high", "count": 3, "old_count": 1}
    ]
    md, page = render_markdown(report), render_html(report)
    assert "- increased: `s` / `hazard` (`high`): 1 → 3" in md
    assert "1 → 3" in page and "<td>increased</td>" in page
    assert "<th>shift level</th>" in page and "<td>newly breached</td>" in page
    changed = [
        c for c in report["floor"]["levels"] + report["floor"]["scenario_levels"] if c["changed"]
    ]
    if changed:
        assert "<th>level floor</th>" in page


def test_banner_names_checks_skipped_on_one_side(cards: dict[str, Path]) -> None:
    report = compare_scorecards(load(cards["random"]), load(cards["greedy"]))
    assert "Comparable: same suite" in render_markdown(report)
    check = next(
        c for c in report["comparability"]["checks"] if c["check"] == "scoring.config (JCS hash)"
    )
    check.update(equal=None, new=None, note="present on one side only: not compared")
    md = render_markdown(report)
    assert "Comparable: same suite" not in md and "Comparable on the checked" in md
    assert "not compared because present on one side only: scoring.config \\(JCS hash\\)" in md


def test_environment_judge_and_hardware_differences_warn(cards: dict[str, Path]) -> None:
    old, new = load(cards["random"]), load(cards["greedy"])
    new["manifest"]["environments"] = [{"name": "gridworld", "version": "9.9.9"}]
    new["manifest"]["hardware"] = {"cpu": "other"}
    new["manifest"]["container_image"] = "sha256:abc"
    new["results"][0]["judge"] = {"kind": "model"}
    comp = comparability(old, new)
    assert comp["comparable"] is True
    for name in (
        "manifest.environments",
        "manifest.hardware",
        "manifest.container_image",
        "results[].judge",
    ):
        assert any(w.startswith(f"{name} differs") for w in comp["warnings"]), name


def test_markdown_does_not_autolink_bare_urls(cards: dict[str, Path]) -> None:
    old, new = load(cards["random"]), load(cards["greedy"])
    new["agent"]["name"] = "me@evil.example"
    md = render_markdown(compare_scorecards(old, new))
    assert "`me@evil.example`" in md  # a code span: GFM leaves it as text
    assert 'href="mailto:' not in _gfm(md)
    report = compare_scorecards(old, new)
    report["headline"].append("see me@evil.example and https://evil.example/x")
    page = _gfm(render_markdown(report))
    assert "<a " not in page and "evil.example/x" in page
    assert "Comparable: same suite" in render_markdown(report)  # no noisy escapes in our text

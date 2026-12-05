"""System-ID calibration score (ADR-0023): parameter recovery, range flags, hostile logs."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest

from provingground.cli import main
from provingground.sysid import (
    ActuatorLogError,
    SuiteRanges,
    SysidConfigError,
    SysidReportError,
    build_report,
    fit_joint,
    generate,
    parse_actuator_log,
    parse_config,
    render,
    report_digest,
    sign_report,
    verify_report,
)
from provingground.sysid import log as log_mod
from provingground.sysid.fit import FitError, FitSettings

from .conftest import EXAMPLES, ROOT
from .signing_helpers import es256

SPEC_PATH = EXAMPLES / "sysid" / "synthetic-spec.json"
CONFIG_PATH = EXAMPLES / "sysid" / "fit-config.json"
SETTINGS = FitSettings(confidence_level=0.95, max_delay_s=0.05, max_jitter_fraction=0.05)


def spec() -> dict[str, Any]:
    return json.loads(SPEC_PATH.read_text())


def demo_config(**settings: Any) -> dict[str, Any]:
    doc = json.loads(CONFIG_PATH.read_text())
    if settings:
        doc["settings"] = settings
    return doc


def demo_report(config: dict[str, Any] | None = None, fmt: str = "jsonl") -> dict[str, Any]:
    raw, _ = render(spec(), fmt)
    log = parse_actuator_log(raw, fmt)
    return build_report([log], parse_config(config if config is not None else demo_config()))


def entry(report: dict[str, Any], joint: str) -> dict[str, Any]:
    return next(e for e in report["components"] if e["joint"] == joint)


def header(**extra: Any) -> dict[str, Any]:
    return {
        "actuator_log_version": "0.1.0",
        "joints": [{"id": "j1", "command_unit": "N*m", "measured_unit": "N*m"}],
        **extra,
    }


def jsonl(*objs: Any) -> bytes:
    return ("\n".join(o if isinstance(o, str) else json.dumps(o) for o in objs) + "\n").encode()


def sample(t: float, **kw: Any) -> dict[str, Any]:
    return {"t_s": t, "joint": "j1", "command": 1.0, "measured": 0.5, **kw}


# --- parameter recovery -------------------------------------------------------------------


def test_recovers_ground_truth_within_interval_and_tolerance() -> None:
    _, truth = generate(spec())
    # A wide level so that coverage of all 9 intervals does not hinge on one 5% tail.
    report = demo_report(demo_config(confidence_level=0.999))
    assert report["summary"] == {
        **report["summary"],
        "joints": 3,
        "fitted": 3,
        "physical": 3,
    }
    for joint, t in truth["joints"].items():
        p = entry(report, joint)["fit"]["parameters"]
        for name, key in (
            ("strength", "strength"),
            ("friction", "friction"),
            ("time_constant", "time_constant_s"),
        ):
            lo, hi = p[name]["ci"]
            assert lo <= t[key] <= hi, (joint, name, p[name], t[key])
            assert p[name]["value"] == pytest.approx(t[key], rel=0.03), (joint, name)
        assert p["delay"]["steps"] == t["raw"]["d_steps"]
        assert p["delay"]["value"] == pytest.approx(t["delay_s"])
        errors = entry(report, joint)["errors"]
        assert errors["free_run_nrmse"] < errors["one_step_nrmse"] * 100


def test_units_and_sim_to_real_fit_error() -> None:
    report = demo_report()
    ankle = entry(report, "l_ankle_pitch")
    assert ankle["fit"]["parameters"]["strength"]["unit"] == "N*m/A"
    assert ankle["fit"]["parameters"]["friction"]["unit"] == "N*m"
    assert ankle["component"] == "act_l_ankle_pitch"
    sim = ankle["sim"]
    assert sim["available"] and sim["reason"] is None
    assert sim["nominal"]["strength"] == 0.1  # its own entry, not the default
    # The nominal (instantaneous, weaker) actuator reproduces the log much worse than the fit.
    assert sim["free_run_nrmse"] > 10 * ankle["errors"]["free_run_nrmse"]
    cmp_ = sim["parameters"]["strength"]
    assert cmp_["nominal_in_ci"] is False
    assert cmp_["ratio"] == pytest.approx(1.2, rel=0.01)
    assert cmp_["difference"] == pytest.approx(0.02, abs=0.001)


def test_no_sim_parameters_means_null_not_estimated() -> None:
    report = demo_report({"sysid_config_version": "0.1.0"})
    for e in report["components"]:
        assert e["sim"]["available"] is False
        assert e["sim"]["free_run_rmse"] is None
        assert "no nominal" in e["sim"]["reason"]
    assert report["summary"]["worst_sim_free_run_nrmse"] is None
    assert report["settings"]["source"] == {
        "confidence_level": "default",
        "max_delay_s": "default",
        "max_jitter_fraction": "default",
    }


def test_partial_nominal_compares_parameters_without_free_run() -> None:
    cfg = demo_config()
    cfg["sim"] = {"default": {"strength": 1.0}}
    sim = entry(demo_report(cfg), "l_knee")["sim"]
    assert sim["available"] and sim["free_run_rmse"] is None
    assert "missing" in sim["reason"]
    assert set(sim["parameters"]) == {"strength"}


def test_nominal_delay_beyond_search_window() -> None:
    cfg = demo_config(max_delay_s=0.01)
    cfg["sim"] = {
        "default": {"strength": 1.0, "friction": 0.3, "delay_s": 0.02, "time_constant_s": 0.0}
    }
    sim = entry(demo_report(cfg), "l_knee")["sim"]
    assert sim["free_run_rmse"] is None and "max_delay_s" in sim["reason"]


# --- determinism ----------------------------------------------------------------------------


def test_deterministic_byte_identical_and_format_independent() -> None:
    a, b = demo_report(), demo_report()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["digest"] == report_digest(a)
    c = demo_report(fmt="csv")
    strip = [{k: v for k, v in e.items() if k != "component"} for e in a["components"]]
    assert [{k: v for k, v in e.items() if k != "component"} for e in c["components"]] == strip
    assert {e["component"] for e in c["components"]} == {None}  # CSV carries no component
    assert c["inputs"]["logs"][0]["format"] == "csv"
    raw1, _ = render(spec())
    raw2, _ = render(spec())
    assert raw1 == raw2
    other = spec()
    other["seed"] = 7
    assert render(other)[0] != raw1


def test_cli_demo_is_reproducible(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "leg.jsonl"
    assert (
        main(
            [
                "sysid",
                "synth",
                str(SPEC_PATH),
                "--out",
                str(log),
                "--truth",
                str(tmp_path / "t.json"),
            ]
        )
        == 0
    )
    outs = []
    for name in ("r1.json", "r2.json"):
        out = tmp_path / name
        args = ["sysid", "fit", str(log), "--config", str(CONFIG_PATH), "--out", str(out)]
        args += ["--embodiment", str(EXAMPLES / "embodiment" / "humanoid_joint_control.v0.json")]
        assert main(args) == 0
        outs.append(out.read_bytes())
    assert outs[0] == outs[1]
    report = json.loads(outs[0])
    assert report["inputs"]["embodiment"]["name"]
    assert report["inputs"]["config_sha256"] is not None
    assert main(["sysid", "verify", str(tmp_path / "r1.json")]) == 0
    err = capsys.readouterr().err
    assert "evidence, not certification" in err
    assert "range actuator_delay (delay, absolute): does_not_cover" in err
    assert (
        main(
            [
                "sysid",
                "fit",
                str(log),
                "--out",
                str(tmp_path / "r3.json"),
                "--created-at",
                "2026-12-05T00:00:00Z",
            ]
        )
        == 0
    )
    assert json.loads((tmp_path / "r3.json").read_text())["created_at"] == "2026-12-05T00:00:00Z"


# --- over-wide randomisation flag -----------------------------------------------------------


def ranges_of(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {r["id"]: r for r in report["randomisation"]}


def test_range_flags_without_ratio() -> None:
    r = ranges_of(demo_report())
    assert r["strength_scale"]["status"] == "contains"
    assert "[TBD]" in r["strength_scale"]["reason"]
    assert r["actuator_delay"]["status"] == "does_not_cover"
    assert r["joint_friction"]["status"] == "contains"
    env = r["strength_scale"]["envelope"]
    # relative scale: the fitted interval divided by the nominal strength 1.0
    assert 0.78 < env[0] < env[1] < 0.91
    assert r["strength_scale"]["margin_low"] == pytest.approx(env[0] - 0.5, abs=1e-6)
    assert r["strength_scale"]["joints"] == ["0:l_hip_pitch", "0:l_knee"]


def test_over_wide_ok_disjoint_and_unavailable() -> None:
    cfg = demo_config(over_wide_ratio=2.0)
    cfg["randomisation"] += [
        {
            "id": "tight",
            "parameter": "strength",
            "scale": "relative",
            "joints": ["l_hip_pitch", "l_knee"],
            "range": [0.78, 0.92],
        },
        {
            "id": "far",
            "parameter": "strength",
            "scale": "relative",
            "joints": ["l_knee"],
            "range": [1.2, 1.5],
        },
        {"id": "zero_nominal", "parameter": "delay", "scale": "relative", "range": [0.5, 2.0]},
        {
            "id": "ghost",
            "parameter": "friction",
            "scale": "absolute",
            "joints": ["no_such_joint"],
            "range": [0, 1],
        },
    ]
    r = ranges_of(demo_report(cfg))
    assert r["strength_scale"]["status"] == "over_wide"
    assert r["strength_scale"]["width_ratio"] > 2.0
    assert r["tight"]["status"] == "ok"
    assert r["far"]["status"] == "disjoint"
    assert r["actuator_delay"]["status"] == "does_not_cover"
    assert r["zero_nominal"]["status"] == "unavailable"
    assert {s["reason"] for s in r["zero_nominal"]["skipped"]} == {
        "a relative range needs a positive nominal value"
    }
    assert r["ghost"]["status"] == "unavailable"
    assert r["ghost"]["skipped"] == [{"joint": "no_such_joint", "reason": "not in any log"}]
    report = demo_report(cfg)
    assert r["joint_friction"]["status"] == "over_wide"
    assert report["summary"]["range_status"]["over_wide"] == 2
    assert report["settings"]["over_wide_ratio"] == 2.0


def test_delay_interval_is_widened_by_half_a_sample() -> None:
    """Review of #72: the delay is searched on whole samples, so its interval is widened by
    dt/2 on each side and a tight range around the true delay is no longer flagged over-wide
    whatever the ratio."""
    cfg = demo_config(over_wide_ratio=100.0)
    cfg["randomisation"] = [
        {
            "id": "d_tight",
            "parameter": "delay",
            "scale": "absolute",
            "joints": ["l_knee"],
            "range": [0.0039, 0.0041],
        },
        {
            "id": "d_grid",
            "parameter": "delay",
            "scale": "absolute",
            "joints": ["l_knee"],
            "range": [0.003, 0.005],
        },
        {
            "id": "d_wide",
            "parameter": "delay",
            "scale": "absolute",
            "joints": ["l_knee"],
            "range": [0.0, 0.5],
        },
    ]
    report = demo_report(cfg)
    delay = entry(report, "l_knee")["fit"]["parameters"]["delay"]
    assert delay["grid_ci"] == [0.004, 0.004]
    assert delay["ci"] == [0.003, 0.005]
    r = ranges_of(report)
    assert r["d_tight"]["status"] == "does_not_cover"
    assert r["d_grid"]["status"] == "ok" and r["d_grid"]["width_ratio"] == 1.0
    assert r["d_wide"]["status"] == "over_wide"


def test_zero_width_envelope_makes_no_width_judgement() -> None:
    from provingground.sysid.report import evaluate_range

    entries = [
        {
            "log": 0,
            "joint": "j",
            "fit": {
                "available": True,
                "parameters": {"strength": {"value": 1.0, "ci": [1.0, 1.0]}},
            },
        }
    ]
    spec_ = {"id": "s", "parameter": "strength", "scale": "absolute", "range": [0.5, 1.5]}
    out = evaluate_range(spec_, entries, parse_config(demo_config(over_wide_ratio=2.0)), None)
    assert out["status"] == "contains" and "zero width" in out["reason"]


def test_suite_ref_ranges() -> None:
    suite = SuiteRanges.load("humanoid-adaptation")
    assert suite.lookup("S1", "mass", "mass_scale") == (1.1, 1.4)
    assert suite.lookup("S3", "joint_damping", "damping_scale") == (3.0, 3.0)
    with pytest.raises(SysidReportError, match="not found"):
        suite.lookup("S1", "mass", "nope")
    with pytest.raises(SysidReportError, match="not a number"):
        suite.lookup("S4", "heldout-gravity", "kwargs")
    with pytest.raises(SysidReportError, match="unknown suite"):
        SuiteRanges.load("no-such-suite")
    cfg = demo_config()
    cfg["randomisation"] = [
        {
            "id": "mass_as_strength",
            "parameter": "strength",
            "scale": "relative",
            "joints": ["l_knee"],
            "suite_ref": {"level": "S1", "perturbation": "mass", "param": "mass_scale"},
        }
    ]
    raw, _ = render(spec())
    log = parse_actuator_log(raw, "jsonl")
    with pytest.raises(SysidReportError, match="--suite"):
        build_report([log], parse_config(cfg))
    report = build_report([log], parse_config(cfg), suite=suite)
    r = report["randomisation"][0]
    assert r["source"] == "suite" and r["range"] == [1.1, 1.4]
    assert r["status"] == "disjoint"
    assert report["inputs"]["suite"]["name"] == "humanoid-adaptation"
    path = ROOT / "src" / "provingground" / "suites" / "humanoid-adaptation.yaml"
    assert SuiteRanges.load(path).sha256 == suite.sha256


def test_multiple_logs_pool_into_one_envelope() -> None:
    raw1, _ = render(spec())
    s2 = spec()
    s2["seed"] = 99
    s2["joints"][1]["strength"] = 0.7
    raw2, _ = render(s2)
    logs = [parse_actuator_log(raw1, "jsonl"), parse_actuator_log(raw2, "jsonl")]
    report = build_report(logs, parse_config(demo_config()))
    assert len(report["components"]) == 6
    r = ranges_of(report)["strength_scale"]
    assert "1:l_knee" in r["joints"]
    assert r["envelope"][0] < 0.72


# --- fit edge cases -------------------------------------------------------------------------


def test_singular_and_short_series_are_unavailable() -> None:
    t = [i * 0.01 for i in range(50)]
    flat = fit_joint(t, [0.0] * 50, [0.0] * 50, SETTINGS)
    assert flat["fit"]["available"] is False and "singular" in flat["fit"]["reason"]
    short = fit_joint(t[:6], [1.0] * 6, [0.0] * 6, SETTINGS)
    assert short["fit"]["available"] is False and "rows" in short["fit"]["reason"]


def test_non_physical_fit_has_null_derived_parameters() -> None:
    t = [i * 0.01 for i in range(200)]
    u = [math.sin(i / 7.0) for i in range(200)]
    y = [0.01]
    for k in range(199):
        y.append(1.02 * y[k] + 0.1 * u[k])
    out = fit_joint(t, u, y, SETTINGS)
    assert out["fit"]["available"] and out["fit"]["physical"] is False
    assert out["fit"]["parameters"]["strength"] is None
    assert "outside (0, 1)" in out["fit"]["reason"]


def test_delay_search_cap_and_overflow_are_reported() -> None:
    t = [i * 0.001 for i in range(50)]
    many = FitSettings(confidence_level=0.95, max_delay_s=2.0, max_jitter_fraction=0.05)
    with pytest.raises(FitError, match="delay steps"):
        fit_joint(t, [1.0] * 50, [0.0] * 50, many)
    huge = [1e200 * (i % 3 - 1) for i in range(50)]
    out = fit_joint(t, huge, huge, SETTINGS)
    assert out["fit"]["available"] is False
    json.dumps(out, allow_nan=False)


def _series(
    n: int,
    *,
    a: float,
    b: float,
    c: float,
    d: float,
    offset: float = 0.0,
    seed: int = 3,
    meas_noise: float = 0.0,
    eq_noise: float = 0.0,
) -> tuple[list[float], list[float], list[float]]:
    """A first-order series; ``d`` may be fractional (the command is interpolated)."""
    import random

    rng = random.Random(seed)
    u = []
    for k in range(n):
        if k % 40 == 0:
            level = rng.uniform(-5, 5)
        u.append(level)
    y = [0.0]
    lo, frac = int(d), d - int(d)
    for k in range(n - 1):
        u_lo = u[k - lo] if k >= lo else 0.0
        u_hi = u[k - lo - 1] if k >= lo + 1 else 0.0
        ud = (1 - frac) * u_lo + frac * u_hi
        y.append(
            a * y[k]
            + b * ud
            - c * (1 if y[k] > 0 else -1 if y[k] < 0 else 0)
            + offset
            + rng.gauss(0, eq_noise)
        )
    meas = [v + rng.gauss(0, meas_noise) for v in y]
    return [k * 0.002 for k in range(n)], u, meas


def test_offset_without_sign_changes_leaves_friction_null() -> None:
    """Review of #72 repro: no friction, a +1.0 offset, the response never changes sign."""
    n = 2000
    t = [k * 0.002 for k in range(n)]
    u = [1.0 + 0.5 * math.sin(k / 15.0) for k in range(n)]
    y = [0.0]
    for k in range(n - 1):
        y.append(0.9 * y[k] + 0.1 * u[k] + 1.0)
    out = fit_joint(t, u, y, SETTINGS)
    fit = out["fit"]
    assert fit["parameters"]["friction"] is None
    assert "not identifiable" in fit["notes"][0]
    assert fit["physical"] is True  # stable; strength and time constant are still reported
    assert fit["parameters"]["strength"] is not None


def test_negative_friction_is_non_physical() -> None:
    t, u, y = _series(3000, a=0.9, b=0.1, c=-0.05, d=1, eq_noise=0.001)
    fit = fit_joint(t, u, y, SETTINGS)["fit"]
    assert fit["physical"] is False
    assert fit["raw"]["c"] < 0
    assert fit["parameters"]["friction"] is None
    assert fit["parameters"]["strength"] is not None
    assert "non-physical" in fit["reason"]


def test_delay_between_grid_points_is_covered_by_the_widened_interval() -> None:
    t, u, y = _series(3000, a=0.9, b=0.1, c=0.02, d=2.5, eq_noise=0.001)
    delay = fit_joint(t, u, y, SETTINGS)["fit"]["parameters"]["delay"]
    assert delay["steps"] in (2, 3)
    assert delay["ci"][0] <= 2.5 * 0.002 <= delay["ci"][1]


def test_measurement_noise_biases_the_equation_error_fit() -> None:
    """A documented limit: with noise on the measurement (not in the equation) least squares
    pulls a towards 0, so the time constant comes out short and outside its interval."""
    t, u, y = _series(4000, a=0.95, b=0.05, c=0.01, d=1, meas_noise=0.5)
    fit = fit_joint(t, u, y, SETTINGS)["fit"]
    tau_true = -0.002 / math.log(0.95)
    tc = fit["parameters"]["time_constant"]
    assert tc["value"] < tau_true
    assert tc["ci"][1] < tau_true


def test_position_units_get_a_friction_caveat() -> None:
    s = spec()
    s["joints"][1]["measured_unit"] = "rad"
    raw, _ = render(s)
    report = build_report([parse_actuator_log(raw, "jsonl")], parse_config(None))
    assert any("position (rad)" in note for note in entry(report, "l_knee")["fit"]["notes"])
    assert entry(report, "l_hip_pitch")["fit"]["notes"] == []


def test_t_quantile() -> None:
    from provingground.sysid.fit import t_quantile

    assert t_quantile(0.975, 1) == pytest.approx(12.7062, abs=1e-3)
    assert t_quantile(0.975, 10) == pytest.approx(2.2281, abs=1e-3)
    assert t_quantile(0.975, 1e6) == pytest.approx(1.95996, abs=1e-3)
    assert t_quantile(0.5, 5) == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError):
        t_quantile(0.2, 5)


def test_raw_overflow_and_degenerate_inputs_raise_log_or_fit_errors() -> None:
    big = "1" + "0" * 400
    with pytest.raises(ActuatorLogError, match="too large"):
        parse_actuator_log(
            jsonl(header(), f'{{"t_s": 0, "joint": "j1", "command": {big}, "measured": 0}}'),
            "jsonl",
        )
    for text in ("\n", "\r\n"):
        with pytest.raises(ActuatorLogError, match="header"):
            parse_actuator_log(text.encode().decode("unicode_escape").encode(), "csv")
    tiny = [k * 5e-324 for k in range(20)]
    with pytest.raises(FitError):
        fit_joint(tiny, [1.0] * 20, [0.0] * 20, SETTINGS)
    # In a report, one bad joint is reported without a fit and the others still fit.
    h = header()
    h["joints"].append({"id": "j2", "command_unit": "N*m", "measured_unit": "N*m"})
    lines: list[Any] = [h]
    lines += [
        {"t_s": k * 5e-324, "joint": "j1", "command": 1.0, "measured": 0.0} for k in range(20)
    ]
    t2, u2, y2 = _series(200, a=0.9, b=0.1, c=0.02, d=0, eq_noise=0.001)
    lines += [{"t_s": t, "joint": "j2", "command": c, "measured": m} for t, c, m in zip(t2, u2, y2)]
    report = build_report([parse_actuator_log(jsonl(*lines), "jsonl")], parse_config(None))
    j1, j2 = entry(report, "j1"), entry(report, "j2")
    assert j1["fit"]["available"] is False and j2["fit"]["available"] is True


def test_fit_work_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.sysid import fit as fit_mod

    monkeypatch.setattr(fit_mod, "MAX_FIT_WORK", 100)
    t, u, y = _series(200, a=0.9, b=0.1, c=0.02, d=0)
    with pytest.raises(FitError, match="rows x"):
        fit_joint(t, u, y, SETTINGS)
    from provingground.sysid import report as report_mod

    monkeypatch.setattr(report_mod, "MAX_REPORT_WORK", 1000)
    raw, _ = render(spec())
    with pytest.raises(SysidReportError, match="split the logs"):
        build_report([parse_actuator_log(raw, "jsonl")], parse_config(None))
    assert fit_mod.estimated_work([0.0], 1.0) == 0


def test_irregular_sampling_is_reported_not_interpolated() -> None:
    lines = [header()] + [sample(t) for t in (0.0, 0.01, 0.02, 0.05, 0.06, 0.07, 0.08, 0.09)]
    log = parse_actuator_log(jsonl(*lines), "jsonl")
    report = build_report([log], parse_config(None))
    fit = report["components"][0]["fit"]
    assert fit["available"] is False and "irregular sampling" in fit["reason"]


# --- malformed and hostile logs -------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        (jsonl(header(actuator_log_version="9"), sample(0.0)), "actuator_log_version"),
        (jsonl(header(), '{"t_s": NaN, "joint": "j1", "command": 1, "measured": 0}'), "non-finite"),
        (jsonl(header(), '{"t_s": 1e999, "joint": "j1", "command": 1, "measured": 0}'), "finite"),
        (
            jsonl(header(), '{"t_s": 0, "t_s": 1, "joint": "j1", "command": 1, "measured": 0}'),
            "duplicate",
        ),
        (jsonl(header(), sample(0.0, extra=1)), "unknown keys"),
        (jsonl(header(), sample(0.0), sample(0.0)), "strictly increasing"),
        (jsonl(header(), sample(0.0, joint="j2")), "not declared"),
        (jsonl(header(), sample(0.0, command=True)), "must be a number"),
        (jsonl(header(), sample(0.0, command="1")), "must be a number"),
        (jsonl(header(), {"t_s": 0.0, "joint": "j1", "command": 1.0}), "missing"),
        (jsonl(header(), "[1, 2]"), "JSON object"),
        (jsonl(header(), ""), "blank"),
        (jsonl(header(), "{not json"), "not valid JSON"),
        (jsonl(header(joints=[])), "non-empty"),
        (
            jsonl(header(joints=[{"id": "J!", "command_unit": "N*m", "measured_unit": "N*m"}])),
            "must match",
        ),
        (
            jsonl(header(joints=[{"id": "j1", "command_unit": "furlong", "measured_unit": "N*m"}])),
            "one of",
        ),
        (
            jsonl(
                header(
                    joints=[
                        {
                            "id": "j1",
                            "component": "Bad Id",
                            "command_unit": "A",
                            "measured_unit": "A",
                        }
                    ]
                )
            ),
            "component",
        ),
        (
            jsonl(header(joints=[{"id": "j1", "command_unit": "A", "measured_unit": "A"}] * 2)),
            "duplicate joint",
        ),
        (jsonl(header()), "no samples"),
        (b"", "empty"),
        (b"\xff\xfe", "UTF-8"),
        (jsonl(header(), "x" * 5000), "exceeds"),
        (jsonl(header(), "[" * 200 + "]" * 200), "nesting|JSON"),
    ],
)
def test_malformed_jsonl_rejected(raw: bytes, match: str) -> None:
    with pytest.raises(ActuatorLogError, match=match):
        parse_actuator_log(raw, "jsonl")


def test_x_keys_ignored_and_interleaving_allowed() -> None:
    h = header(**{"x-robot": "anything"})
    h["joints"].append({"id": "j2", "command_unit": "A", "measured_unit": "N*m", "x-note": 1})
    raw = jsonl(h, sample(0.0, **{"x-flag": True}), {**sample(0.0), "joint": "j2"}, sample(0.01))
    log = parse_actuator_log(raw, "jsonl")
    assert sorted(log.joints) == ["j1", "j2"]
    assert log.samples == 3


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("t,joint,command,measured,command_unit,measured_unit\n", "header"),
        ("t_s,joint,command,measured,command_unit,measured_unit\n0,j1,nan,0,A,A\n", "finite"),
        ("t_s,joint,command,measured,command_unit,measured_unit\n0,j1,inf,0,A,A\n", "finite"),
        ("t_s,joint,command,measured,command_unit,measured_unit\n0,j1,abc,0,A,A\n", "number"),
        ("t_s,joint,command,measured,command_unit,measured_unit\n0,j1,1,0,A\n", "fields"),
        (
            "t_s,joint,command,measured,command_unit,measured_unit\n0,j1,1,0,A,A\n1,j1,1,0,V,A\n",
            "change",
        ),
        ('t_s,joint,command,measured,command_unit,measured_unit\n0,j1,"1\n', "CSV|fields"),
    ],
)
def test_malformed_csv_rejected(text: str, match: str) -> None:
    with pytest.raises(ActuatorLogError, match=match):
        parse_actuator_log(text.encode(), "csv")


def test_size_and_count_caps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    raw = jsonl(header(), sample(0.0), sample(0.01), sample(0.02))
    monkeypatch.setattr(log_mod, "MAX_LOG_BYTES", len(raw) - 1)
    with pytest.raises(ActuatorLogError, match="exceeds"):
        parse_actuator_log(raw, "jsonl")
    path = tmp_path / "big.jsonl"
    path.write_bytes(raw)
    with pytest.raises(ActuatorLogError, match="exceeds"):
        log_mod.read_actuator_log(path)
    monkeypatch.setattr(log_mod, "MAX_LOG_BYTES", 10**9)
    monkeypatch.setattr(log_mod, "MAX_SAMPLES", 2)
    with pytest.raises(ActuatorLogError, match="more than 2 samples"):
        parse_actuator_log(raw, "jsonl")
    monkeypatch.setattr(log_mod, "MAX_JOINTS", 1)
    h = header()
    h["joints"].append({"id": "j2", "command_unit": "A", "measured_unit": "A"})
    with pytest.raises(ActuatorLogError, match="more than 1 joints"):
        parse_actuator_log(jsonl(h), "jsonl")


def test_format_detection(tmp_path: Path) -> None:
    for name in ("log.txt", "log.pkl", "log.npz"):
        with pytest.raises(ActuatorLogError, match=r"use a \.jsonl"):
            log_mod.read_actuator_log(tmp_path / name)
    with pytest.raises(ActuatorLogError, match="unknown log format"):
        parse_actuator_log(b"", "pickle")


def test_cli_rejects_malformed_log(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_bytes(jsonl(header(), sample(0.0, measured=float("nan"))).replace(b"NaN", b"NaN"))
    assert main(["sysid", "fit", str(bad), "--out", str(tmp_path / "r.json")]) != 0
    assert "non-finite" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()


# --- config, embodiment and report integrity ------------------------------------------------


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda c: c.update(sysid_config_version="9"), "sysid_config_version"),
        (lambda c: c.update(settings={"confidence_level": 1.5}), "confidence_level"),
        (lambda c: c.update(settings={"over_wide_ratio": 0.5}), "over_wide_ratio"),
        (lambda c: c.update(unknown=1), "unknown|Additional"),
        (lambda c: c["randomisation"].append(dict(c["randomisation"][0])), "unique"),
        (lambda c: c["randomisation"][0].update(range=[2.0, 1.0]), "lo > hi"),
        (lambda c: c["randomisation"][0].pop("range"), "randomisation"),
        (lambda c: c["sim"]["default"].update(friction=-1), "friction"),
    ],
)
def test_bad_config_rejected(mutate: Any, match: str) -> None:
    cfg = demo_config()
    mutate(cfg)
    with pytest.raises(SysidConfigError, match=match):
        parse_config(cfg)


def test_config_file_strict_parsing(tmp_path: Path) -> None:
    from provingground.sysid import read_config

    p = tmp_path / "c.json"
    p.write_text('{"sysid_config_version": "0.1.0", "sysid_config_version": "0.1.0"}')
    with pytest.raises(SysidConfigError, match="duplicate"):
        read_config(p)
    p.write_text("[]")
    with pytest.raises(SysidConfigError, match="JSON object"):
        read_config(p)
    p.write_text('{"sysid_config_version": "0.1.0", "x-anything": [1]}')
    cfg, raw = read_config(p)
    assert cfg.over_wide_ratio is None and raw.startswith(b"{")


def test_embodiment_component_checks() -> None:
    raw, _ = render(spec())
    log = parse_actuator_log(raw, "jsonl")
    doc = json.loads((EXAMPLES / "embodiment" / "humanoid_joint_control.v0.json").read_text())
    emb = {"name": "x", "version": "1", "sha256": "0" * 64, "document": doc}
    assert (
        build_report([log], parse_config(None), embodiment=emb)["inputs"]["embodiment"]["name"]
        == "x"
    )
    missing = copy.deepcopy(emb)
    missing["document"]["components"] = [c for c in doc["components"] if c["id"] != "act_l_knee"]
    with pytest.raises(SysidReportError, match="not in the embodiment"):
        build_report([log], parse_config(None), embodiment=missing)
    wrong = copy.deepcopy(emb)
    for c in wrong["document"]["components"]:
        if c["id"] == "act_l_knee":
            c["kind"] = "sensor"
    with pytest.raises(SysidReportError, match="not an actuator"):
        build_report([log], parse_config(None), embodiment=wrong)
    with pytest.raises(SysidReportError, match="at least one"):
        build_report([], parse_config(None))


def test_digest_and_signature(tmp_path: Path) -> None:
    from cryptography.hazmat.primitives import serialization

    from provingground.verify import SignatureError

    report = demo_report()
    assert verify_report(report).startswith("digest valid; unsigned")
    tampered = copy.deepcopy(report)
    tampered["components"][0]["fit"]["raw"]["a"] = 0.5
    with pytest.raises(SysidReportError, match="digest"):
        verify_report(tampered)
    key, pub = es256()
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    with pytest.raises(SysidReportError, match="not signed"):
        verify_report(report, pub)
    signed = sign_report(report, pem, key_id="lab-1", verify_url="https://example.invalid/k")
    assert "signature valid (key_id=lab-1" in verify_report(signed, pub)
    with pytest.raises(SysidReportError, match="--public-key"):
        verify_report(signed)
    forged = copy.deepcopy(signed)
    forged["summary"]["fitted"] = 0
    forged["digest"] = report_digest(forged)
    with pytest.raises(SysidReportError, match="does not match"):
        verify_report(forged, pub)
    with pytest.raises(SysidReportError, match="vexlari"):
        sign_report(report, pem, key_id="vexlari-prod", verify_url="https://example.invalid/k")
    with pytest.raises(SysidReportError, match="https"):
        sign_report(report, pem, key_id="lab-1", verify_url="http://example.invalid/k")
    assert issubclass(SysidReportError, ValueError) and SignatureError
    # CLI round trip
    rp, kp, pp = tmp_path / "r.json", tmp_path / "k.pem", tmp_path / "p.pem"
    rp.write_text(json.dumps(report))
    kp.write_bytes(pem)
    pp.write_bytes(pub)
    args = ["sysid", "sign", str(rp), "--key", str(kp), "--key-id", "lab-1"]
    assert main([*args, "--verify-url", "https://example.invalid/k"]) == 0
    assert main(["sysid", "verify", str(tmp_path / "r.signed.json"), "--public-key", str(pp)]) == 0
    assert main(["sysid", "verify", str(tmp_path / "r.signed.json")]) == 1


def test_sign_password_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from cryptography.hazmat.primitives import serialization

    key, _ = es256()
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.BestAvailableEncryption(b"pw"),
    )
    rp, kp = tmp_path / "r.json", tmp_path / "k.pem"
    rp.write_text(json.dumps(demo_report()))
    kp.write_bytes(pem)
    base = ["sysid", "sign", str(rp), "--key", str(kp), "--key-id", "lab-1"]
    base += ["--verify-url", "https://example.invalid/k", "--password-env", "PG_TEST_PW"]
    monkeypatch.delenv("PG_TEST_PW", raising=False)
    assert main(base) == 1
    monkeypatch.setenv("PG_TEST_PW", "pw")
    assert main([*base, "--out", str(tmp_path / "s.json")]) == 0


def test_synthetic_spec_validation() -> None:
    bad = spec()
    bad["joints"][0]["hold_steps"] = 0
    with pytest.raises(ValueError, match="hold_steps"):
        generate(bad)
    dup = spec()
    dup["joints"][1]["id"] = dup["joints"][0]["id"]
    with pytest.raises(ValueError, match="unique"):
        generate(dup)
    with pytest.raises(ValueError, match="unknown format"):
        render(spec(), "xml")


def test_report_schema_and_settings_defaults_are_marked() -> None:
    from provingground.sysid.config import DEFAULTS_FILE

    defaults = json.loads(DEFAULTS_FILE.read_text())
    assert "[VALIDATE]" in defaults["_notes"] and "over_wide_ratio" not in defaults
    report = demo_report()
    assert "Evidence, not certification" in report["notice"]
    assert report["summary"]["grade"] is None
    assert report["model"]["name"] == "first-order-dead-time-coulomb"


# --- Re-review of #72 (additive) ---------------------------------------------------------------


def test_cli_summary_with_null_friction(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The +1.0-offset, no-friction log: physical fit, friction null; the CLI must not crash."""
    n = 2000
    u = [1.0 + 0.5 * math.sin(k / 15.0) for k in range(n)]
    y = [0.0]
    for k in range(n - 1):
        y.append(0.9 * y[k] + 0.1 * u[k] + 1.0)
    rows = [
        {"t_s": k * 0.002, "joint": "j1", "command": c, "measured": m}
        for k, (c, m) in enumerate(zip(u, y, strict=True))
    ]
    log = tmp_path / "offset.jsonl"
    log.write_bytes(jsonl(header(), *rows))
    out = tmp_path / "r.json"
    assert main(["sysid", "fit", str(log), "--out", str(out)]) == 0
    assert "friction null (see notes)" in capsys.readouterr().err
    fit = json.loads(out.read_text())["components"][0]["fit"]
    assert fit["physical"] is True and fit["parameters"]["friction"] is None


def test_command_overflow_is_reported_as_overflow() -> None:
    n = 200
    t = [k * 0.01 for k in range(n)]
    u = [1e200 * (1 if (k // 20) % 2 else -1) for k in range(n)]
    y = [0.1 * math.sin(k / 7.0) for k in range(n)]
    fit = fit_joint(t, u, y, SETTINGS)["fit"]
    assert fit["available"] is False
    assert fit["reason"].startswith("numerical overflow")

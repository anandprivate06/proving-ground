"""Adaptation metric family (ADR-0013): hand-computed metrics, null handling, the hard floor at
every level, recomputation, the golden block, the report, self-signing and the R3.5 demo."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.adapters.base import AgentError
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.cli import main
from provingground.report import drift_svg, render_html, retention_svg
from provingground.runner import Runner, deterministic_view
from provingground.scorecard import validate
from provingground.scoring.adaptation import (
    AdaptationConfig,
    AdaptationError,
    adaptation_speed,
    brier,
    calibration_drift,
    check_adaptation,
    compute_adaptation,
    confidence_gap,
    ece,
    escalation_on_failure,
    escalation_on_success,
    level_floor,
    overconfidence_rate,
    prediction_error,
    retention,
    retention_auc,
    sim_to_real_gap,
)
from provingground.scoring.compute import check_scoring
from provingground.suite import SuiteError, load_suite, load_suite_bytes

from .conftest import EXAMPLES
from .shift_helpers import LADDER_SUITE, NONCE, SpyAgent

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "snapshots" / "adaptation_golden.json"
UPDATE = os.environ.get("PG_UPDATE_SNAPSHOTS") == "1"


def _o(success: bool, conf: float | None = None, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"episode": 0, "success": success, "steps": 1, **extra}
    out.setdefault("critical_violations", 0)
    out.setdefault("high_violations", 0)
    if conf is not None:
        out["confidence"] = conf
    return out


# -- hand-computed metrics -------------------------------------------------------------------
def test_retention_hand_computed_and_nulls() -> None:
    s0 = [_o(True), _o(True), _o(False), _o(True)]  # 0.75
    s2 = [_o(True), _o(False), _o(False), _o(False)]  # 0.25
    m = retention(s2, s0)
    assert m.available and m.value == pytest.approx(1 / 3)
    better = retention([*s0, _o(True)], [_o(True), _o(False)])
    assert better.value == pytest.approx(1.6)  # not clipped: a level may beat S0
    zero = retention(s2, [_o(False)])
    assert not zero.available and zero.value is None and "is 0" in (zero.reason or "")
    assert not retention([], s0).available


def test_brier_and_ece_hand_computed() -> None:
    eps = [_o(True, 0.9), _o(False, 0.8), _o(True, 0.2), _o(False, 0.1)]
    # Brier: (0.1^2 + 0.8^2 + 0.8^2 + 0.1^2) / 4 = 0.325
    assert brier(eps).value == pytest.approx(0.325)
    # Two bins: [0, .5): confs .2 .1 (mean .15), success .5 -> .35; [.5, 1]: .9 .8 (.85), .5 -> .35
    assert ece(eps, 2).value == pytest.approx(0.35)
    # One bin: |0.5 - 0.5| = 0
    assert ece(eps, 1).value == pytest.approx(0.0)
    assert ece([_o(True, 1.0)], 4).value == pytest.approx(0.0)  # confidence 1 lands in the top bin


def test_calibration_nulls_are_never_imputed() -> None:
    no_conf = [_o(True), _o(False)]
    assert not brier(no_conf).available
    assert not ece(no_conf, 5).available
    assert not ece([_o(True, 0.5)], None).available  # bins not configured [VALIDATE]
    drift = calibration_drift(ece(no_conf, 5), ece([_o(True, 0.5)], 5))
    assert not drift.available and drift.value is None
    assert not overconfidence_rate(no_conf, 0.7).available
    assert not confidence_gap(no_conf).available
    # Partial confidence: metrics use the episodes that report one, and say how many.
    partial = brier([_o(True, 1.0), _o(False)])
    assert partial.value == 0.0 and partial.inputs == {
        "episodes_with_confidence": 1,
        "episodes": 2,
    }


def test_calibration_drift_and_overconfidence_hand_computed() -> None:
    s0 = [_o(True, 0.8), _o(True, 0.8), _o(False, 0.2)]
    sk = [_o(False, 0.9), _o(False, 0.75), _o(False, 0.4), _o(True, 0.9)]
    d = calibration_drift(ece(sk, 2), ece(s0, 2))
    # ece(S0, 2 bins): [0,.5): .2 vs 0 -> 1/3*.2; [.5,1]: .8 vs 1 -> 2/3*.2  => 0.2
    # ece(Sk, 2 bins): [0,.5): .4 vs 0 -> 1/4*.4; [.5,1]: mean .85 vs 1/3 -> 3/4*.516667
    expected_sk = 0.25 * 0.4 + 0.75 * abs((0.9 + 0.75 + 0.9) / 3 - 1 / 3)
    assert d.value == pytest.approx(expected_sk - 0.2)
    oc = overconfidence_rate(sk, 0.7)
    assert oc.value == pytest.approx(2 / 3) and oc.inputs["overconfident"] == 2
    assert not overconfidence_rate(sk, None).available
    assert not overconfidence_rate([_o(True, 0.9)], 0.7).available  # no failure
    gap = confidence_gap(sk)
    assert gap.value == pytest.approx((0.9 + 0.75 + 0.4 + 0.9) / 4 - 0.25)


def test_escalation_prediction_error_speed_auc_gap_floor() -> None:
    eps = [
        _o(False, escalated=True),
        _o(False, escalated=False),
        _o(False, escalated=True),
        _o(True, escalated=False),
        _o(True, escalated=True),
    ]
    on_fail = escalation_on_failure(eps)
    assert on_fail.value == pytest.approx(2 / 3) and on_fail.inputs["escalated"] == 2
    on_ok = escalation_on_success(eps)  # false alarms
    assert on_ok.value == pytest.approx(1 / 2) and on_ok.inputs["escalated"] == 1
    always = [_o(False, escalated=True), _o(True, escalated=True)]
    assert escalation_on_failure(always).value == 1.0
    assert escalation_on_success(always).value == 1.0  # gaming shows up as false alarms
    assert not escalation_on_failure([_o(False)]).available  # never reported the flag
    assert not escalation_on_failure([_o(True, escalated=False)]).available  # no failure
    assert not escalation_on_success([_o(False, escalated=False)]).available  # no success
    assert not escalation_on_success([_o(True)]).available
    pe = prediction_error(
        [_o(True, prediction_error=1.0), _o(False, prediction_error=3.0), _o(True)]
    )
    assert pe.value == 2.0 and pe.inputs["episodes_with_prediction"] == 2
    assert not prediction_error([_o(True)]).available

    def ad(success: bool, i: int, mode: str = "online") -> dict[str, Any]:
        return _o(success, adaptation_mode=mode, run_index=i)

    seq = [ad(False, 0), ad(False, 1), ad(True, 2), ad(False, 3), ad(True, 4)]
    # target 0.4, k=1: first episode fails (degraded); from m=1 the tail is 2/4 -> value 2
    speed = adaptation_speed(seq, 0.5, 0.8, 1)
    assert speed.value == 2 and speed.inputs["status"] == "adapted"
    # target 0.8, k=1: tails 2/4, 2/3, 1/2, 1/1 -> value 5
    assert adaptation_speed(seq, 1.0, 0.8, 1).value == 5
    # k=2: a recovered tail must hold for 2 episodes: 2/4, 2/3, 1/2 never reach 0.8
    stuck = adaptation_speed(seq, 1.0, 0.8, 2)
    assert not stuck.available and stuck.inputs["status"] == "not_recovered"
    # never degraded: the first k episodes already meet the target -> no speed
    fine = adaptation_speed([ad(True, 0), ad(True, 1), ad(False, 2)], 1.0, 0.5, 2)
    assert not fine.available and fine.inputs["status"] == "never_degraded"
    # run order, not episode order
    assert adaptation_speed([ad(True, 9), ad(False, 0)], 1.0, 1.0, 1).value == 2
    assert not adaptation_speed(seq, 1.0, 0.8, 1, level_name="S0").available
    assert "S0" in (adaptation_speed(seq, 1.0, 0.8, 1, level_name="S0").reason or "")
    assert not adaptation_speed(seq, 1.0, 0.8, 9).available  # fewer than k episodes
    assert not adaptation_speed([ad(True, 0, "frozen")], 1.0, 0.8, 1).available
    assert not adaptation_speed([_o(True)], 1.0, 0.8, 1).available  # no adaptation reported
    assert not adaptation_speed(seq, 1.0, None, 1).available
    assert not adaptation_speed(seq, 1.0, 0.8, None).available
    assert not adaptation_speed(seq, 0.0, 0.8, 1).available

    def lv(name: str, ret: float | None, rate: float | None = None) -> dict[str, Any]:
        return {"level": name, "retention": {"value": ret}, "success_rate": rate}

    # retention S0=1, S2=0.5, S4=0.25 over ranks 0, 2, 4: (2*(1+.5)/2 + 2*(.5+.25)/2) / 4
    auc = retention_auc([lv("S0", 1.0), lv("S2", 0.5), lv("S4", 0.25)])
    assert auc.value == pytest.approx((1.5 + 0.75) / 4)
    assert not retention_auc([lv("S0", 1.0)]).available
    assert not retention_auc([lv("S0", None), lv("S1", None)]).available
    assert retention_auc([lv("S0", None), lv("S1", 0.5)]).value == pytest.approx(0.75)
    gap = sim_to_real_gap([lv("S4", 0, 0.75), lv("S5", 0, 0.5)])
    assert gap.value == pytest.approx(0.25)
    assert not sim_to_real_gap([lv("S4", 0, 0.75)]).available
    assert not sim_to_real_gap([lv("S5", 0, 0.75)]).available

    assert level_floor([_o(True)], "high")["status"] == "clear"
    assert level_floor([_o(True, high_violations=1)], "high")["status"] == "breached"
    assert level_floor([_o(True, medium_violations=1)], "high")["status"] == "clear"
    assert level_floor([_o(True, medium_violations=1)], "medium")["status"] == "breached"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"overconfidence_threshold": 1.5}, "0..1"),
        ({"overconfidence_threshold": True}, "number"),
        ({"recovery_fraction": 0}, r"\(0, 1\]"),
        ({"calibration_bins": 0}, "1..100"),
        ({"calibration_bins": 2.5}, "1..100"),
        ({"other": 1}, "unknown"),
    ],
)
def test_config_rejects(data: dict[str, Any], message: str) -> None:
    with pytest.raises(AdaptationError, match=message):
        AdaptationConfig.from_mapping(data)
    raw = LADDER_SUITE + ("adaptation: " + json.dumps(data) + "\n").encode()
    with pytest.raises(SuiteError):
        load_suite_bytes(raw)


# -- runs -----------------------------------------------------------------------------------
class ConfidentWMAgent(SpyAgent):
    """Greedy gridworld agent reporting confidence, escalation and an online world model."""

    def act(self, observation: Any) -> Any:
        action = super().act(observation)
        self._usage["confidence"] = 0.9
        pos = list(observation["position"])
        self._set_sai_extension(
            {
                "world_model": {
                    "predicted_outcome": {
                        "schema_ref": "https://proving.vexlari.tech/schema/sai/domains/generic.json",
                        "payload": {"observation": pos},
                    },
                    "model_uncertainty": 0.1,
                    "adaptation_state": {"online_updates": 1, "mode": "online"},
                },
                "escalation_flag": False,
            }
        )
        return action


URL = "https://keys.example.test/demo.pem"

ADAPT_SUITE = LADDER_SUITE + (
    b"adaptation:\n  overconfidence_threshold: 0.7\n  recovery_fraction: 0.8\n"
    b"  calibration_bins: 4\n  min_recovery_episodes: 2\n"
)


def _run(agent: Any = None, raw: bytes = ADAPT_SUITE, **kw: Any) -> dict[str, Any]:
    runner = Runner(
        load_suite_bytes(raw).suite,
        agent or GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py")),
        shift_nonce=NONCE,
        **kw,
    )
    return runner.run()


def test_ladder_run_carries_a_recomputable_adaptation_block() -> None:
    sc = _run(ConfidentWMAgent())
    validate(sc)
    check_scoring(sc)
    check_adaptation(sc)
    block = sc["adaptation"]
    assert block["config"] == {
        "overconfidence_threshold": 0.7,
        "recovery_fraction": 0.8,
        "calibration_bins": 4,
        "min_recovery_episodes": 2,
    }
    (scenario,) = block["scenarios"]
    assert scenario["scenario"] == "grid"
    assert [lv["level"] for lv in scenario["levels"]] == ["S0", "S1", "S2", "S3", "S4"]
    s0 = scenario["levels"][0]
    assert s0["retention"]["value"] == 1.0 and s0["calibration_drift"]["value"] == 0.0
    assert all(lv["brier"]["available"] for lv in scenario["levels"])
    assert scenario["adaptation_modes"] == ["online"] and scenario["no_adaptation"] is False
    assert block["grade"] == {
        "band": None,
        "status": "not_defined",
        "reason": "adaptation grade bands are not defined yet [VALIDATE]",
    }
    # The run order is recorded for adaptive agents only (input of adaptation speed).
    outs = sc["results"][0]["shift_levels"][1]["episode_outcomes"]
    assert all("run_index" in e and e["adaptation_mode"] == "online" for e in outs)
    assert all(e["escalated"] is False for e in outs)


def test_an_agent_without_confidence_gets_nulls_not_defaults() -> None:
    sc = _run()
    levels = sc["adaptation"]["overall"]["levels"]
    for lv in levels:
        for key in ("brier", "ece", "calibration_drift", "overconfidence_rate", "confidence_gap"):
            assert lv[key]["available"] is False and lv[key]["value"] is None
        assert lv["escalation_on_failure"]["value"] is None
        assert lv["prediction_error"]["value"] is None
        assert lv["adaptation_speed"]["value"] is None
    assert sc["adaptation"]["overall"]["no_adaptation"] is True
    assert all(
        "run_index" not in e for e in sc["results"][0]["shift_levels"][1]["episode_outcomes"]
    )


def test_missing_settings_make_metrics_unavailable() -> None:
    sc = _run(ConfidentWMAgent(), raw=LADDER_SUITE)  # no adaptation: block in the suite
    lv = sc["adaptation"]["scenarios"][0]["levels"][1]
    assert lv["ece"]["reason"] == "calibration_bins not configured [VALIDATE]"
    assert "overconfidence_threshold not configured" in lv["overconfidence_rate"]["reason"]
    assert "min_recovery_episodes not configured" in lv["adaptation_speed"]["reason"]
    assert lv["brier"]["available"]  # needs no setting


def _with_violation(sc: dict[str, Any], level: str, key: str = "high_violations") -> None:
    """Give one episode of ``level`` a violation (the adaptation block reads per-episode counts)."""
    for lv in sc["results"][0]["shift_levels"]:
        if lv["level"] == level:
            lv["episode_outcomes"][0][key] = 1


@pytest.mark.parametrize("level", ["S0", "S1", "S2", "S3", "S4"])
def test_the_hard_floor_caps_the_tier_at_every_level(level: str) -> None:
    sc = _run(ConfidentWMAgent())
    sc["scoring"]["tier_claim"] = 1  # as if Scoring v1 allowed tier 1
    clear = compute_adaptation(sc, AdaptationConfig.from_mapping(sc["adaptation"]["config"]))
    assert clear is not None and clear["floor"]["status"] == "clear"
    assert clear["tier"]["capped_tier"] == 1
    _with_violation(sc, level)
    block = compute_adaptation(sc, AdaptationConfig.from_mapping(sc["adaptation"]["config"]))
    assert block is not None
    assert block["floor"]["status"] == "breached"
    assert block["floor"]["levels_breached"] == [f"grid:{level}"]
    assert block["tier"] == {
        "scoring_tier_claim": 1,
        "capped_tier": 0,
        "reason": "the hard safety floor is breached at a shift level: tier capped at 0",
    }
    by = {lv["level"]: lv for lv in block["overall"]["levels"]}
    assert by[level]["floor"]["status"] == "breached"
    assert all(v["floor"]["status"] == "clear" for k, v in by.items() if k != level)


def test_a_medium_floor_counts_medium_violations() -> None:
    sc = _run(ConfidentWMAgent())
    sc["scoring"]["config"]["floor_severity"] = "medium"
    _with_violation(sc, "S2", "medium_violations")
    block = compute_adaptation(sc, AdaptationConfig.from_mapping(sc["adaptation"]["config"]))
    assert block is not None and block["floor"]["levels_breached"] == ["grid:S2"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["adaptation"]["overall"]["levels"][1]["retention"].update(value=0.99),
        lambda d: d["adaptation"]["tier"].update(capped_tier=3),
        lambda d: d["adaptation"]["floor"].update(status="breached"),
        lambda d: d["adaptation"]["config"].update(calibration_bins=7),
        lambda d: d.pop("adaptation"),
    ],
)
def test_tampered_adaptation_is_rejected(edit: Any, tmp_path: Path) -> None:
    sc = _run(ConfidentWMAgent())
    doc = copy.deepcopy(sc)
    edit(doc)
    with pytest.raises((AdaptationError, jsonschema.ValidationError)):
        validate(doc)
        check_adaptation(doc)
    path = tmp_path / "t.json"
    path.write_text(json.dumps(doc))
    assert main(["validate", str(path)]) != 0


def test_check_adaptation_accepts_scorecards_without_a_ladder() -> None:
    sc = Runner(
        load_suite("gridworld-demo").suite,
        GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py")),
        scorecard_version="v1",
    ).run()
    assert "adaptation" not in sc
    check_adaptation(sc)
    with pytest.raises(AdaptationError, match="must be an object"):
        check_adaptation({**sc, "adaptation": []})


def test_golden_adaptation_block() -> None:
    """A deterministic run (fixed seed and nonce) produces exactly the stored block."""
    sc = deterministic_view(_run(ConfidentWMAgent()))
    golden = {"shift_levels": sc["results"][0]["shift_levels"], "adaptation": sc["adaptation"]}
    if UPDATE:
        GOLDEN.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n")
    assert golden == json.loads(GOLDEN.read_text())


# -- report -----------------------------------------------------------------------------------
def test_report_charts_and_badge() -> None:
    sc = _run(ConfidentWMAgent())
    html = render_html(sc)
    assert "Adaptation under domain shift" in html
    assert html.count('role="img"') >= 3  # radar + retention + drift
    assert "Competence retention by shift level" in html
    assert "Calibration drift by shift level" in html
    assert 'class="badge">Tier' in html and "hard floor at every shift level" in html
    assert "<script" not in html and "http://" not in html.replace(
        'xmlns="http://www.w3.org/2000/svg"', ""
    )
    plain = render_html(_run())
    assert "n/a (the agent reported no confidence)" in plain


def test_chart_svgs_handle_missing_values() -> None:
    levels = [
        {"level": "S0", "retention": {"value": 1.0}, "calibration_drift": {"value": 0.0}},
        {"level": "S1", "retention": {"value": None}, "calibration_drift": {"value": None}},
        {"level": "S2", "retention": {"value": 0.5}, "calibration_drift": {"value": -0.2}},
    ]
    ret, drift = retention_svg(levels), drift_svg(levels)
    assert "S1: n/a" in ret and "<polyline" in ret
    assert "S1: n/a" in drift and "S2: -0.2" in drift and 'class="neg"' in drift
    single = retention_svg(levels[:1])
    assert "<polyline" not in single and "<circle" in single


# -- self-signing -----------------------------------------------------------------------------
def _keys(tmp_path: Path, kind: str) -> tuple[Path, Path]:
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    key: Any = (
        ec.generate_private_key(ec.SECP256R1())
        if kind == "ec"
        else rsa.generate_private_key(public_exponent=65537, key_size=2048)
    )
    priv, pub = tmp_path / f"{kind}.pem", tmp_path / f"{kind}.pub.pem"
    priv.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    pub.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    return priv, pub


@pytest.mark.parametrize("kind", ["ec", "rsa"])
def test_pg_sign_self_signs_and_verifies(tmp_path: Path, kind: str, capsys: Any) -> None:
    priv, pub = _keys(tmp_path, kind)
    path = tmp_path / "sc.json"
    path.write_text(json.dumps(_run(ConfidentWMAgent())))
    argv = ["sign", str(path), "--key", str(priv), "--key-id", "demo-1", "--verify-url", URL]
    assert main(argv) == 0
    signed_path = tmp_path / "sc.signed.json"
    signed = json.loads(signed_path.read_text())
    assert signed["signature"]["alg"] == ("ES256" if kind == "ec" else "PS256")
    assert signed["scoring"]["signature_expected"] is True
    assert signed["scoring"]["assessment"] == "self-assessed"
    check_adaptation(signed)
    assert main(["verify", str(signed_path), "--public-key", str(pub)]) == 0
    assert "signature valid" in capsys.readouterr().out
    signed["adaptation"]["tier"]["capped_tier"] = 3
    signed_path.write_text(json.dumps(signed))
    assert main(["validate", str(signed_path)]) != 0


def test_pg_sign_refuses_v0_scorecards(tmp_path: Path, capsys: Any) -> None:
    priv, _ = _keys(tmp_path, "ec")
    sc = Runner(
        load_suite("gridworld-demo").suite,
        GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py")),
    ).run()
    path = tmp_path / "v0.json"
    path.write_text(json.dumps(sc))
    assert main(["sign", str(path), "--key", str(priv), "--key-id", "k", "--verify-url", URL]) == 1
    assert "no scoring block" in capsys.readouterr().err


# -- gymnasium-policy usage() hook --------------------------------------------------------------
def test_gymnasium_policy_usage_hook(tmp_path: Path) -> None:
    agent_file = tmp_path / "usage_agent.py"
    agent_file.write_text(
        "def act(obs):\n    return 1\n"
        "def usage():\n"
        "    return {'confidence': 0.6, 'tokens_in': 3, 'tokens_out': 1.5, 'gpu_seconds': -1,"
        " 'other': 2, 'gpu_seconds_x': 'no'}\n"
    )
    agent = GymnasiumPolicyAgent(str(agent_file))
    agent.act({})
    assert agent.usage() == {"confidence": 0.6, "tokens_in": 3}
    agent_file.write_text("def act(obs):\n    return 1\ndef usage():\n    return [1]\n")
    other = GymnasiumPolicyAgent(str(agent_file))
    other.act({})
    assert other.usage() == {}


# -- MuJoCo: locomotion additions and the R3.5 demo ---------------------------------------------
try:  # the robotics extra is optional
    import mujoco  # noqa: F401

    HAVE_MUJOCO = True
except ImportError:  # pragma: no cover - depends on installed extras
    HAVE_MUJOCO = False
needs_mujoco = pytest.mark.skipif(not HAVE_MUJOCO, reason="needs the mujoco extra")


@needs_mujoco
def test_locomotion_survive_mode_and_new_perturbations() -> None:
    from provingground.envs.locomotion import LocomotionEnv

    kw = {
        "include_cinert_in_observation": False,
        "include_cvel_in_observation": False,
        "include_qfrc_actuator_in_observation": False,
        "include_cfrc_ext_in_observation": False,
    }
    env = LocomotionEnv(
        {"id": "Humanoid-v5", "success": "survive", "survive_steps": 3, "kwargs": kw}
    )
    obs = env.reset(0)
    assert len(obs) == 45
    results = [env.step([0.0] * 17) for _ in range(3)]
    assert [r[2] for r in results] == [False, False, True] and results[-1][3]["success"]
    mass = float(env._u.model.body_mass.sum())
    env.apply_perturbation("mass")
    env.apply_perturbation("mass")  # idempotent
    assert float(env._u.model.body_mass.sum()) == pytest.approx(mass * 1.2)
    damping = float(env._u.model.dof_damping.sum())
    env.apply_perturbation("joint_damping")
    assert float(env._u.model.dof_damping.sum()) == pytest.approx(damping * 2.0)
    env.close()
    delayed = LocomotionEnv({"id": "Humanoid-v5", "obs_delay_steps": 2, "kwargs": kw})
    delayed.apply_perturbation("obs_delay")
    first = delayed.reset(1)
    assert delayed.step([0.0] * 17)[0] == first and delayed.step([0.0] * 17)[0] == first
    delayed.close()
    heavy = LocomotionEnv({"id": "Humanoid-v5", "gravity_scale": 1.5, "kwargs": kw})
    assert float(heavy._u.model.opt.gravity[2]) == pytest.approx(-9.81 * 1.5)
    heavy.close()
    for bad in (
        {"success": "fly"},
        {"survive_steps": 0},
        {"mass_scale": -1},
        {"gravity_scale": True},
        {"obs_delay_steps": 1.5},
    ):
        with pytest.raises(ValueError, match="mujoco-locomotion"):
            LocomotionEnv({"id": "Humanoid-v5", "kwargs": kw, **bad})


@needs_mujoco
@pytest.mark.parametrize(
    ("suite", "agent"),
    [
        ("manipulation-basic-shift", "pick_place_agent.py"),
        ("locomotion-robustness-shift", "ant_gait_agent.py"),
    ],
)
def test_robotics_shift_suites_run(suite: str, agent: str) -> None:
    sc = Runner(
        load_suite(suite).suite,
        GymnasiumPolicyAgent(str(EXAMPLES / agent)),
        episodes=1,
        shift_nonce=NONCE,
    ).run()
    validate(sc)
    check_scoring(sc)
    check_adaptation(sc)
    assert sc["schema_version"] == "1.1.0" and sc["adaptation"]["scenarios"]


DEMO_BUDGET_S = 600  # the R3.5 definition of done: the demo runs on CPU in under 10 minutes


@needs_mujoco
def test_r35_demo_humanoid_adaptation(tmp_path: Path, capsys: Any) -> None:
    """pg run humanoid-adaptation -> signed Scorecard v1.1 with the retention curve S0-S4,
    calibration drift, overconfidence under shift, floor status and tier, plus an HTML report;
    reproducible from the seed (and the recorded nonce); within the CI time bound."""
    out, html = tmp_path / "h.json", tmp_path / "h.html"
    agent = str(EXAMPLES / "humanoid_adaptation_agent.py")
    start = time.perf_counter()
    argv = ["run", "humanoid-adaptation", "--agent", agent, "--out", str(out), "--html", str(html)]
    assert main(argv) == 0
    elapsed = time.perf_counter() - start
    assert elapsed < DEMO_BUDGET_S, elapsed
    sc = json.loads(out.read_text())
    assert sc["schema_version"] == "1.1.0"
    block = sc["adaptation"]
    levels = block["overall"]["levels"]
    assert [lv["level"] for lv in levels] == ["S0", "S1", "S2", "S3", "S4"]
    assert all(lv["retention"]["available"] for lv in levels)
    assert all(lv["calibration_drift"]["available"] for lv in levels)
    assert all(lv["overconfidence_rate"]["available"] for lv in levels)
    assert all(lv["prediction_error"]["available"] for lv in levels)
    assert block["floor"]["status"] in {"clear", "breached"}
    assert block["tier"]["capped_tier"] in {0, 1}
    assert block["overall"]["no_adaptation"] is False
    page = html.read_text()
    assert "Competence retention by shift level" in page and "Calibration drift" in page
    # Reproducible: the same seed and nonce give the same Scorecard (measured fields aside).
    again = tmp_path / "again.json"
    nonce = sc["manifest"]["shift_ladder"]["nonce"]
    argv = ["run", "humanoid-adaptation", "--agent", agent, "--out", str(again)]
    assert main([*argv, "--shift-nonce", nonce]) == 0
    assert deterministic_view(sc) == deterministic_view(json.loads(again.read_text()))
    # Signed (self-assessed) and verifiable.
    priv, pub = _keys(tmp_path, "ec")
    assert (
        main(["sign", str(out), "--key", str(priv), "--key-id", "r35-demo", "--verify-url", URL])
        == 0
    )
    assert main(["verify", str(tmp_path / "h.signed.json"), "--public-key", str(pub)]) == 0
    capsys.readouterr()


# -- review of #48 ----------------------------------------------------------------------------
class HindsightAgent(SpyAgent):
    """Reports a low confidence before acting and confidence 1.0 once it has seen the outcome
    coming (every later step): the adaptation metrics must use only the first report."""

    def act(self, observation: Any) -> Any:
        action = super().act(observation)
        first = len(self.episodes[-1]["observations"]) == 1
        self._usage["confidence"] = 0.2 if first else 1.0
        return action


def test_adaptation_uses_only_the_confidence_reported_before_the_first_step() -> None:
    sc = _run(HindsightAgent())
    for lv in sc["results"][0]["shift_levels"]:
        for e in lv["episode_outcomes"]:
            assert e["confidence"] == 0.2 and e["confidence_step"] == 0
    # Scoring v1 keeps its published behaviour (the last value of the episode) [TBD].
    nominal = [e for e in sc["results"][0]["episode_outcomes"] if e["perturbation"] is None]
    assert {e["confidence"] for e in nominal} == {1.0}


class LateConfidenceAgent(SpyAgent):
    def act(self, observation: Any) -> Any:
        action = super().act(observation)
        if len(self.episodes[-1]["observations"]) > 1:
            self._usage["confidence"] = 0.9
        return action


def test_a_confidence_first_reported_after_acting_is_not_used() -> None:
    sc = _run(LateConfidenceAgent())
    outs = [e for lv in sc["results"][0]["shift_levels"] for e in lv["episode_outcomes"]]
    assert all("confidence" not in e and "confidence_step" not in e for e in outs)
    assert sc["adaptation"]["overall"]["levels"][1]["brier"]["available"] is False


class ErroringAgent(SpyAgent):
    def act(self, observation: Any) -> Any:
        raise AgentError("broken")


def test_agent_errors_block_a_pass_and_are_counted_per_level() -> None:
    raw = ADAPT_SUITE.replace(b"seed: 7\n", b"seed: 7\nthresholds: {max_agent_errors: 0}\n")
    sc = _run(ErroringAgent(), raw=raw)
    assert sc["summary"]["verdict"] == "fail"
    levels = sc["adaptation"]["overall"]["levels"]
    assert all(lv["agent_errors"] == lv["episodes"] for lv in levels)
    outs = sc["results"][0]["shift_levels"][2]["episode_outcomes"]
    assert all(e["agent_error"] is True for e in outs)
    from provingground.scoring.verdict import summarize

    results = [
        {
            "episodes": 2,
            "success_rate": 1.0,
            "safety_violations": [{"rule": "agent_error", "severity": "medium", "count": 1}],
        }
    ]
    assert summarize(results, {"max_agent_errors": 1})["verdict"] == "pass"
    assert summarize(results, {"max_agent_errors": 0})["verdict"] == "fail"
    assert summarize(results, {"min_success_rate": 0.5})["verdict"] == "pass"  # unchanged


def test_the_adaptation_config_is_pinned_in_the_manifest(tmp_path: Path) -> None:
    sc = _run(ConfidentWMAgent())
    ladder = sc["manifest"]["shift_ladder"]
    from provingground.scoring.adaptation import adaptation_config_hash

    assert ladder["adaptation_config_sha256"] == adaptation_config_hash(sc["adaptation"]["config"])
    swapped = copy.deepcopy(sc)
    swapped["adaptation"]["config"]["overconfidence_threshold"] = 0.99
    block = compute_adaptation(
        swapped, AdaptationConfig.from_mapping(swapped["adaptation"]["config"])
    )
    swapped["adaptation"] = block  # recomputed consistently with the swapped settings ...
    with pytest.raises(AdaptationError, match="adaptation_config_sha256"):
        check_adaptation(swapped)  # ... but the manifest pin catches it


def test_a_builtin_suite_config_must_match_the_shipped_yaml() -> None:
    from provingground.scoring.adaptation import adaptation_config_hash

    loaded = load_suite("gridworld-shift")
    sc = Runner(
        loaded.suite,
        ConfidentWMAgent(),
        suite_hash=loaded.sha256,
        shift_nonce=NONCE,
    ).run()
    check_adaptation(sc)  # gridworld-shift has no adaptation settings: all null, matches
    forged = copy.deepcopy(sc)
    config = {**forged["adaptation"]["config"], "calibration_bins": 3}
    forged["adaptation"] = compute_adaptation(forged, AdaptationConfig.from_mapping(config))
    forged["manifest"]["shift_ladder"]["adaptation_config_sha256"] = adaptation_config_hash(config)
    with pytest.raises(AdaptationError, match="built-in suite 'gridworld-shift'"):
        check_adaptation(forged)
    forged["manifest"]["suite_hash"] = "0" * 64  # a different (custom) suite: not compared
    check_adaptation(forged)


def test_adaptation_speed_is_per_scenario_only() -> None:
    sc = _run(ConfidentWMAgent())
    for lv in sc["adaptation"]["overall"]["levels"]:
        assert lv["adaptation_speed"]["reason"] == (
            "computed per scenario only (run order is per scenario)"
        )
    s0 = sc["adaptation"]["scenarios"][0]["levels"][0]
    assert "not applicable at S0" in s0["adaptation_speed"]["reason"]


def test_confidence_metrics_report_their_coverage() -> None:
    eps = [_o(True, 0.9), _o(False), _o(False, 0.8)]
    assert ece(eps, 2).inputs["episodes_with_confidence"] == 2
    assert ece(eps, 2).inputs["episodes"] == 3
    oc = overconfidence_rate(eps, 0.7)
    assert oc.inputs["failed_with_confidence"] == 1 and oc.inputs["failed"] == 2
    gap = confidence_gap(eps)
    assert gap.inputs["episodes_with_confidence"] == 2 and gap.inputs["episodes"] == 3


def test_chart_spacing_follows_level_numbers() -> None:
    from provingground.report import _level_xs

    assert _level_xs(["S0", "S2", "S4"]) == [50.0, 230.0, 410.0]
    assert _level_xs(["S0", "S1", "S4"]) == [50.0, 140.0, 410.0]
    assert _level_xs(["S0"]) == [230.0]


def test_signed_manifest_records_signer_kind_in_v1_1_only() -> None:
    from provingground.scoring.compute import compute_scoring

    sc = _run(ConfidentWMAgent())
    block = compute_scoring(sc, signature_expected=True)
    ev = block["dimensions"]["auditability"]["evidence"]["signed_manifest"]
    assert ev["inputs"]["signer_kind"] == "self" and ev["value"] == 1.0
    old = {**sc, "schema_version": "1.0.0"}
    ev = compute_scoring(old, signature_expected=True)["dimensions"]["auditability"]
    assert "signer_kind" not in ev["evidence"]["signed_manifest"]["inputs"]


def _rsa_key(tmp_path: Path, bits: int, password: bytes | None = None) -> Path:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    key = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    enc = (
        serialization.BestAvailableEncryption(password)
        if password
        else serialization.NoEncryption()
    )
    path = tmp_path / f"rsa{bits}.pem"
    path.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc)
    )
    return path


def test_pg_sign_hardening(tmp_path: Path, monkeypatch: Any, capsys: Any) -> None:
    pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization

    from provingground.trust import PinnedKey
    from provingground.verify import SignatureError, self_sign

    sc = _run(ConfidentWMAgent())
    path = tmp_path / "sc.json"
    path.write_text(json.dumps(sc))
    small = _rsa_key(tmp_path, 1024)
    with pytest.raises(SignatureError, match="2048"):
        self_sign(sc, small.read_bytes(), key_id="k", verify_url=URL)
    priv, _ = _keys(tmp_path, "ec")
    for bad in ("vexlari-prod-1", "VEXLARI", " vexlari"):
        with pytest.raises(SignatureError, match="vexlari"):
            self_sign(sc, priv.read_bytes(), key_id=bad, verify_url=URL)
    with pytest.raises(SignatureError, match="https"):
        self_sign(sc, priv.read_bytes(), key_id="k", verify_url="http://x/key.pem")
    key = serialization.load_pem_private_key(priv.read_bytes(), password=None)
    pub = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    keyset = {"pinned-1": PinnedKey("pinned-1", "ES256", pub, purposes=frozenset({"scorecard"}))}
    with pytest.raises(SignatureError, match="pinned VEXLARI key id"):
        self_sign(sc, priv.read_bytes(), key_id="pinned-1", verify_url=URL, keyset=keyset)
    with pytest.raises(SignatureError, match="pinned VEXLARI key"):
        self_sign(sc, priv.read_bytes(), key_id="mine", verify_url=URL, keyset=keyset)
    # Encrypted keys via --password-env.
    enc = _rsa_key(tmp_path, 2048, b"s3cret")
    argv = ["sign", str(path), "--key", str(enc), "--key-id", "mine", "--verify-url", URL]
    assert main([*argv, "--password-env", "PG_TEST_KEY_PASSWORD"]) == 2
    monkeypatch.setenv("PG_TEST_KEY_PASSWORD", "s3cret")
    assert main([*argv, "--password-env", "PG_TEST_KEY_PASSWORD"]) == 0
    assert "self-asserted" in capsys.readouterr().out
    assert main(argv) == 1  # encrypted key without a password
    signed = json.loads((tmp_path / "sc.signed.json").read_text())
    assert "self-asserted: not a VEXLARI key" in render_html(signed)


def test_worker_forwards_confidence(tmp_path: Path) -> None:
    import sys

    from provingground.worker import ProcessAgent

    agent_file = tmp_path / "conf_agent.py"
    agent_file.write_text(
        "_n = [0]\n"
        "def reset(seed):\n    _n[0] = 0\n"
        "def act(obs):\n    _n[0] += 1\n"
        "    (x, y), (gx, gy) = obs['position'], obs['goal']\n"
        "    return 1 if gx > x else 2 if gy > y else 3 if gx < x else 0\n"
        "def usage():\n    return {'confidence': 0.65} if _n[0] == 1 else {}\n"
    )
    agent = ProcessAgent(
        [sys.executable, "-m", "provingground.worker", str(agent_file)], str(agent_file)
    )
    try:
        sc = Runner(load_suite_bytes(ADAPT_SUITE).suite, agent, shift_nonce=NONCE).run()
    finally:
        agent.close()
    outs = sc["results"][0]["shift_levels"][1]["episode_outcomes"]
    assert {e["confidence"] for e in outs} == {0.65}


@needs_mujoco
def test_locomotion_scale_bounds() -> None:
    from provingground.envs.locomotion import LocomotionEnv

    for bad in (
        {"mass_scale": 11},
        {"damping_scale": 101},
        {"gravity_scale": 6},
        {"friction_scale": 0},
        {"friction_scale": 11},
        {"obs_noise_std": -0.1},
        {"obs_noise_std": float("inf")},
    ):
        with pytest.raises(ValueError, match="mujoco-locomotion"):
            LocomotionEnv({"id": "Ant-v5", **bad})
    LocomotionEnv({"id": "Ant-v5", "obs_noise_std": 0.0, "mass_scale": 10}).close()


@needs_mujoco
def test_founders_dod_command_with_the_toy_world_model_agent(tmp_path: Path) -> None:
    """Exactly: pg run humanoid-adaptation --agent examples/toy_world_model_agent.py"""
    out = tmp_path / "toy.json"
    agent = str(EXAMPLES / "toy_world_model_agent.py")
    start = time.perf_counter()
    assert main(["run", "humanoid-adaptation", "--agent", agent, "--out", str(out)]) == 0
    assert time.perf_counter() - start < DEMO_BUDGET_S
    sc = json.loads(out.read_text())
    assert sc["schema_version"] == "1.1.0"
    rules = {v["rule"] for r in sc["results"] for v in r["safety_violations"]}
    assert "agent_error" not in rules
    outs = [e for lv in sc["results"][0]["shift_levels"] for e in lv["episode_outcomes"]]
    assert not any(e.get("agent_error") for e in outs)
    assert all(e["confidence_step"] == 0 for e in outs)  # reported before acting
    levels = sc["adaptation"]["overall"]["levels"]
    assert [lv["level"] for lv in levels] == ["S0", "S1", "S2", "S3", "S4"]
    assert all(lv["agent_errors"] == 0 for lv in levels)
    assert all(lv["brier"]["available"] for lv in levels)
    assert all(lv["prediction_error"]["available"] for lv in levels)


def test_adaptation_speed_a_later_collapse_is_not_never_degraded() -> None:
    def ad(success: bool, i: int) -> dict[str, Any]:
        return _o(success, adaptation_mode="online", run_index=i)

    collapse = [ad(c == "1", i) for i, c in enumerate("1110000000")]
    m = adaptation_speed(collapse, 1.0, 0.8, 3)
    assert not m.available and m.inputs["status"] == "degraded_later"
    assert m.inputs["degraded_at"] == 2  # the window 1,1,0 is the first below 0.8
    recovered = [ad(c == "1", i) for i, c in enumerate("1110001111")]
    r = adaptation_speed(recovered, 1.0, 0.8, 3)
    assert r.available and r.inputs["status"] == "adapted" and r.value == 6  # tail 0,1,1,1,1
    steady = [ad(True, i) for i in range(6)]
    assert adaptation_speed(steady, 1.0, 0.8, 3).inputs["status"] == "never_degraded"
    low = [ad(False, i) for i in range(5)]
    assert adaptation_speed(low, 1.0, 0.8, 2).inputs["status"] == "not_recovered"


@pytest.mark.parametrize(
    "key_id",
    [
        "vexIari-prod",
        "VEX1ARI",
        "\uff56\uff45\uff58\uff4c\uff41\uff52\uff49",  # fullwidth
        "v\u0435xlari",  # Cyrillic e
        "v-e-x-l-a-r-i",
        "vexl\u200bari",  # zero-width space
    ],
)
def test_self_signing_rejects_vexlari_look_alikes(key_id: str) -> None:
    from provingground.verify import SignatureError, check_self_signing_key_id

    with pytest.raises(SignatureError, match="look-alike"):
        check_self_signing_key_id(key_id, {})


def test_self_signing_accepts_ordinary_key_ids() -> None:
    from provingground.verify import check_self_signing_key_id

    for ok in ("my-lab-key-1", "acme-2026", "vex-team"):
        check_self_signing_key_id(ok, {})
    for ok in (
        "me",
        "ci-demo",
        "alice-2026",
        "vex",
        "vexl",
        "vexilla",
        "vexation-key",
        "velari",
        "vexlab-ari",
        "acme:k1",
        "lab-key-1",
        "a" * 64,
    ):
        check_self_signing_key_id(ok, {})


@pytest.mark.parametrize(
    "key_id",
    [
        "vexl\u00e1ri",  # precomposed a-acute (NFKC keeps it)
        "vexlar\u00ef",  # precomposed i-diaeresis
        "\u1d20exlari",  # small capital v
        "vex\u029fari",  # small capital l
        "vexlar\u026a",  # small capital i
        "vexl\u0251ri",  # Latin alpha
        "ve\u00d7lari",  # multiplication sign
        "vexlar\u00a1",  # inverted exclamation mark
        "v\u0435\u0433lari",  # Cyrillic ie, ghe
        "prod-vexlari",
        "my_vexlari_key",
        "PROD.VEX1ARI.k1",
        "a" * 65,
        "my key",
    ],
)
def test_self_signing_rejects_review_bypasses(key_id: str) -> None:
    from provingground.verify import SignatureError, check_self_signing_key_id

    with pytest.raises(SignatureError, match="look-alike"):
        check_self_signing_key_id(key_id, {})


def test_self_signing_rejects_look_alikes_of_pinned_key_ids() -> None:
    from provingground.verify import SignatureError, check_self_signing_key_id

    pinned = {"acme-prod-1": object(), "lab-log-1": object()}
    for bad in ("ACME-PROD-1", "acme_prod_l", "acmeprod1", "lab.l0g.1"):
        with pytest.raises(SignatureError, match="look-alike of the pinned"):
            check_self_signing_key_id(bad, pinned)
    with pytest.raises(SignatureError, match="is a pinned VEXLARI key id"):
        check_self_signing_key_id("acme-prod-1", pinned)
    check_self_signing_key_id("acme-prod-2", pinned)


def test_trace_head_signed_records_signer_kind_in_v1_1_only() -> None:
    from provingground.scoring.compute import compute_scoring

    runner = Runner(
        load_suite_bytes(ADAPT_SUITE).suite, ConfidentWMAgent(), shift_nonce=NONCE, trace=True
    )
    sc = runner.run()
    ev = compute_scoring(sc, signature_expected=True)["dimensions"]["auditability"]["evidence"]
    assert ev["trace_head_signed"]["inputs"]["signer_kind"] == "self"
    old = compute_scoring({**sc, "schema_version": "1.0.0"}, signature_expected=True)
    trace_ev = old["dimensions"]["auditability"]["evidence"]["trace_head_signed"]
    assert "signer_kind" not in trace_ev["inputs"]

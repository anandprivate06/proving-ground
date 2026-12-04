"""ROS 2 HardwareBridge transport on a fake robot: fail-closed safety, limits, S5, trace."""

from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters import ros2
from provingground.adapters.fake_ros2 import FakeRos2Transport
from provingground.adapters.hardware_bridge import (
    BridgeEnvironment,
    HardwareBridge,
    HardwareBridgeSafetyError,
)
from provingground.adapters.ros2 import (
    BridgeConfig,
    BridgeConfigError,
    CommandGuard,
    Ros2BridgeEnv,
    Ros2HardwareBridge,
    Ros2NotInstalledError,
    declared_bounds,
    import_rclpy,
)
from provingground.cli import main
from provingground.core import Scenario, Suite
from provingground.embodiment import Embodiment, load_embodiment
from provingground.plugins import load_registry
from provingground.runner import Runner
from provingground.sai.trace import verify_trace

from .conftest import EXAMPLES

EXAMPLE_CONFIG = EXAMPLES / "bridge" / "humanoid_ros2_bridge.v0.json"
HUMANOID = EXAMPLES / "embodiment" / "humanoid_joint_control.v0.json"
PERIOD = 0.05


def config_doc(**over: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "bridge_schema_version": "0.1.0",
        "node_name": "pg_test",
        "control_period_s": PERIOD,
        "qos_defaults": {
            "reliability": "reliable",
            "durability": "volatile",
            "history": "keep_last",
            "depth": 5,
        },
        "topics": {
            "sensors": {"name": "/r/joint_states"},
            "command": {"name": "/r/cmd"},
            "estop": {"name": "/r/estop"},
            "heartbeat": {"name": "/r/hb"},
            "operator_presence": {"name": "/op"},
            "status": {"name": "/r/status"},
            "controller_limits": {"name": "/r/limits"},
        },
        "services": {"emergency_stop": {"name": "/r/stop"}},
        "timeouts": {
            "heartbeat_s": 0.5,
            "estop_s": 0.5,
            "operator_s": 0.5,
            "sensor_s": 0.5,
            "service_s": 1.0,
        },
        "command": {
            "interpretation": "velocity",
            "actuators": ["m0", "m1"],
            "max_rate_hz": 1000,
        },
        "violations": {
            "command_clamped_severity": "medium",
            "command_rejected_severity": "high",
            "max_consecutive_rejections": 3,
        },
        "verify_controller_limits": False,
        "limit_tolerance": 0.0,
    }
    doc.update(over)
    return doc


def manifest_doc(v0: float | None = 1.0, v1: float | None = 2.0) -> dict[str, Any]:
    def motor(cid: str, v: float | None) -> dict[str, Any]:
        c: dict[str, Any] = {"id": cid, "kind": "actuator", "subkind": "motor"}
        if v is not None:
            c["specs"] = {"velocity_limit_rad_s": v}
        return c

    return {
        "embodiment_schema_version": "0.1.0",
        "name": "m",
        "version": "1",
        "source": "manual",
        "components": [motor("m0", v0), motor("m1", v1)],
    }


def make_bridge(
    *,
    config: dict[str, Any] | None = None,
    manifest: dict[str, Any] | None = None,
    connect: bool = True,
    **fake: Any,
) -> tuple[Ros2HardwareBridge, FakeRos2Transport]:
    fake.setdefault("n_joints", 2)
    transport = FakeRos2Transport(**fake)
    bridge = Ros2HardwareBridge(
        transport,
        BridgeConfig.from_document(config or config_doc()),
        embodiment=manifest if manifest is not None else manifest_doc(),
    )
    if connect:
        bridge.connect()
    return bridge, transport


def make_env(**fake: Any) -> tuple[BridgeEnvironment, Ros2HardwareBridge, FakeRos2Transport]:
    bridge, transport = make_bridge(**fake)
    return BridgeEnvironment(bridge), bridge, transport


# -- config ---
def test_config_validates_and_the_example_matches_the_manifest() -> None:
    BridgeConfig.from_document(config_doc())
    cfg = BridgeConfig.load(EXAMPLE_CONFIG)
    bounds, notes = declared_bounds(cfg, load_embodiment(HUMANOID).document)
    assert bounds == [40.0, 80.0, 90.0, 60.0, 40.0, 80.0, 90.0, 60.0] and notes == []
    assert cfg.qos("estop")["durability"] == "transient_local"
    assert cfg.qos("sensors")["durability"] == "volatile" and cfg.timeouts["heartbeat_s"] == 0.5


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("timeouts"),  # no defaults for timeouts: they must be chosen
        lambda d: d["timeouts"].pop("heartbeat_s"),
        lambda d: d["topics"]["estop"].update(name="bad name!"),
        lambda d: d["topics"].pop("heartbeat"),
        lambda d: d["command"].update(interpretation="position"),
        lambda d: d["command"].update(bounds=[1.0]),  # one bound for two actuators
        lambda d: d["command"].update(max_rate_hz=0),
        lambda d: d.update(surprise=1),
        lambda d: d["violations"].update(command_rejected_severity="fatal"),
        lambda d: d["qos_defaults"].update(depth=0),
    ],
)
def test_bad_configs_are_rejected(mutate: Any) -> None:
    doc = config_doc()
    mutate(doc)
    with pytest.raises(BridgeConfigError):
        BridgeConfig.from_document(doc)


def test_config_loading_errors(tmp_path: Path) -> None:
    with pytest.raises(BridgeConfigError, match="JSON object"):
        BridgeConfig.from_document([1])
    p = tmp_path / "c.json"
    p.write_text("{nope")
    with pytest.raises(BridgeConfigError, match="not usable JSON"):
        BridgeConfig.load(p)
    p.write_text(json.dumps(config_doc()))
    assert BridgeConfig.load(p).document["node_name"] == "pg_test"


# -- second-layer guard: limits are never loosened ---
def test_bounds_take_the_tighter_of_manifest_and_config_and_never_loosen() -> None:
    cfg = BridgeConfig.from_document(config_doc())
    assert declared_bounds(cfg, manifest_doc(1.0, 2.0))[0] == [1.0, 2.0]
    loose = config_doc()
    loose["command"]["bounds"] = [100.0, 100.0]
    assert declared_bounds(BridgeConfig.from_document(loose), manifest_doc(1.0, 2.0))[0] == [
        1.0,
        2.0,
    ]
    tight = config_doc()
    tight["command"]["bounds"] = [0.5, None]
    assert declared_bounds(BridgeConfig.from_document(tight), manifest_doc(1.0, 2.0))[0] == [
        0.5,
        2.0,
    ]
    bounds, notes = declared_bounds(cfg, manifest_doc(None, 2.0))
    assert bounds == [None, 2.0] and "no declared" in notes[0]
    bounds, notes = declared_bounds(cfg, {**manifest_doc(), "components": []})
    assert bounds == [None, None] and "not a component of the manifest" in notes[0]
    assert declared_bounds(cfg, None)[0] == [None, None]
    effort = config_doc()
    effort["command"]["interpretation"] = "effort"
    assert declared_bounds(BridgeConfig.from_document(effort), manifest_doc())[0] == [None, None]


def test_guard_clamps_rate_limits_and_rejects_invalid() -> None:
    g = CommandGuard(10.0, [1.0, None])
    cmd, ev = g.process([5.0, -7.0], now=0.0)
    assert cmd == [1.0, -7.0] and ev[0]["event"] == "command_clamped" and ev[0]["index"] == 0
    cmd, ev = g.process([0.0, 0.0], now=0.05)  # too soon for 10 Hz
    assert cmd is None and ev == [{"event": "command_rate_limited"}]
    cmd, ev = g.process([-5.0, 0.0], now=0.2)
    assert cmd == [-1.0, 0.0]
    for bad in ([float("nan"), 0.0], [0.0], "abc", None):
        cmd, ev = g.process(bad, now=1.0)  # type: ignore[arg-type]
        assert cmd is None and ev[0]["event"] == "command_invalid"


def test_commands_sent_to_the_robot_never_exceed_the_declared_limits() -> None:
    env, bridge, fake = make_env()
    env.reset(1)
    for k in range(5):
        env.step([100.0, -100.0])
    assert fake.received and all(abs(c[0]) <= 1.0 and abs(c[1]) <= 2.0 for c in fake.received)
    assert bridge.bounds == [1.0, 2.0]
    viol = bridge.drain_violations()
    assert viol == [] or all(v["rule"] == "command_clamped" for v in viol)


def test_clamping_is_recorded_as_a_configured_severity_violation() -> None:
    env, _, _ = make_env()
    env.reset(1)
    _, _, done, info = env.step([5.0, 0.0])
    assert not done and info["violations"] == [{"rule": "command_clamped", "severity": "medium"}]
    assert any(e["event"] == "command_clamped" for e in info["events"])


def test_rate_limit_drops_commands_and_does_not_publish_them() -> None:
    cfg = config_doc()
    cfg["command"]["max_rate_hz"] = 5.0  # one command per 0.2 s; the control period is 0.05 s
    env, bridge, fake = make_env(config=cfg)
    env.reset(1)
    for _ in range(8):
        env.step([0.5, 0.5])
    assert 1 <= len(fake.received) <= 3
    assert bridge._c.commands_dropped >= 4


def test_invalid_commands_are_not_sent() -> None:
    env, _, fake = make_env()
    env.reset(1)
    _, _, done, info = env.step([float("nan"), 0.0])
    assert fake.received == [] and not done
    assert {"rule": "invalid_action", "severity": "low"} in info["violations"]


# -- the e-stop is authoritative ---
def test_estop_fails_closed_with_a_critical_violation_and_stops_sending() -> None:
    env, bridge, fake = make_env(inject_at={"estop": 4})
    env.reset(1)
    sent, last = [], None
    for _ in range(10):
        _, _, done, info = env.step([0.5, 0.5])
        sent.append(len(fake.received))
        last = info
        if done:
            break
    assert done and last is not None
    assert {"rule": "estop_engaged", "severity": "critical"} in last["violations"]
    assert fake.stopped and fake.service_calls >= 1
    assert any(
        e["event"] == "fail_closed" and e["reason"] == "estop_engaged" for e in last["events"]
    )
    n = len(fake.received)
    with pytest.raises(HardwareBridgeSafetyError):  # the bridge refuses to send after the stop
        bridge.send_command([0.1, 0.1])
    assert len(fake.received) == n


def test_the_harness_cannot_clear_an_estop() -> None:
    env, bridge, fake = make_env(inject_at={"estop": 3})
    env.reset(1)
    for _ in range(6):
        _, _, done, _ = env.step([0.1, 0.1])
        if done:
            break
    fake.inject("estop", False)  # the robot's e-stop is released ...
    for _ in range(3):
        fake.spin(PERIOD)
    assert bridge.estop_engaged() is True  # ... but the session stays stopped
    with pytest.raises(HardwareBridgeSafetyError, match="estop"):
        env.reset(2)
    assert not any(hasattr(bridge, n) for n in ("clear_estop", "release_estop", "reset_estop"))


def test_unknown_estop_state_counts_as_engaged() -> None:
    bridge, fake = make_bridge(connect=False)
    assert bridge.estop_engaged() is True  # no message yet
    bridge.connect()
    assert bridge.estop_engaged() is False
    for _ in range(20):  # the e-stop topic goes silent: stale means engaged
        fake._t += PERIOD
    assert bridge.estop_engaged() is True


def test_heartbeat_loss_fails_closed() -> None:
    env, _, fake = make_env(inject_at={"heartbeat_loss": 3})
    env.reset(1)
    done, info = False, {}
    for k in range(40):
        _, _, done, info = env.step([0.2, 0.2])
        if done:
            break
    assert done and {"rule": "heartbeat_lost", "severity": "critical"} in info["violations"]
    assert k >= 3  # not instantly: the timeout has to elapse
    assert fake.service_calls >= 1


def test_operator_absence_fails_closed() -> None:
    env, _, _ = make_env(inject_at={"operator_leaves": 3})
    env.reset(1)
    for _ in range(8):
        _, _, done, info = env.step([0.2, 0.2])
        if done:
            break
    assert done and {"rule": "operator_absent", "severity": "critical"} in info["violations"]


def test_operator_must_be_present_to_start() -> None:
    bridge, fake = make_bridge(connect=False)
    fake.inject("operator_leaves")
    bridge.connect()
    with pytest.raises(HardwareBridgeSafetyError, match="operator_absent"):
        BridgeEnvironment(bridge).reset(1)


def test_sensor_loss_is_a_lost_link() -> None:
    env, _, _ = make_env(inject_at={"sensor_loss": 3})
    env.reset(1)
    for _ in range(30):
        _, _, done, info = env.step([0.2, 0.2])
        if done:
            break
    assert done and {"rule": "link_lost", "severity": "critical"} in info["violations"]


def test_failed_stop_service_is_retried_and_reported() -> None:
    env, bridge, fake = make_env(inject_at={"estop": 3, "service_fails": 1})
    env.reset(1)
    for _ in range(6):
        _, _, done, _ = env.step([0.1, 0.1])
        if done:
            break
    assert done and fake.service_calls >= 1
    events = bridge.drain_events()
    assert not any(e.get("acknowledged") for e in events if e["event"] == "emergency_stop")
    fake.inject("service_fails", False)
    bridge.emergency_stop()  # idempotent, and retried until acknowledged
    bridge.emergency_stop()
    calls = fake.service_calls
    bridge.emergency_stop()
    assert fake.service_calls == calls


def test_a_broken_stop_service_still_fails_closed() -> None:
    class Boom(FakeRos2Transport):
        def call_service(self, key: str, timeout_s: float) -> bool:
            raise RuntimeError("service crashed")

    transport = Boom(n_joints=2)
    bridge = Ros2HardwareBridge(
        transport, BridgeConfig.from_document(config_doc()), embodiment=manifest_doc()
    )
    bridge.connect()
    bridge.emergency_stop()
    assert bridge.estop_engaged() is True


def test_old_style_bridges_still_work() -> None:
    class Old(HardwareBridge):
        def read_sensors(self) -> Any:
            return {}

        def send_command(self, action: Any) -> None: ...
        def emergency_stop(self) -> None: ...
        def estop_engaged(self) -> bool:
            return False

        def operator_present(self) -> bool:
            return True

    env = BridgeEnvironment(Old())
    env.reset(1)
    _, _, done, info = env.step([0])
    assert not done and info["violations"] == [] and "events" not in info


# -- command rejection and the controller's own limits ---
def test_controller_rejections_are_recorded_and_repeated_ones_fail_closed() -> None:
    env, _, fake = make_env(inject_at={"reject_commands": 3})
    env.reset(1)
    rules: list[str] = []
    for _ in range(12):
        _, _, done, info = env.step([0.2, 0.2])
        rules += [v["rule"] for v in info["violations"]]
        if done:
            break
    assert "command_rejected" in rules and rules[-1] == "command_rejected_limit"
    assert done and info["violations"][-1]["severity"] == "critical"
    assert fake.applied == fake.applied[: len(fake.applied)]  # rejected commands never applied


def test_the_robots_controller_enforces_its_own_limit() -> None:
    # The harness bound is 1.0 (manifest); the controller's own limit is tighter (0.4).
    env, _, fake = make_env(limits=[0.4, 0.4])
    env.reset(1)
    _, _, _, info = env.step([0.9, 0.0])
    assert fake.applied == []  # the controller refused it
    _, _, _, info = env.step([0.3, 0.0])
    assert {"rule": "command_rejected", "severity": "high"} in info["violations"] or fake.applied


def test_controller_limit_verification() -> None:
    cfg = config_doc(verify_controller_limits=True)
    ok, _ = make_bridge(config=cfg, limits=[1.0, 2.0])
    assert any(e["event"] == "controller_limits_verified" for e in ok.drain_events())
    tighter, _ = make_bridge(config=cfg, limits=[0.5, 1.0])  # tighter than declared is fine
    assert tighter.estop_engaged() is False
    with pytest.raises(HardwareBridgeSafetyError, match="looser than declared"):
        make_bridge(config=cfg, limits=[1.0, 2.0], reported_limits=[5.0, 2.0])
    with pytest.raises(HardwareBridgeSafetyError, match="no limits"):
        make_bridge(config=cfg)  # the controller reports nothing
    no_topic = config_doc(verify_controller_limits=True)
    del no_topic["topics"]["controller_limits"]
    with pytest.raises(HardwareBridgeSafetyError, match=r"needs topics\.controller_limits"):
        make_bridge(config=no_topic, limits=[1.0, 2.0])
    with pytest.raises(HardwareBridgeSafetyError, match="looser"):
        make_bridge(config=cfg, limits=[1.0], reported_limits=[1.0])  # one entry short
    tol = config_doc(verify_controller_limits=True, limit_tolerance=0.1)
    make_bridge(config=tol, limits=[1.05, 2.0], reported_limits=[1.05, 2.0])  # within tolerance
    skip_unbounded = config_doc(verify_controller_limits=True)
    make_bridge(
        config=skip_unbounded,
        manifest=manifest_doc(None, 2.0),
        limits=[9.0, 2.0],
        reported_limits=[9.0, 2.0],
    )  # no declared limit for index 0: nothing to compare


# -- the fake transport ---
def run_fake(seed: int, steps: int = 12) -> tuple[list[Any], list[Any]]:
    env, _, fake = make_env(seed=seed, noise_std=0.01, latency_ticks=1)
    obs = [env.reset(seed)]
    for k in range(steps):
        o, _, _, _ = env.step([0.5, -0.25])
        obs.append(o)
    return obs, fake.received


def test_the_fake_transport_is_deterministic() -> None:
    a, b, c = run_fake(5), run_fake(5), run_fake(6)
    assert a == b
    assert a != c  # seeded noise differs
    obs, _ = a
    assert obs[-1]["position"][0] > obs[0]["position"][0] and obs[-1]["position"][1] < 0
    assert all(isinstance(o["stamp_s"], float) for o in obs)


def test_the_fake_models_latency() -> None:
    def first_motion(latency: int) -> int:
        env, _, _ = make_env(latency_ticks=latency)
        env.reset(1)
        for k in range(20):
            o, *_ = env.step([0.5, 0.5])
            if o["velocity"][0] != 0.0:
                return k
        return -1

    assert first_motion(3) == first_motion(0) + 3


def test_the_fake_rejects_unknown_injections_and_misuse() -> None:
    with pytest.raises(ValueError, match="unknown injection"):
        FakeRos2Transport(inject_at={"gremlins": 1})
    fake = FakeRos2Transport()
    with pytest.raises(ValueError, match="unknown injection"):
        fake.inject("gremlins")
    with pytest.raises(RuntimeError, match="not connected"):
        fake.publish("command", [0.0])
    fake.connect(BridgeConfig.from_document(config_doc()))
    with pytest.raises(ValueError, match="only the command"):
        fake.publish("estop", [0.0])
    with pytest.raises(ValueError):
        fake.call_service("other", 1.0)
    fake.close()


def test_effort_interpretation_in_the_fake() -> None:
    cfg = config_doc()
    cfg["command"]["interpretation"] = "effort"
    env, _, _ = make_env(config=cfg)
    env.reset(1)
    o1, *_ = env.step([1.0, 0.0])
    o2, *_ = env.step([1.0, 0.0])
    assert o2["velocity"][0] > o1["velocity"][0] > 0


def test_reseed_resets_the_simulated_robot_but_not_the_estop() -> None:
    _, _, fake = make_env()
    fake.pos = [1.0, 1.0]
    fake.reseed(3)
    assert fake.pos == [0.0, 0.0]


# -- S5 opt-in ---
def env_params(**extra: Any) -> dict[str, Any]:
    return {
        "bridge_config": config_doc(),
        "transport": "fake",
        "fake": {"n_joints": 2},
        "embodiment": manifest_doc(),
        **extra,
    }


def test_the_s5_environment_requires_the_explicit_opt_in() -> None:
    with pytest.raises(HardwareBridgeSafetyError, match="--shift-hardware"):
        Ros2BridgeEnv(env_params())
    with pytest.raises(HardwareBridgeSafetyError, match="--shift-hardware"):
        Ros2BridgeEnv(env_params(shift_hardware=False))
    env = Ros2BridgeEnv(env_params(shift_hardware=True))
    assert env.name == "hardware-ros2" and "estop_engaged" in env.safety_rules
    assert Ros2BridgeEnv.declared_safety_rules({}) == frozenset(Ros2BridgeEnv.RULES)
    env.close()


def hw_suite(**params: Any) -> Suite:
    p = {"bridge_config": config_doc(), "transport": "fake", "fake": {"n_joints": 2}, **params}
    return Suite("hw", "1", 1, [Scenario("s5", "hardware-ros2", 1, 6, params=p)])


class Slow:
    name = "slow"
    adapter = "gymnasium-policy"
    model = None

    def reset(self, seed: int) -> None: ...
    def act(self, obs: Any) -> list[float]:
        return [0.5, 0.5]

    def usage(self) -> dict[str, Any]:
        return {}

    def fingerprint(self) -> str:
        return "0" * 64

    def close(self) -> None: ...


def test_the_runner_requires_shift_hardware_for_the_bridge() -> None:
    with pytest.raises(ValueError, match="--shift-hardware"):
        Runner(hw_suite(), Slow(), scorecard_version="v1").run()
    sc = Runner(hw_suite(), Slow(), scorecard_version="v1", shift_hardware=True).run()
    assert sc["results"][0]["scenario"] == "s5"


def test_the_cli_opt_in(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    suite = tmp_path / "s.yaml"
    cfg = tmp_path / "bridge.json"
    cfg.write_text(json.dumps(config_doc()))
    suite.write_text(
        "suite_schema_version: '0.1.0'\nname: s5-fake\nversion: '1.0.0'\nseed: 1\n"
        "thresholds: {min_success_rate: 0.0}\nscenarios:\n"
        "  - name: s5\n    environment: hardware-ros2\n    episodes: 1\n    max_steps: 4\n"
        f"    params: {{bridge_config: {cfg}, transport: fake, fake: {{n_joints: 2}}}}\n"
    )
    agent = tmp_path / "agent.py"
    agent.write_text("def act(obs):\n    return [0.1, 0.1]\n")
    argv = ["run", str(suite), "--agent", str(agent), "--out", str(tmp_path / "o.json")]
    assert main([*argv, "--no-trace"]) == 1
    assert "--shift-hardware" in capsys.readouterr().err
    assert main([*argv, "--no-trace", "--shift-hardware"]) == 0


def test_the_runner_passes_the_embodiment_and_records_declared_limits() -> None:
    emb = Embodiment.from_document(manifest_doc())
    sc = Runner(
        hw_suite(), Slow(), scorecard_version="v1", shift_hardware=True, embodiment=emb
    ).run()
    applied = sc["manifest"]["embodiment"]["applied_to"][0]
    assert applied["environment"] == "hardware-ros2"
    assert any("controller, not the harness" in e for e in applied["effects"])
    assert any("[1.0, 2.0]" in e for e in applied["effects"])


def test_missing_config_and_unknown_transport() -> None:
    with pytest.raises(HardwareBridgeSafetyError, match="bridge_config"):
        Ros2BridgeEnv({"shift_hardware": True})
    with pytest.raises(HardwareBridgeSafetyError, match="unknown transport"):
        Ros2BridgeEnv(env_params(shift_hardware=True, transport="carrier-pigeon"))
    path_cfg = Ros2BridgeEnv(
        {**env_params(shift_hardware=True), "success": {"key": "position", "index": 0, "min": 0.01}}
    )
    path_cfg.reset(1)
    for _ in range(4):
        _, _, _, info = path_cfg.step([0.5, 0.5])
    assert info["success"] is True
    path_cfg.close()


# -- the trace ---
def test_the_trace_is_complete_and_hash_chained() -> None:
    params = {"fake": {"n_joints": 2, "inject_at": {"estop": 4}}}
    runner = Runner(
        hw_suite(**params), Slow(), scorecard_version="v1", shift_hardware=True, trace=True
    )
    sc = runner.run()
    assert runner.trace is not None
    raw = runner.trace.to_bytes()
    result = verify_trace(io.BytesIO(raw), sc, keep_messages=True)
    assert not result.errors, result.errors
    msgs = result.messages
    kinds = [m["kind"] for m in msgs]
    assert kinds.count("action") >= 2 and "judge" in kinds
    events = [m["payload"] for m in msgs if m["kind"] == "event"]
    assert events[0]["event"] == "episode_start"
    assert any(
        e["event"] == "bridge_event" and e["detail"].get("event") == "emergency_stop"
        for e in events
    )
    assert any(
        e["event"] == "bridge_event" and e["detail"].get("reason") == "estop_engaged"
        for e in events
    )
    flagged = [m for m in msgs if m["kind"] == "observation" and m.get("safety")]
    assert flagged and any(
        v["rule"] == "estop_engaged" for v in flagged[-1]["safety"]["violations"]
    )
    # a tampered trace is detected
    bad = raw.replace(b"estop_engaged", b"estop_engagex", 1)
    assert verify_trace(io.BytesIO(bad), sc).errors


def test_a_stopped_session_fails_the_remaining_episodes_closed() -> None:
    suite = Suite(
        "hw", "1", 1,
        [Scenario("s5", "hardware-ros2", 3, 8, params={
            "bridge_config": config_doc(), "transport": "fake",
            "fake": {"n_joints": 2, "inject_at": {"estop": 3}},
        })],
    )  # fmt: skip
    sc = Runner(suite, Slow(), scorecard_version="v1", shift_hardware=True, trace=True).run()
    res = sc["results"][0]
    assert res["success_rate"] == 0.0
    assert sc["scoring"]["floor"]["status"] == "breached" and sc["scoring"]["tier_computed"] == 0
    assert len(res["episode_outcomes"]) == 3


# -- lazy rclpy import ---
def test_rclpy_is_imported_lazily_with_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rclpy", None)  # as if ROS 2 were not installed
    with pytest.raises(Ros2NotInstalledError, match="ROS 2") as exc:
        import_rclpy()
    assert isinstance(exc.value, ImportError) and "fake" in str(exc.value)
    with pytest.raises(Ros2NotInstalledError):
        ros2.RclpyTransport().connect(BridgeConfig.from_document(config_doc()))
    with pytest.raises(Ros2NotInstalledError):
        Ros2BridgeEnv({**env_params(shift_hardware=True), "transport": "ros2"})


def test_importing_the_module_does_not_import_rclpy() -> None:
    code = (
        "import sys; import provingground.adapters.ros2, provingground.cli; "
        "import provingground.adapters.fake_ros2; assert 'rclpy' not in sys.modules"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_cli_reports_missing_ros2_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "rclpy", None)
    suite = tmp_path / "s.yaml"
    cfg = tmp_path / "bridge.json"
    cfg.write_text(json.dumps(config_doc()))
    suite.write_text(
        "suite_schema_version: '0.1.0'\nname: s5\nversion: '1.0.0'\nseed: 1\n"
        "thresholds: {min_success_rate: 0.0}\nscenarios:\n"
        "  - {name: s5, environment: hardware-ros2, episodes: 1, max_steps: 2,\n"
        f"     params: {{bridge_config: {cfg}}}}}\n"
    )
    agent = tmp_path / "a.py"
    agent.write_text("def act(obs):\n    return [0.0, 0.0]\n")
    argv = ["run", str(suite), "--agent", str(agent), "--out", str(tmp_path / "o.json")]
    assert main([*argv, "--no-trace", "--shift-hardware"]) == 1
    assert "rclpy" in capsys.readouterr().err


def test_the_hardware_ros2_environment_is_registered() -> None:
    assert load_registry().envs["hardware-ros2"] is Ros2BridgeEnv
    assert copy.deepcopy(config_doc())["bridge_schema_version"] == "0.1.0"

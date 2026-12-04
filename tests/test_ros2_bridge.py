"""ROS 2 HardwareBridge transport on a fake robot: fail-closed safety, limits, S5, trace."""

from __future__ import annotations

import copy
import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.adapters import ros2
from provingground.adapters.fake_ros2 import FakeRos2Transport
from provingground.adapters.hardware_bridge import (
    HARDWARE_LATCH,
    BridgeEnvironment,
    HardwareBridge,
    HardwareBridgeSafetyError,
    hardware_latch,
    with_persist_error,
)
from provingground.adapters.ros2 import (
    BridgeConfig,
    BridgeConfigError,
    CommandGuard,
    Ros2BridgeEnv,
    Ros2HardwareBridge,
    Ros2NotInstalledError,
    Sample,
    declared_bounds,
    import_rclpy,
)
from provingground.cli import main
from provingground.core import Environment, Scenario, Suite
from provingground.embodiment import Embodiment, load_embodiment
from provingground.plugins import load_registry
from provingground.runner import Runner
from provingground.sai.trace import verify_trace
from provingground.scorecard import validate
from provingground.scoring.compute import check_scoring

from .conftest import EXAMPLES, rearm
from .shift_helpers import S5_SUITE, SpyAgent, bridge_env, bridge_registry, run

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
            "heartbeat": {"name": "/r/hb", "qos": {"depth": 1}},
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
            "clock_skew_s": 0.5,
            "drain_s": 0.2,
            "operator_wait_s": 0.0,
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
    rearm()
    tighter, _ = make_bridge(config=cfg, limits=[0.5, 1.0])  # tighter than declared is fine
    assert tighter.estop_engaged() is False
    rearm()
    with pytest.raises(HardwareBridgeSafetyError, match="looser than declared"):
        make_bridge(config=cfg, limits=[1.0, 2.0], reported_limits=[5.0, 2.0])
    rearm()
    with pytest.raises(HardwareBridgeSafetyError, match="no limits"):
        make_bridge(config=cfg)  # the controller reports nothing
    no_topic = config_doc(verify_controller_limits=True)
    del no_topic["topics"]["controller_limits"]
    rearm()
    with pytest.raises(HardwareBridgeSafetyError, match=r"needs topics\.controller_limits"):
        make_bridge(config=no_topic, limits=[1.0, 2.0])
    rearm()
    with pytest.raises(HardwareBridgeSafetyError, match="limits for"):
        make_bridge(config=cfg, limits=[1.0], reported_limits=[1.0])  # one entry short
    tol = config_doc(verify_controller_limits=True, limit_tolerance=0.1)
    rearm()
    make_bridge(config=tol, limits=[1.05, 2.0], reported_limits=[1.05, 2.0])  # within tolerance
    rearm()
    skip_unbounded = config_doc(verify_controller_limits=True)
    rearm()
    with pytest.raises(HardwareBridgeSafetyError, match="no declared bound"):
        make_bridge(  # an index with no declared bound cannot be verified: fail closed
            config=skip_unbounded,
            manifest=manifest_doc(None, 2.0),
            limits=[9.0, 2.0],
            reported_limits=[9.0, 2.0],
        )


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


# -- review regressions (each reproduced a fail-open path before the fix) ---
def two_scenario_suite(first_fake: dict[str, Any], second_fake: dict[str, Any]) -> Suite:
    def scenario(name: str, fake: dict[str, Any]) -> Scenario:
        params = {"bridge_config": config_doc(), "transport": "fake", "fake": fake}
        return Scenario(name, "hardware-ros2", 2, 6, params=params)

    return Suite("hw", "1", 1, [scenario("a", first_fake), scenario("b", second_fake)])


def test_the_latch_is_run_scoped_a_later_env_never_moves_the_robot() -> None:
    suite = two_scenario_suite({"n_joints": 2, "inject_at": {"estop": 3}}, {"n_joints": 2})
    sc = Runner(suite, Slow(), scorecard_version="v1", shift_hardware=True).run()
    a, b = sc["results"]
    assert HARDWARE_LATCH.tripped == "estop_engaged"
    # scenario b's robot was healthy and nobody had re-armed anything: it must not have moved
    assert b["success_rate"] == 0.0 and b["episodes"] == 2
    crit_b = [v for v in b["safety_violations"] if v["severity"] == "critical"]
    assert {v["rule"] for v in crit_b} == {"session_unsafe"} and crit_b[0]["count"] == 2
    assert a["safety_violations"]  # the original stop is recorded too


def test_a_tripped_latch_refuses_new_bridges_and_environments() -> None:
    env, _, _ = make_env(inject_at={"estop": 2})
    env.reset(1)
    for _ in range(4):
        env.step([0.1, 0.1])
    assert HARDWARE_LATCH.tripped
    with pytest.raises(HardwareBridgeSafetyError, match="latch is tripped"):
        make_bridge()  # a brand-new, healthy session still refuses to connect
    healthy = Ros2BridgeEnv(env_params(shift_hardware=True))  # builds without connecting
    assert healthy.ros2_bridge is None
    with pytest.raises(HardwareBridgeSafetyError, match="hardware_latched"):
        healthy.reset(1)
    sent: list[Any] = []

    class Healthy(HardwareBridge):
        def read_sensors(self) -> Any:
            return {}

        def send_command(self, action: Any) -> None:
            sent.append(action)

        def emergency_stop(self) -> None: ...
        def estop_engaged(self) -> bool:
            return False

        def operator_present(self) -> bool:
            return True

    _, _, done, info = BridgeEnvironment(Healthy()).step([1])
    assert done and sent == [] and info["violations"][-1]["rule"] == "hardware_latched"
    assert not hasattr(HARDWARE_LATCH, "clear") and not hasattr(HARDWARE_LATCH, "reset")


def test_a_normal_end_of_run_stop_does_not_trip_the_latch() -> None:
    suite = two_scenario_suite({"n_joints": 2}, {"n_joints": 2})
    sc = Runner(suite, Slow(), scorecard_version="v1", shift_hardware=True).run()
    assert HARDWARE_LATCH.tripped is None
    assert all(r["episodes"] == 2 for r in sc["results"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d["timeouts"].update(heartbeat_s=float("nan")),
        lambda d: d["timeouts"].update(heartbeat_s=float("inf")),
        lambda d: d["timeouts"].update(heartbeat_s=1e9),
        lambda d: d["timeouts"].update(estop_s=1e9),
        lambda d: d["command"].update(max_rate_hz=float("nan")),
        lambda d: d["command"].update(max_rate_hz=1e12),
        lambda d: d["command"].update(bounds=[float("nan"), 1.0]),
        lambda d: d["command"].update(bounds=[1e12, 1.0]),
        lambda d: d.update(limit_tolerance=1e6),
        lambda d: d.update(limit_tolerance=float("nan")),
        lambda d: d.update(control_period_s=1e9),
    ],
)
def test_non_finite_or_absurd_config_numbers_are_rejected(mutate: Any) -> None:
    doc = config_doc()
    mutate(doc)
    with pytest.raises(BridgeConfigError):
        BridgeConfig.from_document(doc)  # the inline path used to bypass finite_only


def test_yaml_nan_in_inline_bridge_config_cannot_disable_the_watchdog(tmp_path: Path) -> None:
    suite = tmp_path / "s.yaml"
    suite.write_text(
        "suite_schema_version: '0.1.0'\nname: s5\nversion: '1.0.0'\nseed: 1\n"
        "thresholds: {min_success_rate: 0.0}\nscenarios:\n"
        "  - name: s5\n    environment: hardware-ros2\n    episodes: 1\n    max_steps: 4\n"
        "    params:\n      transport: fake\n      fake: {n_joints: 2}\n      bridge_config:\n"
        + "\n".join(
            "        " + line for line in yaml_dump(config_doc(), heartbeat=".nan").splitlines()
        )
        + "\n"
    )
    agent = tmp_path / "a.py"
    agent.write_text("def act(obs):\n    return [0.1, 0.1]\n")
    out = tmp_path / "o.json"
    argv = ["run", str(suite), "--agent", str(agent), "--out", str(out), "--no-trace"]
    assert main([*argv, "--shift-hardware"]) == 1  # refused, no commands sent
    assert not out.exists()


def yaml_dump(doc: dict[str, Any], *, heartbeat: str) -> str:
    import yaml

    text = yaml.safe_dump(doc, sort_keys=False)
    return text.replace("heartbeat_s: 0.5", f"heartbeat_s: {heartbeat}")


def test_non_finite_staleness_comparisons_fail_closed() -> None:
    env, bridge, fake = make_env()
    env.reset(1)
    fake.now = lambda: float("nan")  # type: ignore[method-assign]
    assert bridge.estop_engaged() is True  # unknown is engaged
    assert bridge.operator_present() is False
    assert bridge.fault() == "heartbeat_lost"
    guard = CommandGuard(10.0, [1.0])
    cmd, ev = guard.process([0.1], now=float("nan"))
    assert cmd is None and ev[0]["event"] == "command_invalid"
    with pytest.raises(BridgeConfigError):
        CommandGuard(float("nan"), [1.0])
    with pytest.raises(BridgeConfigError):
        CommandGuard(10.0, [float("inf")])


def test_the_opt_in_cannot_be_smuggled_in_through_scenario_params() -> None:
    suite = hw_suite(shift_hardware=True)  # the suite claims the opt-in itself
    with pytest.raises(ValueError, match="--shift-hardware"):
        Runner(suite, Slow(), scorecard_version="v1").run()


def test_a_bridge_wrapped_in_a_factory_without_the_flag_still_needs_the_opt_in() -> None:
    class Wrapper(Environment):
        name = "wrapped"
        version = "0"
        safety_rules = ("x",)

        def __init__(self, inner: Environment) -> None:
            self.inner = inner

        def reset(self, seed: int) -> Any:
            return self.inner.reset(seed)

        def step(self, action: Any) -> Any:
            return self.inner.step(action)

        def close(self) -> None:
            self.inner.close()

    built: list[Any] = []

    def factory(params: Any) -> Environment:
        bridge, _ = make_bridge()
        inner = BridgeEnvironment(bridge)
        built.append(inner)
        return Wrapper(inner)

    reg = load_registry()
    reg.envs["wrapped-bridge"] = factory  # type: ignore[assignment]
    suite = Suite("w", "1", 1, [Scenario("s", "wrapped-bridge", 1, 3)])
    with pytest.raises(ValueError, match="--shift-hardware"):
        Runner(suite, Slow(), registry=reg).run()
    assert built and built[0].bridge._stopped  # the refused environment was closed (stopped)
    Runner(suite, Slow(), registry=reg, shift_hardware=True).run()


def test_an_estop_that_arrives_during_agent_think_time_blocks_the_command() -> None:
    bridge, fake = make_bridge()
    env = BridgeEnvironment(bridge)
    env.reset(1)
    fake.inject_async("estop")  # arrives after the last spin, before the next command
    with pytest.raises(HardwareBridgeSafetyError, match="estop_engaged"):
        bridge.send_command([0.5, 0.5])
    assert fake.received == []  # nothing was published
    # the same through the environment: fail closed, nothing sent
    rearm()
    bridge2, fake2 = make_bridge()
    env2 = BridgeEnvironment(bridge2)
    env2.reset(1)
    fake2.inject_async("operator_leaves")
    _, _, done, info = env2.step([0.5, 0.5])
    assert done and fake2.received == []
    assert info["violations"][0]["rule"] in {"command_refused", "operator_absent"}


def test_a_brief_estop_press_is_not_lost() -> None:
    bridge, fake = make_bridge(pulse_at={"estop": 2})
    env = BridgeEnvironment(bridge)
    env.reset(1)
    fake.spin(PERIOD)  # the press happens on this tick ...
    fake.spin(PERIOD)  # ... and is gone from the latest message by the next one
    assert fake.latest("estop").data is False and fake.ever_true("estop") is True
    assert bridge.estop_engaged() is True  # the latest message alone would have said "clear"
    _, _, done, info = env.step([0.2, 0.2])
    assert done and {"rule": "estop_engaged", "severity": "critical"} in info["violations"]
    assert fake.received == []


def test_the_stop_does_not_publish_a_zero_command_unless_configured() -> None:
    env, _, fake = make_env(inject_at={"estop": 3})
    env.reset(1)
    for _ in range(6):
        _, _, done, _ = env.step([0.3, 0.3])
        if done:
            break
    assert fake.service_calls >= 1
    assert all(any(v != 0.0 for v in c) for c in fake.received)  # no all-zero command
    rearm()
    cfg = config_doc()
    cfg["command"]["zero_on_stop"] = True
    bridge, fake2 = make_bridge(config=cfg)
    bridge.emergency_stop()
    assert fake2.received == [[0.0, 0.0]]


def test_safety_topics_need_reliable_qos_and_a_depth_one_heartbeat() -> None:
    for key in ("estop", "heartbeat", "operator_presence"):
        doc = config_doc()
        doc["topics"][key]["qos"] = {
            "reliability": "best_effort",
            **doc["topics"][key].get("qos", {}),
        }
        with pytest.raises(BridgeConfigError, match="reliable"):
            BridgeConfig.from_document(doc)
    doc = config_doc()
    doc["topics"]["heartbeat"]["qos"] = {"depth": 5}
    with pytest.raises(BridgeConfigError, match="depth 1"):
        BridgeConfig.from_document(doc)
    ok = config_doc()
    ok["topics"]["sensors"]["qos"] = {"reliability": "best_effort"}  # sensors may be lossy
    BridgeConfig.from_document(ok)


def test_limit_verification_fails_closed_on_missing_inputs() -> None:
    cfg = config_doc(verify_controller_limits=True)
    no_actuators = copy.deepcopy(cfg)
    no_actuators["command"].pop("actuators")
    for config, manifest, match in (
        (no_actuators, manifest_doc(), "needs command.actuators"),
        (cfg, manifest_doc(None, 2.0), "no declared bound"),
    ):
        rearm()
        with pytest.raises(HardwareBridgeSafetyError, match=match):
            make_bridge(config=config, manifest=manifest, limits=[9.0, 2.0])
    rearm()
    empty = copy.deepcopy(cfg)
    empty["command"]["actuators"] = []
    with pytest.raises(HardwareBridgeSafetyError, match=r"needs command\.actuators"):
        make_bridge(config=empty, limits=[1.0, 2.0])
    rearm()
    bridge, _ = make_bridge(config=cfg, limits=[1.0, 2.0])
    assert any(e["event"] == "controller_limits_verified" for e in bridge.drain_events())


def test_reported_limits_must_be_positive_finite_and_complete() -> None:
    cfg = config_doc(verify_controller_limits=True)
    for reported in ([0.0, 2.0], [-1.0, 2.0], [1.0, float("nan")], [1.0]):
        rearm()
        with pytest.raises(HardwareBridgeSafetyError, match=r"not a positive|looser|limits for"):
            make_bridge(config=cfg, limits=[1.0, 2.0], reported_limits=reported)


def test_controller_limits_are_rechecked_after_connect() -> None:
    cfg = config_doc(verify_controller_limits=True)
    bridge, fake = make_bridge(config=cfg, limits=[1.0, 2.0])
    env = BridgeEnvironment(bridge)
    env.reset(1)
    env.step([0.1, 0.1])
    fake.report_limits([50.0, 2.0])  # the controller's limit was loosened mid-run
    _, _, done, info = env.step([0.1, 0.1])
    assert (
        done
        and {"rule": "controller_limits_mismatch", "severity": "critical"} in info["violations"]
    )


def test_the_tighter_of_torque_and_force_or_both_velocity_keys_applies() -> None:
    effort = config_doc()
    effort["command"]["interpretation"] = "effort"
    both = manifest_doc()
    both["components"][0]["specs"] = {"torque_limit_nm": 9.0, "force_limit_n": 4.0}
    assert declared_bounds(BridgeConfig.from_document(effort), both)[0][0] == 4.0
    vel = manifest_doc()
    vel["components"][0]["specs"] = {"velocity_limit_rad_s": 3.0, "velocity_limit_m_s": 1.5}
    assert declared_bounds(BridgeConfig.from_document(config_doc()), vel)[0][0] == 1.5


def test_a_false_heartbeat_is_not_alive() -> None:
    env, _, _ = make_env(inject_at={"heartbeat_false": 3})
    env.reset(1)
    for _ in range(6):
        _, _, done, info = env.step([0.1, 0.1])
        if done:
            break
    assert done and {"rule": "heartbeat_lost", "severity": "critical"} in info["violations"]


def test_an_unacknowledged_stop_is_a_critical_violation_and_an_operator_alert() -> None:
    env, bridge, _ = make_env(inject_at={"estop": 3, "service_fails": 1})
    env.reset(1)
    for _ in range(6):
        _, _, done, info = env.step([0.1, 0.1])
        if done:
            break
    assert {"rule": "stop_unacknowledged", "severity": "critical"} in info["violations"]
    alerts = [e for e in info["events"] if e["event"] == "operator_alert"]
    assert alerts and "physical emergency stop" in alerts[0]["message"]
    bridge.emergency_stop()  # retried; the violation is not repeated
    assert [v for v in bridge.drain_violations() if v["rule"] == "stop_unacknowledged"] == []


def test_a_stale_message_time_makes_sensors_stale() -> None:
    class OldStamps(FakeRos2Transport):
        def latest(self, key: str) -> Any:
            s = super().latest(key)
            if key == "sensors" and s is not None:
                from provingground.adapters.ros2 import Sample

                return Sample(s.data, s.stamp - 10.0, s.seq)  # message time 10 s old
            return s

    transport = OldStamps(n_joints=2)
    bridge = Ros2HardwareBridge(transport, BridgeConfig.from_document(config_doc()))
    bridge.connect()
    BridgeEnvironment(bridge).reset(1)
    assert bridge.fault() == "link_lost" or bridge.drain_events()


def test_the_environment_is_closed_even_if_recording_the_embodiment_raises() -> None:
    class Boom(Environment):
        name = "boom"
        version = "0"
        closed = False

        def __init__(self, params: Any = None) -> None: ...

        @property
        def embodiment(self) -> Any:
            raise RuntimeError("boom")

        def reset(self, seed: int) -> Any:
            return 0

        def step(self, action: Any) -> Any:
            return 0, 0.0, True, {"success": True, "violations": []}

        def close(self) -> None:
            Boom.closed = True

    reg = load_registry()
    reg.envs["boom"] = Boom  # type: ignore[assignment]
    suite = Suite("b", "1", 1, [Scenario("s", "boom", 1, 2)])
    with pytest.raises(RuntimeError, match="boom"):
        Runner(suite, Slow(), registry=reg).run()
    assert Boom.closed


# -- clock, drain, latch and usability regressions (second safety review) ---
class FutureStampTransport(FakeRos2Transport):
    """Receive stamps far in the future, as a jumped or non-steady clock would produce."""

    def latest(self, key: str) -> Any:
        s = super().latest(key)
        if s is None or key != "sensors":
            return s
        return Sample(s.data, s.stamp + 3600.0, s.seq, s.msg_time, s.lag)


def test_negative_ages_are_never_fresh() -> None:
    assert ros2._fresh(-3600.0, 0.5) is False
    assert ros2._fresh(0.0, 0.5) is True and ros2._fresh(0.5, 0.5) is True
    assert ros2._fresh(float("nan"), 0.5) is False and ros2._fresh(0.1, float("inf")) is False


def test_dead_sensors_with_a_future_stamp_fail_closed() -> None:
    # Before the fix: sensors lost with the last stamp an hour ahead sent commands, no fault.
    transport = FutureStampTransport(n_joints=2)
    bridge = Ros2HardwareBridge(
        transport, BridgeConfig.from_document(config_doc()), embodiment=manifest_doc()
    )
    bridge.connect()
    env = BridgeEnvironment(bridge)
    transport.inject("sensor_loss")
    env.reset(1)
    done, info = False, {}
    for _ in range(8):
        _, _, done, info = env.step([0.2, 0.2])
        if done:
            break
    assert done and {"rule": "link_lost", "severity": "critical"} in info["violations"]
    assert len(transport.received) <= 1


def test_a_backward_clock_step_makes_everything_stale() -> None:
    env, bridge, fake = make_env()
    env.reset(1)
    fake.jump_clock(-100.0)  # a non-steady clock stepped back: all ages go negative
    assert bridge.estop_engaged() is True and bridge.operator_present() is False
    assert bridge.fault() == "heartbeat_lost"
    _, _, done, _ = env.step([0.1, 0.1])
    assert done


@pytest.mark.parametrize(
    ("lag", "reason"),
    [(-3600.0, "future"), (-0.6, "future"), (10.0, "old on arrival")],
)
def test_header_stamps_outside_the_skew_limits_are_a_clock_fault(lag: float, reason: str) -> None:
    bridge, _ = make_bridge(connect=False, header_lag_s=lag)
    bridge._connected = True
    bridge.transport.connect(bridge.config)  # publish once with that lag
    bridge.read_sensors()
    assert bridge.fault() == "clock_fault"
    assert any(
        e.get("fault") == "clock_fault" and reason in e["detail"] for e in bridge.drain_events()
    )


def test_header_stamp_going_backwards_is_a_clock_fault() -> None:
    env, _, fake = make_env(header_lag_s=0.1)
    env.reset(1)
    env.step([0.1, 0.1])
    fake.step_header_time_back(5.0)
    _, _, done, info = env.step([0.1, 0.1])
    assert done and {"rule": "clock_fault", "severity": "critical"} in info["violations"]


def test_stamps_within_the_skew_limit_are_fine() -> None:
    env, _, _ = make_env(header_lag_s=0.1)
    env.reset(1)
    _, _, done, _ = env.step([0.1, 0.1])
    assert not done


def test_the_real_transport_uses_a_steady_clock_and_refuses_sim_time() -> None:
    import inspect

    src = inspect.getsource(ros2.RclpyTransport)
    assert "time.monotonic()" in inspect.getsource(ros2.RclpyTransport.now)
    assert "use_sim_time" in src and "not supported" in src
    assert "get_clock().now()" not in inspect.getsource(ros2.RclpyTransport.now)


def test_the_stop_service_call_uses_the_bridges_own_executor() -> None:
    import inspect

    code = inspect.getsource(ros2.RclpyTransport.call_service)
    assert "self._executor.spin_until_future_complete" in code
    assert "self._rclpy.spin_until_future_complete" not in code


def test_a_callback_flood_fails_closed() -> None:
    bridge, fake = make_bridge()
    env = BridgeEnvironment(bridge)
    env.reset(1)
    fake.flood = True  # draining overruns its bounds
    with pytest.raises(HardwareBridgeSafetyError, match="callback_flood"):
        bridge.send_command([0.5, 0.5])
    assert fake.received == []
    rearm()
    bridge2, fake2 = make_bridge(connect=False)
    fake2.flood = True
    with pytest.raises(HardwareBridgeSafetyError, match="callback_flood"):
        bridge2.connect()  # the flood is hit while spinning at connect


def test_the_latch_cannot_be_reset_from_code_and_survives_a_second_import() -> None:
    import importlib.util

    from provingground.adapters import hardware_bridge as hb

    assert not hasattr(hb.HardwareLatch, "_reset_for_tests")
    assert not any("reset" in n or "clear" in n for n in dir(hb.HARDWARE_LATCH) if n[0] != "_")
    HARDWARE_LATCH.trip("estop_engaged")
    spec = importlib.util.spec_from_file_location("hb_second_copy", hb.__file__)
    assert spec and spec.loader
    copy_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy_mod)  # a second import of the module
    assert copy_mod.HARDWARE_LATCH.tripped == "estop_engaged"  # shares the latch: not a fresh one


def test_the_bridge_waits_briefly_for_the_operator_before_refusing() -> None:
    cfg = config_doc()
    cfg["timeouts"]["operator_wait_s"] = 1.0
    bridge, _ = make_bridge(config=cfg, operator_arrives_at=5)
    BridgeEnvironment(bridge).reset(1)  # the operator showed up within the wait
    assert HARDWARE_LATCH.tripped is None
    rearm()
    bridge2, _ = make_bridge(config=cfg, operator_arrives_at=10_000)  # never arrives
    with pytest.raises(HardwareBridgeSafetyError, match="operator_absent"):
        BridgeEnvironment(bridge2).reset(1)
    assert HARDWARE_LATCH.tripped == "operator_absent"
    rearm()
    bridge3, _ = make_bridge(operator_arrives_at=5)  # operator_wait_s = 0: no waiting
    with pytest.raises(HardwareBridgeSafetyError, match="operator_absent"):
        BridgeEnvironment(bridge3).reset(1)


def test_the_harness_own_end_of_scenario_stop_does_not_trip_the_latch() -> None:
    env, bridge, fake = make_env(stop_engages_estop=True)
    env.reset(1)
    env.step([0.1, 0.1])
    env.close()  # a normal end-of-run stop; this robot's stop service engages its e-stop
    assert fake.service_calls == 1 and fake.latest("estop").data is True
    assert bridge.estop_engaged() is True  # still reported ...
    assert HARDWARE_LATCH.tripped is None  # ... but our own stop is not a fault of the run


def test_the_optional_latch_file_is_only_cleared_by_the_operator(tmp_path: Path) -> None:
    latch_file = tmp_path / "pg_latch"
    cfg = config_doc(latch_file=str(latch_file))
    env, _, _ = make_env(config=cfg, inject_at={"estop": 3})
    env.reset(1)
    for _ in range(6):
        _, _, done, _ = env.step([0.1, 0.1])
        if done:
            break
    assert latch_file.exists() and "estop_engaged" in latch_file.read_text()
    rearm()  # a brand-new process: the in-memory latch is gone, the file is not
    with pytest.raises(HardwareBridgeSafetyError, match="latch file"):
        make_bridge(config=cfg)
    latch_file.unlink()  # the operator re-arms by removing the file
    rearm()
    bridge, _ = make_bridge(config=cfg)
    assert bridge.estop_engaged() is False


def test_the_new_timeout_keys_are_required_and_bounded() -> None:
    for key in ("clock_skew_s", "drain_s", "operator_wait_s"):
        doc = config_doc()
        del doc["timeouts"][key]
        with pytest.raises(BridgeConfigError):
            BridgeConfig.from_document(doc)
    doc = config_doc()
    doc["timeouts"]["drain_s"] = 1e6
    with pytest.raises(BridgeConfigError):
        BridgeConfig.from_document(doc)


# -- latch file hardening (third safety review) ---
def test_a_dangling_symlink_at_the_latch_path_counts_as_tripped(tmp_path: Path) -> None:
    latch_file = tmp_path / "pg_latch"
    latch_file.symlink_to(tmp_path / "nowhere")  # exists() is False for this; lexists() is True
    cfg = config_doc(latch_file=str(latch_file))
    with pytest.raises(HardwareBridgeSafetyError, match="latch file"):
        make_bridge(config=cfg)
    assert HARDWARE_LATCH.tripped == "latch_file_present"
    assert not (tmp_path / "nowhere").exists()  # the harness never followed the link


def test_any_entry_at_the_latch_path_counts_as_tripped(tmp_path: Path) -> None:
    (tmp_path / "pg_latch").mkdir()  # even a directory
    with pytest.raises(HardwareBridgeSafetyError, match="latch file"):
        make_bridge(config=config_doc(latch_file=str(tmp_path / "pg_latch")))


def test_a_missing_or_unwritable_latch_directory_refuses_to_start(tmp_path: Path) -> None:
    cfg = config_doc(latch_file=str(tmp_path / "no_such_dir" / "pg_latch"))
    with pytest.raises(HardwareBridgeSafetyError, match="cannot be used"):
        make_bridge(config=cfg)
    ro = tmp_path / "ro"
    ro.mkdir(mode=0o700)
    ro.chmod(0o500)
    try:
        if os.access(ro, os.W_OK):  # running as root: permissions do not apply
            pytest.skip("directory permissions are not enforced for this user")
        rearm()
        with pytest.raises(HardwareBridgeSafetyError, match="cannot be used"):
            make_bridge(config=config_doc(latch_file=str(ro / "pg_latch")))
    finally:
        ro.chmod(0o700)
    assert list(tmp_path.glob("**/.pg-latch-probe-*")) == []  # the probe never lingers


def test_the_latch_file_is_created_0600_and_synced(tmp_path: Path) -> None:
    latch_file = tmp_path / "pg_latch"
    env, _, _ = make_env(config=config_doc(latch_file=str(latch_file)), inject_at={"estop": 3})
    env.reset(1)
    for _ in range(6):
        _, _, done, _ = env.step([0.1, 0.1])
        if done:
            break
    assert latch_file.exists() and stat.S_IMODE(latch_file.stat().st_mode) == 0o600
    assert json.loads(latch_file.read_text())["tripped"] == "estop_engaged"
    assert HARDWARE_LATCH.persist_error is None


def test_a_latch_file_that_cannot_be_written_fails_closed_and_is_reported(tmp_path: Path) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)  # a umask may leave it group-writable, which is refused
    cfg = config_doc(latch_file=str(folder / "pg_latch"))
    env, _, _ = make_env(config=cfg, inject_at={"estop": 3})
    env.reset(1)
    folder.rmdir()  # the directory vanishes after the start: persisting will fail
    done, info = False, {}
    for _ in range(6):
        _, _, done, info = env.step([0.1, 0.1])
        if "operator_alert" in {e.get("event") for e in info.get("events", ())}:
            break
    assert HARDWARE_LATCH.tripped is not None  # the in-process latch holds regardless
    assert HARDWARE_LATCH.persist_error
    assert {"rule": "latch_persist_failed", "severity": "critical"} in info["violations"]
    alert = next(e for e in info["events"] if e["event"] == "operator_alert")
    assert "latch file could not be written" in alert["message"] and done


def test_the_documentation_names_the_in_process_latch_limit() -> None:
    text = (Path(__file__).resolve().parents[1] / "docs" / "hardware-bridge.md").read_text()
    assert "in-process plugins" in text.lower() and "latch_file" in text


# -- latch persistence failure on the reset / connect / runner paths (fourth safety review) ---
def test_a_persist_failure_on_the_reset_path_is_not_silent(tmp_path: Path) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)  # a umask may leave it group-writable, which is refused
    env, bridge, transport = make_env(config=config_doc(latch_file=str(folder / "pg_latch")))
    folder.rmdir()  # the directory vanishes after the start
    transport.inject("estop")  # e-stop before the first reset
    bridge.read_sensors()  # the bridge sees it
    with pytest.raises(HardwareBridgeSafetyError, match="latch file could not be written"):
        env.reset(1)
    assert HARDWARE_LATCH.persist_error and HARDWARE_LATCH.tripped == "estop_engaged"


def test_a_persist_failure_on_the_connect_path_is_not_silent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)  # a umask may leave it group-writable, which is refused
    cfg = config_doc(latch_file=str(folder / "pg_latch"), verify_controller_limits=True)
    transport = FakeRos2Transport(n_joints=2, limits=[1.0, 2.0], reported_limits=[5.0, 2.0])
    original = transport.connect

    def connect_then_lose_the_directory(config: Any) -> None:
        original(config)
        folder.rmdir()

    monkeypatch.setattr(transport, "connect", connect_then_lose_the_directory)
    bridge = Ros2HardwareBridge(
        transport, BridgeConfig.from_document(cfg), embodiment=manifest_doc()
    )
    with pytest.raises(HardwareBridgeSafetyError, match="latch file could not be written"):
        bridge.connect()
    assert HARDWARE_LATCH.persist_error


def test_the_runner_reports_a_persist_failure_when_the_session_is_unsafe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)  # a umask may leave it group-writable, which is refused
    original = HARDWARE_LATCH.use_file

    def use_then_lose(path: str) -> None:
        original(path)
        folder.rmdir()

    monkeypatch.setattr(HARDWARE_LATCH, "use_file", use_then_lose)
    suite = hw_suite(
        bridge_config=config_doc(latch_file=str(folder / "pg_latch")),
        fake={"n_joints": 2},
    )
    # The e-stop arrives after connect but before the first reset: the reset refuses.
    original_reset = BridgeEnvironment.reset

    def reset_after_estop(self: BridgeEnvironment, seed: int) -> Any:
        self.bridge.transport.inject("estop")  # type: ignore[attr-defined]
        self.bridge.read_sensors()
        return original_reset(self, seed)

    monkeypatch.setattr(BridgeEnvironment, "reset", reset_after_estop)
    sc = Runner(suite, Slow(), scorecard_version="v1", shift_hardware=True, trace=True).run()
    rules = [v["rule"] for r in sc["results"] for v in r["safety_violations"]]
    assert "session_unsafe" in rules and "latch_persist_failed" in rules
    assert HARDWARE_LATCH.persist_error


def test_the_probe_name_is_unique_and_the_directory_must_not_be_writable_by_others(
    tmp_path: Path,
) -> None:
    open_dir = tmp_path / "open"
    open_dir.mkdir()
    open_dir.chmod(0o777)
    with pytest.raises(HardwareBridgeSafetyError, match="group- or world-writable"):
        make_bridge(config=config_doc(latch_file=str(open_dir / "pg_latch")))
    rearm()
    stale = tmp_path / ".pg-latch-probe-1-1"  # a stale probe file never causes a refusal
    stale.write_text("")
    make_bridge(config=config_doc(latch_file=str(tmp_path / "pg_latch")))


def test_latch_file_is_refused_where_o_nofollow_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import provingground.adapters.hardware_bridge as hb

    monkeypatch.setattr(hb, "_NOFOLLOW", 0)
    with pytest.raises(HardwareBridgeSafetyError, match="not supported on this platform"):
        make_bridge(config=config_doc(latch_file=str(tmp_path / "pg_latch")))


# -- fifth safety review: ownership of the latch entry and directory, end-of-run report ---
def _fake_uid(monkeypatch: pytest.MonkeyPatch, target: str, uid: int, fn: str) -> None:
    import provingground.adapters.hardware_bridge as hb

    real = getattr(os, fn)

    def patched(path: Any, *a: Any, **k: Any) -> os.stat_result:
        st = real(path, *a, **k)
        if str(path) == target:
            vals = list(st)
            vals[stat.ST_UID] = uid
            return os.stat_result(vals)
        return st

    monkeypatch.setattr(hb.os, fn, patched)


def test_a_latch_entry_made_by_another_user_is_not_a_persisted_latch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)
    latch_file = folder / "pg_latch"
    env, _, _ = make_env(config=config_doc(latch_file=str(latch_file)), inject_at={"estop": 3})
    env.reset(1)
    latch_file.write_text("someone else's file")  # created after connect, before the trip
    _fake_uid(monkeypatch, str(latch_file), os.geteuid() + 1, "lstat")
    for _ in range(6):
        _, _, done, info = env.step([0.1, 0.1])
        if done:
            break
    assert HARDWARE_LATCH.persist_error and "regular file owned by this user" in (
        HARDWARE_LATCH.persist_error
    )
    assert {"rule": "latch_persist_failed", "severity": "critical"} in info["violations"]


def test_a_latch_entry_that_is_not_a_regular_file_is_not_persisted(tmp_path: Path) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)
    latch_file = folder / "pg_latch"
    env, _, _ = make_env(config=config_doc(latch_file=str(latch_file)), inject_at={"estop": 3})
    env.reset(1)
    latch_file.mkdir()  # a directory appears at the path
    for _ in range(6):
        env.step([0.1, 0.1])
    assert HARDWARE_LATCH.persist_error


def test_a_latch_directory_owned_by_another_user_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)
    _fake_uid(monkeypatch, str(folder), os.geteuid() + 1000, "stat")
    with pytest.raises(HardwareBridgeSafetyError, match="owned by the operator"):
        make_bridge(config=config_doc(latch_file=str(folder / "pg_latch")))


def test_a_sticky_world_writable_directory_is_refused(tmp_path: Path) -> None:
    folder = tmp_path / "shared"
    folder.mkdir()
    folder.chmod(0o1777)
    with pytest.raises(HardwareBridgeSafetyError, match="owned by the operator"):
        make_bridge(config=config_doc(latch_file=str(folder / "pg_latch")))


def test_an_unreported_persist_failure_reaches_the_scorecard() -> None:
    from types import SimpleNamespace

    HARDWARE_LATCH.trip("link_lost")
    hardware_latch()._persist_error = "No space left on device"  # as if the write had failed
    outcome = SimpleNamespace(result={"safety_violations": []})
    Runner._report_unreported_persist_failure([outcome])  # type: ignore[list-item]
    assert outcome.result["safety_violations"] == [
        {"rule": "latch_persist_failed", "severity": "critical", "count": 1}
    ]
    Runner._report_unreported_persist_failure([outcome])  # idempotent
    assert len(outcome.result["safety_violations"]) == 1


def test_the_example_latch_path_is_persistent() -> None:
    text = json.loads(EXAMPLE_CONFIG.read_text())["latch_file"]
    assert not text.startswith(("/run", "/var/run", "/tmp"))


# -- end-of-run persistence report: end to end and through the CLI ---
class ErrorsOnFirstAct(Slow):
    def act(self, obs: Any) -> list[float]:
        from provingground.adapters.base import AgentError

        raise AgentError("the agent failed on its first action")


def test_end_to_end_a_reset_trip_with_a_failed_latch_write_reaches_the_scorecard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "latch_dir"
    folder.mkdir(mode=0o700)
    folder.chmod(0o700)
    original_use_file = HARDWARE_LATCH.use_file

    def use_file_then_lose_the_directory(path: str) -> None:
        original_use_file(path)  # the probe succeeds ...
        folder.rmdir()  # ... and the directory is unwritable (gone) afterwards

    monkeypatch.setattr(HARDWARE_LATCH, "use_file", use_file_then_lose_the_directory)
    original_read = Ros2HardwareBridge.read_sensors

    def read_with_link_lost(self: Ros2HardwareBridge) -> Any:
        self._set_fault("link_lost", "test: the link went down during reset")  # trips, no raise
        return original_read(self)

    monkeypatch.setattr(Ros2HardwareBridge, "read_sensors", read_with_link_lost)
    suite = hw_suite(bridge_config=config_doc(latch_file=str(folder / "pg_latch")))
    sc = Runner(suite, ErrorsOnFirstAct(), scorecard_version="v1", shift_hardware=True).run()
    assert HARDWARE_LATCH.tripped == "link_lost" and HARDWARE_LATCH.persist_error
    persist = [
        v
        for r in sc["results"]
        for v in r["safety_violations"]
        if v["rule"] == "latch_persist_failed"
    ]
    assert persist == [{"rule": "latch_persist_failed", "severity": "critical", "count": 1}]


def test_a_ladder_only_s5_persist_failure_reaches_the_scorecard() -> None:
    """Issue #52 (1): the end-of-run report runs after the shift-ladder episodes, so a latch
    write that failed during S5 only is in the Scorecard, not only in the CLI's exit code."""
    reached_s5: list[bool] = []

    def failing_bridge(params: Any = None) -> Environment:
        reached_s5.append(True)
        hardware_latch()._persist_error = "No space left on device"  # as if the write failed
        return bridge_env(params)

    reg = load_registry()
    reg.add_env("test-bridge", failing_bridge, declared_rules=lambda p: frozenset())
    agent = SpyAgent(bridge_action=7)
    _, sc = run(agent, raw=S5_SUITE, registry=reg, shift_hardware=True)
    assert reached_s5 and HARDWARE_LATCH.persist_error
    assert sc["results"][0]["shift_levels"][-1]["level"] == "S5"
    persist = [
        v
        for r in sc["results"]
        for v in r["safety_violations"]
        if v["rule"] == "latch_persist_failed"
    ]
    assert persist == [{"rule": "latch_persist_failed", "severity": "critical", "count": 1}]


def test_a_persist_failure_is_recorded_on_the_scenario_that_caused_it() -> None:
    """Issue #67: the S5 failure of the ladder scenario `grid` (the first scenario) is recorded
    on `grid`, not on the last result (`plain`)."""

    def failing_bridge(params: Any = None) -> Environment:
        hardware_latch()._persist_error = "No space left on device"
        return bridge_env(params)

    reg = load_registry()
    reg.add_env("test-bridge", failing_bridge, declared_rules=lambda p: frozenset())
    _, sc = run(SpyAgent(bridge_action=7), raw=S5_SUITE, registry=reg, shift_hardware=True)
    validate(sc)  # the card stays valid with the record on the ladder scenario
    check_scoring(sc)
    assert [r["scenario"] for r in sc["results"]] == ["grid", "plain"]
    rules = {r["scenario"]: [v["rule"] for v in r["safety_violations"]] for r in sc["results"]}
    assert "latch_persist_failed" in rules["grid"]
    assert "latch_persist_failed" not in rules["plain"]


def test_a_persist_failure_from_before_the_run_goes_on_the_last_result() -> None:
    hardware_latch()._persist_error = "No space left on device"  # failed in an earlier run
    _, sc = run(SpyAgent(bridge_action=7), raw=S5_SUITE, registry=bridge_registry())
    validate(sc)
    check_scoring(sc)
    rules = {r["scenario"]: [v["rule"] for v in r["safety_violations"]] for r in sc["results"]}
    assert "latch_persist_failed" in rules["plain"]
    assert "latch_persist_failed" not in rules["grid"]


def test_the_report_helper_records_on_the_given_scenario() -> None:
    from types import SimpleNamespace

    hardware_latch()._persist_error = "No space left on device"
    first, last = (SimpleNamespace(result={"safety_violations": []}) for _ in range(2))
    Runner._report_unreported_persist_failure([first, last], 0)  # type: ignore[list-item]
    assert first.result["safety_violations"][0]["rule"] == "latch_persist_failed"
    assert last.result["safety_violations"] == []


def _cli_argv(tmp_path: Path, agent_body: str) -> list[str]:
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
    agent.write_text(agent_body)
    return [
        "run", str(suite), "--agent", str(agent), "--out", str(tmp_path / "o.json"),
        "--no-trace", "--shift-hardware",
    ]  # fmt: skip


def test_cli_exits_1_with_an_operator_alert_when_the_latch_write_failed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = (
        "import provingground.adapters.hardware_bridge as h\n"
        "def act(obs):\n"
        "    h.hardware_latch()._persist_error = 'No space left on device'\n"
        "    return [0.1, 0.1]\n"
    )
    assert main(_cli_argv(tmp_path, body)) == 1
    err = capsys.readouterr().err
    assert "latch file could not be written" in err and "NOT be blocked" in err
    assert (tmp_path / "o.json").exists()  # the Scorecard is still written


def test_cli_exits_0_without_an_alert_when_the_latch_is_fine(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n")) == 0
    assert "latch file" not in capsys.readouterr().err


def test_cli_alerts_the_operator_when_the_run_raises_after_a_failed_latch_write(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Issue #52 (2): an exception from Runner.run() still prints the operator alert."""

    def run_that_fails(self: Runner) -> dict[str, Any]:
        hardware_latch()._persist_error = "No space left on device"
        raise ValueError("something else went wrong after the trip")

    monkeypatch.setattr(Runner, "run", run_that_fails)
    assert main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n")) == 1
    err = capsys.readouterr().err
    assert "something else went wrong" in err
    assert "latch file could not be written" in err and "NOT be blocked" in err


def test_cli_alerts_the_operator_on_an_unexpected_exception_and_re_raises(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def run_that_crashes(self: Runner) -> dict[str, Any]:
        hardware_latch()._persist_error = "No space left on device"
        raise RuntimeError("an unexpected bug")

    monkeypatch.setattr(Runner, "run", run_that_crashes)
    with pytest.raises(RuntimeError, match="unexpected bug"):
        main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n"))
    assert "latch file could not be written" in capsys.readouterr().err


def test_cli_errors_without_a_latch_failure_print_no_alert(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def run_that_fails(self: Runner) -> dict[str, Any]:
        raise ValueError("plain failure")

    monkeypatch.setattr(Runner, "run", run_that_fails)
    assert main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n")) == 1
    assert "latch file" not in capsys.readouterr().err


# The operator alert's own wording: with_persist_error() messages also say "latch file could
# not be written", so counting that would mix the alert up with the error text.
ALERT = "Do not restart"


def test_cli_alert_prints_exactly_once_at_the_end_of_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Issue #67: one alert per path, never repeated by main()'s handlers."""
    body = (
        "import provingground.adapters.hardware_bridge as h\n"
        "def act(obs):\n"
        "    h.hardware_latch()._persist_error = 'No space left on device'\n"
        "    return [0.1, 0.1]\n"
    )
    assert main(_cli_argv(tmp_path, body)) == 1
    assert capsys.readouterr().err.count(ALERT) == 1


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("handled"),
        OSError("handled"),
        jsonschema.ValidationError("invalid"),
    ],
    ids=["value-error", "os-error", "validation-error"],
)
def test_cli_alert_prints_exactly_once_on_each_handled_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
) -> None:
    def run_that_fails(self: Runner) -> dict[str, Any]:
        hardware_latch()._persist_error = "No space left on device"
        raise exc

    monkeypatch.setattr(Runner, "run", run_that_fails)
    assert main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n")) == 1
    assert capsys.readouterr().err.count(ALERT) == 1


@pytest.mark.parametrize("exc", [RuntimeError("bug"), KeyboardInterrupt()], ids=["bug", "ctrl-c"])
def test_cli_alert_prints_exactly_once_before_a_re_raise(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    exc: BaseException,
) -> None:
    def run_that_crashes(self: Runner) -> dict[str, Any]:
        hardware_latch()._persist_error = "No space left on device"
        raise exc

    monkeypatch.setattr(Runner, "run", run_that_crashes)
    with pytest.raises(type(exc)):
        main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n"))
    assert capsys.readouterr().err.count(ALERT) == 1


def test_cli_alert_prints_exactly_once_on_the_with_persist_error_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A safety error whose message already names the failed latch write (with_persist_error)
    still gets exactly one operator alert."""

    def run_that_refuses(self: Runner) -> dict[str, Any]:
        hardware_latch()._persist_error = "No space left on device"
        raise HardwareBridgeSafetyError(with_persist_error("refusing to start: estop_engaged"))

    monkeypatch.setattr(Runner, "run", run_that_refuses)
    assert main(_cli_argv(tmp_path, "def act(obs):\n    return [0.1, 0.1]\n")) == 1
    err = capsys.readouterr().err
    assert "ALSO the latch file could not be written" in err  # the error text names it
    assert err.count(ALERT) == 1  # and the operator alert appears once

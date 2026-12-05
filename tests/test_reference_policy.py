"""Mock reference policy and its SAI wrapper (ADR-0025)."""

from __future__ import annotations

import importlib
import json
import math
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.base import AgentError
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.reference_policy import (
    MOCKS_BY_OBS_LEN,
    JointLayout,
    MockReferencePolicy,
    ReferencePolicyAgent,
    ReferencePolicySpec,
    mock_ant_v5,
    mock_humanoid_v5,
)
from provingground.cli import main
from provingground.scorecard import validate
from provingground.scoring.compute import check_scoring

from .conftest import EXAMPLES

try:
    importlib.import_module("mujoco")
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover - depends on the installed extras
    HAS_MUJOCO = False

needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs the mujoco extra")

SHA = "a" * 64


def test_spec_validation() -> None:
    ReferencePolicySpec(name="m", obs_len=3, action_len=1, control_hz=50, mock=True)
    real = ReferencePolicySpec(
        name="r",
        obs_len=3,
        action_len=1,
        control_hz=50.0,
        mock=False,
        licence="Apache-2.0",
        source="https://example.org/policy.onnx",
        sha256=SHA,
    )
    assert not real.mock
    bad: list[dict[str, Any]] = [
        {"name": ""},
        {"obs_len": 0},
        {"action_len": True},
        {"control_hz": 0},
        {"control_hz": math.inf},
        {"control_hz": "50"},
        {"mock": False},  # a real policy without provenance
        {"mock": False, "licence": "Apache-2.0", "source": "https://x.org/p"},  # no sha256
        {"mock": False, "licence": "Apache-2.0", "source": "https://x.org/p", "sha256": "AB"},
        {"sha256": "A" * 64},  # the format is checked for a mock too
    ]
    base: dict[str, Any] = {
        "name": "m",
        "obs_len": 3,
        "action_len": 1,
        "control_hz": 50,
        "mock": True,
    }
    for override in bad:
        with pytest.raises(ValueError):
            ReferencePolicySpec(**{**base, **override})


def test_mock_policy_shape_checks() -> None:
    mock_spec = ReferencePolicySpec(name="m", obs_len=4, action_len=2, control_hz=10, mock=True)
    with pytest.raises(ValueError, match="mock=True"):
        real = ReferencePolicySpec(
            name="r",
            obs_len=4,
            action_len=2,
            control_hz=10,
            mock=False,
            licence="MIT",
            source="https://x.org/p",
            sha256=SHA,
        )
        MockReferencePolicy(real, JointLayout(q=(0, 2), qd=(2, 4)), kp=1, kd=1, clip=1)
    with pytest.raises(ValueError, match="action_len"):
        MockReferencePolicy(mock_spec, JointLayout(q=(0, 3), qd=(2, 4)), kp=1, kd=1, clip=1)
    with pytest.raises(ValueError, match="inside"):
        MockReferencePolicy(mock_spec, JointLayout(q=(0, 2), qd=(3, 5)), kp=1, kd=1, clip=1)
    layout = JointLayout(q=(0, 2), qd=(2, 4))
    bad_gains: list[dict[str, Any]] = [
        {"kp": math.nan},
        {"kd": math.inf},
        {"clip": 0},
        {"clip": -1.0},
        {"clip": math.inf},
        {"kp": True},
    ]
    for gains in bad_gains:
        with pytest.raises(ValueError, match="mock reference policy"):
            MockReferencePolicy(mock_spec, layout, **{"kp": 1, "kd": 1, "clip": 1, **gains})


def test_mock_policy_is_a_clipped_pd_hold() -> None:
    spec = ReferencePolicySpec(name="m", obs_len=4, action_len=2, control_hz=10, mock=True)
    policy = MockReferencePolicy(spec, JointLayout(q=(0, 2), qd=(2, 4)), kp=2, kd=1, clip=1)
    policy.reset(0)
    assert policy([0.1, -0.2, 0.0, 0.1]) == pytest.approx([-0.2, 0.3])
    assert policy([5.0, -5.0, 0.0, 0.0]) == [-1.0, 1.0]
    assert policy.spec is spec


def test_shipped_mocks_match_their_suites() -> None:
    for obs_len, factory in MOCKS_BY_OBS_LEN.items():
        policy = factory()
        assert policy.spec.mock and policy.spec.obs_len == obs_len
        assert policy.spec.licence is None and policy.spec.source is None
        action = policy([0.0] * obs_len)
        assert action == [0.0] * policy.spec.action_len
    assert mock_humanoid_v5().spec.action_len == 17
    assert mock_ant_v5().spec.action_len == 8


class _Broken:
    def __init__(self, output: list[Any]) -> None:
        self.output = output
        self.spec = ReferencePolicySpec(name="b", obs_len=2, action_len=2, control_hz=1, mock=True)
        self.seeds: list[int] = []

    def reset(self, seed: int) -> None:
        self.seeds.append(seed)

    def __call__(self, observation: Any) -> list[Any]:
        return self.output


def test_agent_escalates_instead_of_passing_bad_values() -> None:
    np = pytest.importorskip("numpy")
    agent = ReferencePolicyAgent(_Broken([np.float32(0.5), 1]))
    agent.reset(7)
    assert agent.policy.seeds == [7]  # type: ignore[attr-defined]
    assert agent.act([0.0, 0.0]) == [0.5, 1.0]
    assert agent.sai_extension() == {"escalation_flag": False}
    assert agent.act([math.nan, 0.0]) == [0.0, 0.0]  # non-finite observation
    assert agent.sai_extension() == {"escalation_flag": True}
    assert agent.act([0.0, 0.0]) == [0.5, 1.0]
    assert agent.sai_extension() == {"escalation_flag": False}
    agent.act([math.nan, 0.0])
    agent.reset(8)  # the flag clears; the lifetime count does not
    assert agent.sai_extension() == {"escalation_flag": False}
    assert agent.escalations == 2
    for output in ([1.0], [math.inf, 0.0], [True, 0.0], ["1", 0.0], [None, 0.0]):
        bad = ReferencePolicyAgent(_Broken(output))
        assert bad.act([0.0, 0.0]) == [0.0, 0.0]
        assert bad.sai_extension() == {"escalation_flag": True}
        assert bad.escalations == 1
    with pytest.raises(AgentError, match="expects 2"):
        agent.act([0.0])


def test_example_agent_picks_the_mock_by_observation_length() -> None:
    agent = GymnasiumPolicyAgent(str(EXAMPLES / "reference_policy_agent.py"))
    assert agent.sai_extension() == {}
    agent.reset(1)
    assert agent.act([0.0] * 45) == [0.0] * 17
    assert agent.sai_extension() == {"escalation_flag": False}
    other = GymnasiumPolicyAgent(str(EXAMPLES / "reference_policy_agent.py"))
    with pytest.raises(ValueError, match="no mock reference policy"):
        other.act([0.0] * 3)


@needs_mujoco
def test_mock_reference_runs_the_humanoid_and_locomotion_suites(tmp_path: Path) -> None:
    """The mock runs end to end on both suites and writes valid Scorecards; its traces carry
    the SAI v0.2 escalation flag but no world model (model-free)."""
    agent = str(EXAMPLES / "reference_policy_agent.py")
    for suite in ("humanoid-adaptation", "locomotion-robustness"):
        out = tmp_path / f"{suite}.json"
        assert main(["run", suite, "--agent", agent, "--out", str(out)]) in (0, 1)
        sc = json.loads(out.read_text())
        validate(sc)
        if "scoring" in sc:  # the v0 locomotion suite has no scoring block
            check_scoring(sc)
        assert sc["agent"]["adapter"] == "gymnasium-policy"
        trace = out.with_suffix(".trace.jsonl").read_text().splitlines()
        actions = [json.loads(line) for line in trace if '"kind":"action"' in line]
        assert actions and all("world_model" not in m for m in actions)
        assert all(m.get("escalation_flag") is False for m in actions)

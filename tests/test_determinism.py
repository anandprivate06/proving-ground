"""The toy world-model agent is deterministic (issue #53).

Two in-process runs and a run in a fresh interpreter give identical Scorecard results when the
shift ladder's nonce is fixed. Without a fixed nonce the harness blinds the agent's reset seeds
by design, so default runs of a ladder suite may differ (see docs/world-model-agents.md).

The fresh interpreter runs with a different ``PYTHONHASHSEED`` (so set/dict ordering of strings
cannot leak into results), both agent adapters of the toy agent are covered (``world-model``
and the module-level ``gymnasium-policy`` wrapper the R3.5 demo uses), and the other example
agents get the same two-runs-in-one-process check on their suites. The direct agent tests at
the end alternate two agents episode by episode (each runs a whole episode in turn) and disturb
Python's and NumPy's global RNGs between episodes; the runner re-seeds those globals before
every episode, which would hide a global-RNG dependency in sequential runs.
"""

from __future__ import annotations

import json
import os
import random
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from provingground.adapters.toy_world_model import LazyToyWorldModelAgent
from provingground.adapters.world_model import AdaptationMode, Transition
from provingground.cli import main
from provingground.envs.gridworld import GridWorld
from provingground.runner import deterministic_view

from .conftest import EXAMPLES

NONCE = "0123456789abcdef0123456789abcdef"
ROOT = EXAMPLES.parent
# A hang guard for the fresh-interpreter run, not a performance budget: generous on purpose.
FRESH_PROCESS_TIMEOUT_S = 600


def _argv(
    suite: str,
    out: Path,
    extra: list[str],
    agent: str = "toy_world_model_agent.py",
    adapter: str = "world-model",
) -> list[str]:
    return [
        "run",
        suite,
        "--adapter",
        adapter,
        "--agent",
        str(EXAMPLES / agent),
        "--out",
        str(out),
        "--no-trace",
        "--seed",
        "0",
        *extra,
    ]


def _in_process(
    suite: str, tmp_path: Path, tag: str, extra: list[str], **agent: str
) -> dict[str, Any]:
    out = tmp_path / f"{tag}.json"
    assert main(_argv(suite, out, extra, **agent)) == 0
    return deterministic_view(json.loads(out.read_text()))


def _fresh_process(suite: str, tmp_path: Path, extra: list[str], **agent: str) -> dict[str, Any]:
    out = tmp_path / "fresh.json"
    code = "import sys; from provingground.cli import main; sys.exit(main(sys.argv[1:]))"
    # A fixed hash seed that differs from the test process's (random unless set): string
    # set/dict iteration order then differs between the runs.
    seed = "1" if os.environ.get("PYTHONHASHSEED") == "12345" else "12345"
    proc = subprocess.run(
        [sys.executable, "-c", code, *_argv(suite, out, extra, **agent)],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": seed},
        timeout=FRESH_PROCESS_TIMEOUT_S,
    )
    assert proc.returncode == 0, f"fresh process failed ({proc.returncode}):\n{proc.stderr}"
    return deterministic_view(json.loads(out.read_text()))


def _check(suite: str, tmp_path: Path, extra: list[str], **agent: str) -> None:
    a = _in_process(suite, tmp_path, "a", extra, **agent)
    b = _in_process(suite, tmp_path, "b", extra, **agent)
    assert a == b  # two runs in one process
    assert a == _fresh_process(suite, tmp_path, extra, **agent)  # and a fresh interpreter


def test_toy_agent_is_deterministic_on_a_ladder_with_a_fixed_nonce(tmp_path: Path) -> None:
    _check("gridworld-shift", tmp_path, ["--shift-nonce", NONCE])


def test_toy_agent_is_deterministic_on_a_non_ladder_suite(tmp_path: Path) -> None:
    _check("gridworld-demo", tmp_path, [])


def test_toy_agent_is_deterministic_on_humanoid_adaptation(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    _check("humanoid-adaptation", tmp_path, ["--episodes", "2", "--shift-nonce", NONCE])


def test_the_shift_nonce_is_recorded_in_the_manifest(tmp_path: Path) -> None:
    out = tmp_path / "n.json"
    assert main(_argv("gridworld-shift", out, ["--shift-nonce", NONCE])) == 0
    assert json.loads(out.read_text())["manifest"]["shift_ladder"]["nonce"] == NONCE


def test_default_runs_record_a_fresh_nonce_and_differ(tmp_path: Path) -> None:
    """Without --shift-nonce each run draws a fresh 32-hex nonce (recorded as `generated`), so
    two default runs record different nonces (issue #56)."""
    nonces = []
    for tag in ("d1", "d2"):
        out = tmp_path / f"{tag}.json"
        assert main(_argv("gridworld-shift", out, [])) == 0
        ladder = json.loads(out.read_text())["manifest"]["shift_ladder"]
        assert re.fullmatch(r"[0-9a-f]{32}", ladder["nonce"]) and ladder["nonce"] != NONCE
        assert ladder["nonce_source"] == "generated"
        nonces.append(ladder["nonce"])
    assert nonces[0] != nonces[1]


def test_toy_agent_as_a_gymnasium_policy_is_deterministic(tmp_path: Path) -> None:
    """The module-level ``reset``/``act`` wrapper (the R3.5 demo path) keeps state in module
    globals; each run loads a fresh copy of the module, so nothing carries over."""
    _check("gridworld-shift", tmp_path, ["--shift-nonce", NONCE], adapter="gymnasium-policy")


def test_toy_agent_as_a_gymnasium_policy_on_humanoid_adaptation(tmp_path: Path) -> None:
    pytest.importorskip("mujoco")
    extra = ["--episodes", "1", "--shift-nonce", NONCE]
    _check("humanoid-adaptation", tmp_path, extra, adapter="gymnasium-policy")


@pytest.mark.parametrize(
    ("suite", "agent", "mujoco"),
    [
        ("gridworld-demo", "greedy_agent.py", False),
        ("gridworld-demo", "random_agent.py", False),
        ("gridworld-shift", "random_agent.py", False),
        ("humanoid-adaptation", "humanoid_adaptation_agent.py", True),
        ("manipulation-basic-shift", "pick_place_agent.py", True),
        ("locomotion-robustness-shift", "ant_gait_agent.py", True),
    ],
)
def test_other_example_agents_are_deterministic(
    tmp_path: Path, suite: str, agent: str, mujoco: bool
) -> None:
    """No similar leak in the other example agents (two runs in one process)."""
    if mujoco:
        pytest.importorskip("mujoco")
    ladder = "shift" in suite or suite == "humanoid-adaptation"
    extra = ["--episodes", "1", *(["--shift-nonce", NONCE] if ladder else [])]
    names = {"agent": agent, "adapter": "gymnasium-policy"}
    a = _in_process(suite, tmp_path, "a", extra, **names)
    assert a == _in_process(suite, tmp_path, "b", extra, **names)


# -- the agent itself, without the runner ------------------------------------------------------
GRID = {"size": 5, "hazards": [[2, 2]]}


def _episode(agent: LazyToyWorldModelAgent, env: GridWorld, seed: int) -> list[Any]:
    """One short episode; returns actions, uncertainties and adaptation counts."""
    agent.set_seed(seed)
    obs = env.reset(seed)
    agent.reset(obs)
    out: list[Any] = []
    for _ in range(12):
        meta = agent.act(obs)
        nxt, _, done, _ = env.step(meta.action)
        state = agent.adapt(Transition(obs, meta.action, nxt))
        wm = meta.world_model
        assert wm is not None and state is not None
        out.append((meta.action, wm.model_uncertainty, state.updates))
        obs = nxt
        if done:
            break
    return out


@pytest.mark.parametrize("mode", list(AdaptationMode))
def test_two_interleaved_toy_agents_share_no_state(mode: AdaptationMode) -> None:
    """Two agents with the same seed, run in one process with their episodes alternating (a whole
    episode of one, then of the other) while the global RNGs are disturbed between episodes, act
    identically: no module-level RNG, cache or global RNG use."""
    pytest.importorskip("numpy")
    import numpy as np

    a, b = (LazyToyWorldModelAgent(mode=mode, seed=0) for _ in range(2))
    env_a, env_b = GridWorld(GRID), GridWorld(GRID)
    for seed in (3, 11, 3, 42):
        random.seed(seed + 1000)
        np.random.seed(seed + 1000)
        first = _episode(a, env_a, seed)
        random.random()
        np.random.standard_normal(7)
        assert first == _episode(b, env_b, seed)
    # A third agent built later (after both have adapted) matches a fresh run of the same seeds.
    c, d = (LazyToyWorldModelAgent(mode=mode, seed=0) for _ in range(2))
    assert [_episode(c, GridWorld(GRID), s) for s in (5, 6)] == [
        _episode(d, GridWorld(GRID), s) for s in (5, 6)
    ]

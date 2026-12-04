"""The toy world-model agent is deterministic (issue #53).

Two in-process runs and a run in a fresh interpreter give identical Scorecard results when the
shift ladder's nonce is fixed. Without a fixed nonce the harness blinds the agent's reset seeds
by design, so default runs of a ladder suite may differ (see docs/world-model-agents.md).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from provingground.cli import main
from provingground.runner import deterministic_view

from .conftest import EXAMPLES

NONCE = "0123456789abcdef0123456789abcdef"
ROOT = EXAMPLES.parent


def _argv(suite: str, out: Path, extra: list[str]) -> list[str]:
    agent = str(EXAMPLES / "toy_world_model_agent.py")
    return [
        "run",
        suite,
        "--adapter",
        "world-model",
        "--agent",
        agent,
        "--out",
        str(out),
        "--no-trace",
        "--seed",
        "0",
        *extra,
    ]


def _in_process(suite: str, tmp_path: Path, tag: str, extra: list[str]) -> dict[str, Any]:
    out = tmp_path / f"{tag}.json"
    assert main(_argv(suite, out, extra)) == 0
    return deterministic_view(json.loads(out.read_text()))  # type: ignore[no-any-return]


def _fresh_process(suite: str, tmp_path: Path, extra: list[str]) -> dict[str, Any]:
    out = tmp_path / "fresh.json"
    code = "import sys; from provingground.cli import main; sys.exit(main(sys.argv[1:]))"
    subprocess.run(
        [sys.executable, "-c", code, *_argv(suite, out, extra)],
        check=True,
        cwd=ROOT,
        capture_output=True,
    )
    return deterministic_view(json.loads(out.read_text()))  # type: ignore[no-any-return]


def _check(suite: str, tmp_path: Path, extra: list[str]) -> None:
    a = _in_process(suite, tmp_path, "a", extra)
    b = _in_process(suite, tmp_path, "b", extra)
    assert a == b  # two runs in one process
    assert a == _fresh_process(suite, tmp_path, extra)  # and a fresh interpreter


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

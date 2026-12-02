import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from provingground.backends import docker as dk
from provingground.backends.remote import RemoteBackend
from provingground.core import Agent, Suite

from .conftest import EXAMPLES, ROOT

SUITE = ROOT / "src" / "provingground" / "suites" / "gridworld-demo.yaml"


def test_docker_command_is_sandboxed() -> None:
    cmd = dk.build_command(
        "img:1", EXAMPLES / "random_agent.py", SUITE, seed=3, episodes=2, name="n"
    )
    joined = " ".join(cmd)
    for flag in (
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "no-new-privileges",
        "--user 65534:65534",
        "--pids-limit 256",
        "--memory 1g",
        "--cpus 1.0",
    ):
        assert flag in joined
    assert cmd[-4:] == ["--seed", "3", "--episodes", "2"]
    assert f"{EXAMPLES}:/pg/agent:ro" in joined and "/pg/agent/random_agent.py" in cmd
    pkg_cmd = dk.build_command("img", EXAMPLES, SUITE)
    assert "/pg/agent" in pkg_cmd and "--seed" not in pkg_cmd


def test_docker_backend_with_fake_docker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    sc = {"manifest": {"backend": "local"}}
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        calls.append(cmd)
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(["img@sha256:" + "a" * 64]), "")
        return subprocess.CompletedProcess(cmd, 0, json.dumps(sc), "")

    monkeypatch.setattr(dk, "docker_available", lambda: True)
    monkeypatch.setattr(dk.subprocess, "run", fake_run)
    out = dk.DockerBackend("img").run(
        None,
        Suite("s", "1", 0, ()),
        agent_path=EXAMPLES / "random_agent.py",
        suite_path=SUITE,  # type: ignore[arg-type]
    )
    assert out["manifest"] == {"backend": "docker", "container_image": "img@sha256:" + "a" * 64}

    def failing(cmd: list[str], **kw: Any) -> Any:
        return subprocess.CompletedProcess(cmd, 3, "", "bad")

    monkeypatch.setattr(dk.subprocess, "run", failing)
    with pytest.raises(dk.DockerError, match="exited 3"):
        dk.DockerBackend("img").run(
            None, Suite("s", "1", 0, ()), agent_path=EXAMPLES, suite_path=SUITE
        )  # type: ignore[arg-type]
    assert dk.image_digest("img") == "img"

    def timeout(cmd: list[str], **kw: Any) -> Any:
        if cmd[:2] == ["docker", "kill"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        raise subprocess.TimeoutExpired(cmd, 1)

    monkeypatch.setattr(dk.subprocess, "run", timeout)
    with pytest.raises(dk.DockerError, match="exceeded"):
        dk.DockerBackend("img", dk.DockerLimits(timeout_s=1)).run(
            None,
            Suite("s", "1", 0, ()),
            agent_path=EXAMPLES,
            suite_path=SUITE,  # type: ignore[arg-type]
        )
    monkeypatch.setattr(dk, "docker_available", lambda: False)
    with pytest.raises(dk.DockerError, match="not available"):
        dk.DockerBackend("img").run(None, Suite("s", "1", 0, ()))  # type: ignore[arg-type]


def test_docker_available_without_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dk.shutil, "which", lambda name: None)
    assert dk.docker_available() is False


@pytest.mark.skipif(not dk.docker_available(), reason="docker is not available")
def test_docker_real_run_requires_image() -> None:  # pragma: no cover - needs docker + built image
    pytest.skip("build docker/Dockerfile as provingground:local to run this test manually")


def test_remote_backend_interface() -> None:
    class Fake(RemoteBackend):
        def submit(self, agent: Agent, suite: Suite, **options: Any) -> str:
            return "run1"

        def fetch(self, run_id: str, *, timeout: float) -> Any:
            return {"run": run_id, "timeout": timeout}

    assert Fake().run(None, Suite("s", "1", 0, ()), timeout=5) == {"run": "run1", "timeout": 5.0}  # type: ignore[arg-type]

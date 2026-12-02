"""Docker backend: runs ``pg run`` inside a container so untrusted agent code is sandboxed.

Defaults: ``--network none``, read-only root FS, all capabilities dropped,
``no-new-privileges``, non-root user, CPU / memory / PID limits and a wall-clock timeout.
The image must have ``provingground`` installed (build one from ``docker/Dockerfile``).
Only file/package agents (``gymnasium-policy`` or plugins taking a path) are supported.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from provingground.core import Agent, Backend, Suite


class DockerError(RuntimeError):
    """Docker is missing, the container failed, or it timed out."""


@dataclass(frozen=True)
class DockerLimits:
    cpus: float = 1.0
    memory: str = "1g"
    pids: int = 256
    timeout_s: float = 900.0
    network: str = "none"
    tmpfs_size: str = "64m"


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=10,
                check=False,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover - environment dependent
        return False


def build_command(
    image: str,
    agent_path: Path,
    suite_path: Path,
    *,
    adapter: str = "gymnasium-policy",
    seed: int | None = None,
    episodes: int | None = None,
    limits: DockerLimits = DockerLimits(),
    name: str | None = None,
) -> list[str]:
    """The exact ``docker run`` argument list (no shell involved)."""
    agent_path = agent_path.resolve()
    suite_path = suite_path.resolve()
    mount_src = agent_path if agent_path.is_dir() else agent_path.parent
    agent_in = "/pg/agent" if agent_path.is_dir() else f"/pg/agent/{agent_path.name}"
    cmd = [
        "docker",
        "run",
        "--rm",
        "--name",
        name or f"pg-{uuid.uuid4().hex[:12]}",
        "--network",
        limits.network,
        "--read-only",
        "--tmpfs",
        f"/tmp:rw,noexec,nosuid,size={limits.tmpfs_size}",  # noqa: S108 - container path
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65534:65534",
        "--cpus",
        str(limits.cpus),
        "--memory",
        limits.memory,
        "--memory-swap",
        limits.memory,
        "--pids-limit",
        str(limits.pids),
        "-e",
        "PYTHONDONTWRITEBYTECODE=1",
        "-v",
        f"{mount_src}:/pg/agent:ro",
        "-v",
        f"{suite_path}:/pg/suite.yaml:ro",
        image,
        "pg",
        "run",
        "/pg/suite.yaml",
        "--agent",
        agent_in,
        "--adapter",
        adapter,
        "--out",
        "-",
    ]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if episodes is not None:
        cmd += ["--episodes", str(episodes)]
    return cmd


def image_digest(image: str) -> str:
    out = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{json .RepoDigests}}", image],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    try:
        digests: Sequence[str] = json.loads(out.stdout or "[]") or []
    except ValueError:
        digests = []
    return digests[0] if digests else image


class DockerBackend(Backend):
    name = "docker"

    def __init__(self, image: str, limits: DockerLimits | None = None) -> None:
        self.image = image
        self.limits = limits or DockerLimits()

    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        """Options: ``agent_path``, ``suite_path`` (required); ``adapter``, ``seed``, ``episodes``.

        The ``agent`` argument is unused: the agent is loaded inside the container.
        """
        if not docker_available():
            raise DockerError("docker is not available")
        name = f"pg-{uuid.uuid4().hex[:12]}"
        cmd = build_command(
            self.image,
            Path(options["agent_path"]),
            Path(options["suite_path"]),
            adapter=options.get("adapter", "gymnasium-policy"),
            seed=options.get("seed"),
            episodes=options.get("episodes"),
            limits=self.limits,
            name=name,
        )
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.limits.timeout_s, check=False
            )
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "kill", name], capture_output=True, check=False)
            raise DockerError(f"container exceeded {self.limits.timeout_s}s") from exc
        if proc.returncode != 0:
            raise DockerError(f"container exited {proc.returncode}: {proc.stderr[-2000:]}")
        scorecard: dict[str, Any] = json.loads(proc.stdout)
        scorecard["manifest"]["backend"] = "docker"
        scorecard["manifest"]["container_image"] = image_digest(self.image)
        return scorecard

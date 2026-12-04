"""Docker backend: the untrusted agent runs in a sandboxed container; the trusted runner,
environment, metrics, judge and Scorecard stay on the host.

The container runs only ``python -m provingground.worker`` and talks to the host over a
JSON-lines stdin/stdout channel (see :mod:`provingground.worker`): observations in, actions
out, every message size-capped and schema-checked. Agent code therefore cannot write or
alter the Scorecard.

Container defaults: ``--network none``, read-only root FS, all capabilities dropped,
``no-new-privileges``, non-root user, CPU / memory / PID limits, a per-call timeout and a
wall-clock limit for the whole run. Only a private copy of the agent file (or package
directory) is mounted, read-only. The image must have ``provingground`` installed (see
``docker/Dockerfile``).
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import tempfile
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from provingground.adapters.base import hash_path
from provingground.core import Agent, Backend, Suite
from provingground.runner import Runner
from provingground.suite import refuse_holdout
from provingground.worker import ProcessAgent, ProcessWorldModelAgent


class DockerError(RuntimeError):
    """Docker is missing, the container failed, or it timed out."""


@dataclass(frozen=True)
class DockerLimits:
    cpus: float = 1.0
    memory: str = "1g"
    pids: int = 256
    timeout_s: float = 900.0
    call_timeout_s: float = 30.0
    network: str = "none"
    tmpfs_size: str = "64m"


def docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "info"], capture_output=True, timeout=10, check=False
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):  # pragma: no cover - environment dependent
        return False


def stage_agent(agent_path: Path, dest: Path) -> str:
    """Copy only the agent file (or package dir) into ``dest``; return its in-container path.

    Symlinks are rejected (anywhere in a package directory too): following them could copy
    host files such as ``~/.ssh`` into the container.
    """
    agent_path = Path(os.path.abspath(agent_path))
    if agent_path.is_symlink():
        raise DockerError(f"agent path is a symlink, refusing to stage it: {agent_path}")
    if agent_path.is_dir():
        for root, dirs, files in os.walk(agent_path, followlinks=False):
            for entry in (*dirs, *files):
                if Path(root, entry).is_symlink():
                    raise DockerError(f"agent package contains a symlink: {Path(root, entry)}")
        shutil.copytree(
            agent_path,
            dest / agent_path.name,
            symlinks=True,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
    elif agent_path.is_file():
        shutil.copy2(agent_path, dest / agent_path.name, follow_symlinks=False)
    else:
        raise DockerError(f"agent not found: {agent_path}")
    return f"/pg/agent/{agent_path.name}"


def make_readable_in_container(staged: Path) -> None:
    """Let the container's unprivileged user (65534) read the staged copy, and nobody else write it.

    ``tempfile.mkdtemp`` creates a 0700 directory owned by the host user, which uid 65534
    cannot enter, so the worker could not even open the agent file. Every staged directory gets
    others read+search and every file others read; **group and other write are stripped from
    both** (``copy2``/``copytree`` preserve the source modes, so a 0777 source would otherwise
    stay writable by other local users), as are setuid, setgid and sticky bits. The mount is
    read-only inside the container. Other local users can still *read* the code while the run
    lasts (see docs/security-model.md): use a single-tenant host.
    """
    no_write = ~(stat.S_IWGRP | stat.S_IWOTH | stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX)
    # Bottom-up: a directory's contents are sanitised before the directory itself is opened up.
    for root, _dirs, files in os.walk(staged, followlinks=False, topdown=False):
        mode = stat.S_IMODE(os.stat(root).st_mode)
        os.chmod(root, (mode | stat.S_IROTH | stat.S_IXOTH) & no_write)
        for name in files:
            p = Path(root, name)
            if not p.is_symlink():
                os.chmod(p, (stat.S_IMODE(p.stat().st_mode) | stat.S_IROTH) & no_write)


def build_command(
    image: str,
    staged_dir: Path,
    agent_in_container: str,
    *,
    limits: DockerLimits = DockerLimits(),
    name: str | None = None,
    mode: str | None = None,
) -> list[str]:
    """The exact ``docker run`` argument list (no shell involved).

    ``mode`` is ``None`` (the default, the version-1 command) or ``"world-model"``, which adds
    ``--mode world-model`` for the version-2 worker protocol.
    """
    worker = ["--mode", mode] if mode else []
    return [
        "docker", "run", "--rm", "-i",
        "--name", name or f"pg-{uuid.uuid4().hex[:12]}",
        "--network", limits.network,
        "--read-only",
        "--tmpfs", f"/tmp:rw,noexec,nosuid,size={limits.tmpfs_size}",  # noqa: S108 - container path
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--user", "65534:65534",
        "--cpus", str(limits.cpus),
        "--memory", limits.memory,
        "--memory-swap", limits.memory,
        "--pids-limit", str(limits.pids),
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{staged_dir.resolve()}:/pg/agent:ro",
        image,
        "python", "-m", "provingground.worker", *worker, agent_in_container,
    ]  # fmt: skip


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
        self.last_prediction_log: list[dict[str, Any]] = []

    def make_agent(
        self, agent_path: Path, name: str | None = None, adapter: str = "gymnasium-policy"
    ) -> ProcessAgent:
        """Start the sandboxed worker container and return the host-side proxy.

        ``adapter`` is ``gymnasium-policy`` (an ``act``/``reset`` file, protocol 1) or
        ``world-model`` (a ``make_agent()`` file, protocol 2, needs an image whose worker
        speaks it).
        """
        if adapter not in {"gymnasium-policy", "world-model"}:
            raise DockerError(f"the docker backend does not run adapter {adapter!r}")
        if not docker_available():
            raise DockerError("docker is not available")
        staged = Path(tempfile.mkdtemp(prefix="pg-agent-"))
        container = f"pg-{uuid.uuid4().hex[:12]}"
        try:
            # stage_agent rejects symlinks before anything is hashed or read.
            inner = stage_agent(Path(agent_path), staged)
            source_hash = hash_path(Path(agent_path))
            make_readable_in_container(staged)
            # The fingerprint recorded in the Scorecard is of the source; the container runs
            # the staged copy, so check they are the same bytes before anything starts.
            if hash_path(staged / Path(agent_path).name) != source_hash:
                raise DockerError("the staged agent copy differs from the source")
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)
            raise
        world_model = adapter == "world-model"
        cmd = build_command(
            self.image,
            staged,
            inner,
            limits=self.limits,
            name=container,
            mode="world-model" if world_model else None,
        )

        def cleanup() -> None:
            subprocess.run(["docker", "rm", "-f", container], capture_output=True, check=False)
            shutil.rmtree(staged, ignore_errors=True)

        cls = ProcessWorldModelAgent if world_model else ProcessAgent
        try:
            return cls(
                cmd,
                str(agent_path),
                name=name,
                timeout=self.limits.call_timeout_s,
                on_close=cleanup,
                source_hash=source_hash,
            )
        except BaseException:
            cleanup()
            raise

    def run(self, agent: Agent, suite: Suite, **options: Any) -> Mapping[str, Any]:
        """Options: ``agent_path`` (required), ``agent_name``, ``adapter`` (``gymnasium-policy``,
        the default, or ``world-model``); the rest go to the Runner. After a world-model run
        the agent-reported prediction log is in :attr:`last_prediction_log`.

        The ``agent`` argument is ignored: the agent is loaded inside the container.
        """
        refuse_holdout(suite)
        proxy = self.make_agent(
            Path(options.pop("agent_path")),
            options.pop("agent_name", None),
            options.pop("adapter", "gymnasium-policy"),
        )
        timer = threading.Timer(self.limits.timeout_s, proxy.close)
        timer.start()
        try:
            return Runner(
                suite,
                proxy,
                backend="docker",
                container_image=image_digest(self.image),
                **options,
            ).run()
        finally:
            timer.cancel()
            if isinstance(proxy, ProcessWorldModelAgent):
                self.last_prediction_log = proxy.export_prediction_log()
            proxy.close()

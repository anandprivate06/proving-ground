import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from provingground.backends import docker as dk
from provingground.backends.remote import RemoteBackend
from provingground.core import Agent, Suite
from provingground.scorecard import validate
from provingground.suite import load_suite

from .conftest import EXAMPLES


def test_docker_command_is_sandboxed(tmp_path: Path) -> None:
    cmd = dk.build_command("img:1", tmp_path, "/pg/agent/a.py", name="n")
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
        " -i ",
    ):
        assert flag in joined
    assert f"{tmp_path.resolve()}:/pg/agent:ro" in joined
    assert cmd[-4:] == ["python", "-m", "provingground.worker", "/pg/agent/a.py"]
    assert "pg" not in cmd[cmd.index("img:1") + 1 :]  # the runner never runs in the container


def test_stage_agent_copies_only_the_agent(tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "agent.py").write_text("def act(o):\n    return 0\n")
    (src / "secret.env").write_text("TOKEN=x")
    dest = tmp_path / "dest"
    dest.mkdir()
    assert dk.stage_agent(src / "agent.py", dest) == "/pg/agent/agent.py"
    assert sorted(p.name for p in dest.iterdir()) == ["agent.py"]
    pkg_dest = tmp_path / "pkg"
    pkg_dest.mkdir()
    (src / "__pycache__").mkdir()
    assert dk.stage_agent(src, pkg_dest) == "/pg/agent/src"
    assert not (pkg_dest / "src" / "__pycache__").exists()
    with pytest.raises(dk.DockerError, match="not found"):
        dk.stage_agent(tmp_path / "missing.py", dest)


def test_docker_backend_runner_stays_on_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """Substitute `docker run` with a local worker process: the Scorecard is built host-side."""
    launched: list[list[str]] = []
    real_popen = subprocess.Popen

    def fake_popen(cmd: list[str], **kw: Any) -> Any:
        launched.append(cmd)
        agent_in = cmd[-1]
        staged = Path(cmd[cmd.index("-v") + 1].split(":")[0])
        local = staged / Path(agent_in).relative_to("/pg/agent")
        return real_popen([sys.executable, "-m", "provingground.worker", str(local)], **kw)

    def fake_run(cmd: list[str], **kw: Any) -> Any:
        if cmd[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(["img@sha256:" + "a" * 64]), "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(dk, "docker_available", lambda: True)
    monkeypatch.setattr("provingground.worker.subprocess.Popen", fake_popen)
    monkeypatch.setattr(dk.subprocess, "run", fake_run)
    loaded = load_suite("gridworld-demo")
    sc = dk.DockerBackend("img").run(
        None,  # type: ignore[arg-type]
        loaded.suite,
        agent_path=EXAMPLES / "greedy_agent.py",
        suite_hash=loaded.sha256,
        episodes=2,
    )
    validate(sc)
    assert sc["manifest"]["backend"] == "docker"
    assert sc["manifest"]["container_image"] == "img@sha256:" + "a" * 64
    assert sc["agent"]["adapter"] == "gymnasium-policy" and sc["agent"]["name"] == "greedy_agent"
    assert sc["results"][0]["success_rate"] == 1.0
    assert launched and launched[0][:2] == ["docker", "run"]


def test_docker_unavailable_and_image_digest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dk, "docker_available", lambda: False)
    with pytest.raises(dk.DockerError, match="not available"):
        dk.DockerBackend("img").run(None, Suite("s", "1", 0, ()), agent_path="x")  # type: ignore[arg-type]
    monkeypatch.setattr(
        dk.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "garbage", "")
    )
    assert dk.image_digest("img") == "img"


def test_docker_available_without_binary(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dk.shutil, "which", lambda name: None)
    assert dk.docker_available() is False


def test_remote_backend_interface() -> None:
    class Fake(RemoteBackend):
        def submit(self, agent: Agent, suite: Suite, **options: Any) -> str:
            return "run1"

        def fetch(self, run_id: str, *, timeout: float) -> Any:
            return {"run": run_id, "timeout": timeout}

    out = Fake().run(None, Suite("s", "1", 0, ()), timeout=5)  # type: ignore[arg-type]
    assert out == {"run": "run1", "timeout": 5.0}


def test_stage_agent_rejects_symlinks(tmp_path: Path) -> None:
    host_secret = tmp_path / "host_secret"
    host_secret.write_text("PRIVATE KEY")
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("def act(o):\n    return 0\n")
    (pkg / "id_rsa").symlink_to(host_secret)
    dest = tmp_path / "dest"
    dest.mkdir()
    with pytest.raises(dk.DockerError, match="symlink"):
        dk.stage_agent(pkg, dest)
    (pkg / "id_rsa").unlink()
    (pkg / "sub").mkdir()
    (pkg / "sub" / "etc").symlink_to("/etc", target_is_directory=True)
    with pytest.raises(dk.DockerError, match="symlink"):
        dk.stage_agent(pkg, dest)
    link = tmp_path / "agent.py"
    link.symlink_to(host_secret)
    with pytest.raises(dk.DockerError, match="symlink"):
        dk.stage_agent(link, dest)
    assert list(dest.iterdir()) == []


# Note: tests/test_worker_meta.py has smaller tests of the same two behaviours (mode stripping and
# the staged-hash check); these are the fuller regression versions. Both are kept on purpose.
def _modes(root: Path) -> dict[str, int]:
    import os
    import stat

    out = {str(root.name): stat.S_IMODE(root.stat().st_mode)}
    for base, dirs, files in os.walk(root):
        for n in (*dirs, *files):
            p = Path(base, n)
            out[str(p.relative_to(root.parent))] = stat.S_IMODE(p.stat().st_mode)
    return out


def test_staging_strips_group_other_write_and_special_bits(tmp_path: Path) -> None:
    import stat

    src = tmp_path / "agent_pkg"
    (src / "sub").mkdir(parents=True)
    f1, f2, f3 = src / "agent.py", src / "sub" / "helper.py", src / "sub" / "data.bin"
    for f in (f1, f2, f3):
        f.write_text("x = 1\n")
    f1.chmod(0o777)
    f2.chmod(0o666)
    f3.chmod(0o755)
    try:
        f3.chmod(0o755 | stat.S_ISUID | stat.S_ISGID)
    except OSError:  # pragma: no cover - platform dependent
        pass
    src.chmod(0o777)
    (src / "sub").chmod(0o777)
    try:
        (src / "sub").chmod(0o777 | stat.S_ISVTX | stat.S_ISGID)
    except OSError:  # pragma: no cover - platform dependent
        pass

    dest = tmp_path / "staged"
    dest.mkdir()
    dk.stage_agent(src, dest)
    dk.make_readable_in_container(dest)

    bad = stat.S_IWGRP | stat.S_IWOTH | stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX
    modes = _modes(dest)
    assert len(modes) >= 5
    for name, mode in modes.items():
        assert mode & bad == 0, f"{name} kept {oct(mode)}"
        assert mode & stat.S_IROTH, f"{name} not readable by others: {oct(mode)}"
    staged_pkg = dest / "agent_pkg"
    assert stat.S_IMODE(staged_pkg.stat().st_mode) & stat.S_IXOTH
    assert stat.S_IMODE((staged_pkg / "agent.py").stat().st_mode) == 0o755  # 0777 minus g/o write
    assert stat.S_IMODE((staged_pkg / "sub" / "helper.py").stat().st_mode) == 0o644
    assert stat.S_IMODE((staged_pkg / "sub" / "data.bin").stat().st_mode) == 0o755
    # the source is untouched
    assert stat.S_IMODE(f1.stat().st_mode) == 0o777


def test_staged_copy_hash_check_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the staged copy is altered after staging, no container is launched."""
    agent = tmp_path / "agent.py"
    agent.write_text("def make_agent():\n    return None\n")
    staged_dirs: list[Path] = []
    real_mkdtemp = dk.tempfile.mkdtemp
    real_readable = dk.make_readable_in_container

    def spy_mkdtemp(*a: Any, **kw: Any) -> str:
        d = real_mkdtemp(*a, **kw)
        staged_dirs.append(Path(d))
        return d

    def tamper(staged: Path) -> None:
        real_readable(staged)
        target = staged / "agent.py"
        target.chmod(0o644)
        target.write_text("def make_agent():\n    return 'evil'\n")

    launched: list[Any] = []
    monkeypatch.setattr(dk, "docker_available", lambda: True)
    monkeypatch.setattr(dk.tempfile, "mkdtemp", spy_mkdtemp)
    monkeypatch.setattr(dk, "make_readable_in_container", tamper)
    monkeypatch.setattr("provingground.worker.subprocess.Popen", lambda *a, **k: launched.append(a))
    with pytest.raises(dk.DockerError, match="differs from the source"):
        dk.DockerBackend("img").make_agent(agent)
    assert not launched
    assert staged_dirs and not staged_dirs[0].exists()  # the staged copy was removed

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "witness_branch.sh"
GIT = ["git", "-c", "user.name=t", "-c", "user.email=t@example.test"]


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        [*GIT, *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def script(
    cwd: Path, cmd: str, dest: Path, remote: str, **env: str
) -> subprocess.CompletedProcess[str]:
    e = {**os.environ, "WITNESS_REMOTE": remote, **env}
    return subprocess.run(
        ["bash", str(SCRIPT), cmd, str(dest)], cwd=cwd, env=e, capture_output=True, text=True
    )


@pytest.fixture
def repo(tmp_path: Path) -> tuple[Path, Path]:
    version = subprocess.run(["git", "--version"], capture_output=True, text=True).stdout
    parts = version.split()[2].split(".")
    if (int(parts[0]), int(parts[1])) < (2, 42):
        pytest.skip("git worktree add --orphan needs git 2.42")
    remote = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
    work = tmp_path / "work"
    subprocess.run(["git", "clone", "-q", str(remote), str(work)], check=True, capture_output=True)
    git(work, "commit", "-q", "--allow-empty", "-m", "init")
    git(work, "push", "-q", "origin", "HEAD:main")
    return work, remote


def put(dest: Path, name: str, text: str) -> None:
    (dest / "trust" / "sth" / name).write_text(text)


def test_orphan_publish_noop_and_existing_branch(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, remote = repo
    st = tmp_path / "st"
    r = script(work, "prepare", st, str(remote))
    assert r.returncode == 0 and "orphan" in r.stdout
    put(st, "5-20261203T050000Z.json", "{}\n")
    put(st, "latest", "5-20261203T050000Z.json\n")
    assert script(work, "publish", st, str(remote)).returncode == 0
    files = git(remote, "ls-tree", "-r", "--name-only", "sth-witness").split()
    assert files == ["trust/sth/5-20261203T050000Z.json", "trust/sth/latest"]
    # orphan: no relation to main
    assert git(remote, "rev-list", "--count", "sth-witness") == "1"
    # nothing changed: no new commit
    r = script(work, "publish", st, str(remote))
    assert r.returncode == 0 and "Nothing new" in r.stdout
    assert git(remote, "rev-list", "--count", "sth-witness") == "1"
    # a fresh runner: existing branch is checked out with its state, then extended
    git(work, "worktree", "remove", "--force", str(st))
    git(work, "branch", "-D", "sth-witness")
    st2 = tmp_path / "st2"
    assert script(work, "prepare", st2, str(remote)).returncode == 0
    assert (st2 / "trust/sth/latest").read_text() == "5-20261203T050000Z.json\n"
    put(st2, "6-20261204T050000Z.json", "{}\n")
    put(st2, "latest", "6-20261204T050000Z.json\n")
    assert script(work, "publish", st2, str(remote)).returncode == 0
    assert git(remote, "rev-list", "--count", "sth-witness") == "2"
    assert "github-actions[bot]" in git(remote, "log", "-1", "--format=%an", "sth-witness")


def test_remote_error_is_hard_not_a_fresh_baseline(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, _ = repo
    st = tmp_path / "st"
    r = script(work, "prepare", st, str(tmp_path / "no-such-remote.git"))
    assert r.returncode == 1 and "not guessing" in r.stderr
    assert not st.exists()


def test_require_state_refuses_missing_branch(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, remote = repo
    st = tmp_path / "st"
    r = script(work, "prepare", st, str(remote), WITNESS_REQUIRE_STATE="true")
    assert r.returncode == 1 and "bootstrapped" in r.stderr
    assert not st.exists()


def test_publish_refuses_unexpected_files(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, remote = repo
    st = tmp_path / "st"
    assert script(work, "prepare", st, str(remote)).returncode == 0
    put(st, "latest", "5-20261203T050000Z.json\n")
    put(st, "evil.sh", "x")
    r = script(work, "publish", st, str(remote))
    assert r.returncode == 1 and "unexpected files" in r.stderr
    assert git(remote, "branch", "--list", "sth-witness") == ""


def test_push_rejected_fails_the_publish(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, remote = repo
    st = tmp_path / "st"
    assert script(work, "prepare", st, str(remote)).returncode == 0
    put(st, "latest", "5-20261203T050000Z.json\n")
    hook = remote / "hooks" / "pre-receive"
    hook.write_text("#!/bin/sh\necho 'protected branch' >&2\nexit 1\n")
    hook.chmod(0o755)
    r = script(work, "publish", st, str(remote))
    assert r.returncode != 0
    assert git(remote, "branch", "--list", "sth-witness") == ""


def test_bad_usage(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, remote = repo
    assert script(work, "frobnicate", tmp_path / "x", str(remote)).returncode == 2


def test_publish_refuses_symlinks(repo: tuple[Path, Path], tmp_path: Path) -> None:
    work, remote = repo
    for link in ("latest", "5-20261203T050000Z.json"):
        st = tmp_path / f"st-{link[:3]}"
        assert script(work, "prepare", st, str(remote)).returncode == 0
        (st / "trust/sth" / link).symlink_to("/etc/passwd")
        r = script(work, "publish", st, str(remote))
        assert r.returncode == 1 and "unexpected files" in r.stderr
        git(work, "worktree", "remove", "--force", str(st))  # the orphan branch is unborn
    assert git(remote, "branch", "--list", "sth-witness") == ""


def test_publish_refuses_staged_symlink_mode(repo: tuple[Path, Path], tmp_path: Path) -> None:
    # Defence in depth: even if the name check were bypassed, mode 120000 is never committed.
    work, remote = repo
    st = tmp_path / "st"
    assert script(work, "prepare", st, str(remote)).returncode == 0
    put(st, "latest", "x\n")
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "find").write_text("#!/bin/sh\nexit 0\n")
    (fake / "find").chmod(0o755)
    (st / "trust/sth/latest").unlink()
    (st / "trust/sth/latest").symlink_to("/etc/passwd")
    env = {"PATH": f"{fake}:{os.environ['PATH']}"}
    r = script(work, "publish", st, str(remote), **env)
    assert r.returncode == 1 and "symlink" in r.stderr
    assert git(remote, "branch", "--list", "sth-witness") == ""

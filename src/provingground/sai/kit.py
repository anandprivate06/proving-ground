"""Vendor conformance kit (``pg sai conformance``): run one trace through the SAI conformance
checker and the hash-chain verifier and produce a JSON + HTML report with the achieved level.

The trace comes from a file, or from stdout of a command the vendor supplies (the command is run
without a shell, with a timeout and an output cap). The result is a *self-assessed* statement:
the kit is open source and the report is not signed. See ``docs/sai/conformance-kit.md``.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import signal
import subprocess  # nosec B404
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from html import escape
from io import BytesIO
from typing import Any

from provingground.assessment import SELF_ASSESSED
from provingground.sai.conformance import (
    ALL_LEVELS,
    LEVELS,
    MAX_FILE_BYTES,
    WM_LEVEL,
    check_file,
)
from provingground.sai.schemas import SAI_VERSION, SAI_VERSION_V02
from provingground.sai.trace import verify_trace

REPORT_VERSION = "1"
DEFAULT_TIMEOUT_S = 60.0


class KitError(RuntimeError):
    """The trace could not be obtained (command failed, timed out or produced too much)."""


MAX_TIMEOUT_S = 3600.0
BASE_ENV = ("PATH", "HOME", "LANG", "TMPDIR")


def check_timeout(value: float) -> float:
    """A usable timeout: finite, > 0 and at most :data:`MAX_TIMEOUT_S`."""
    if not math.isfinite(value) or value <= 0 or value > MAX_TIMEOUT_S:
        raise KitError(f"timeout must be a finite number of seconds in (0, {MAX_TIMEOUT_S:g}]")
    return float(value)


def child_env(pass_env: Sequence[str] = ()) -> dict[str, str]:
    """The environment the vendor command sees: a minimal base plus the names the caller opted
    into. Everything else (tokens, cloud credentials, ...) is withheld."""
    names = [*BASE_ENV, *pass_env]
    return {k: os.environ[k] for k in names if k in os.environ}


def _limit_output() -> None:  # pragma: no cover - runs in the child between fork and exec
    import resource

    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES + 1, MAX_FILE_BYTES + 1))


def _kill_group(proc: subprocess.Popen[bytes]) -> None:
    """SIGKILL the child's whole process group (the child leads its own session)."""
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)


def run_command(
    argv: Sequence[str],
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    pass_env: Sequence[str] = (),
) -> bytes:
    """Run ``argv`` (no shell) and return its stdout, the trace.

    The child gets a minimal environment (see :func:`child_env`), its own session, a hard
    timeout and an output cap; its whole process group is killed on timeout, on overflow and
    after it exits. It is not sandboxed: it inherits the working directory and runs with your
    privileges, so only run commands you trust. POSIX only.
    """
    if os.name != "posix":  # sessions, process groups and RLIMIT_FSIZE are POSIX-only
        raise KitError("--exec is POSIX-only (Linux or macOS); pass a trace file instead")
    if not argv:
        raise KitError("no command given")
    timeout_s = check_timeout(timeout_s)
    with tempfile.TemporaryFile() as out:
        try:
            # No shell, argv list, minimal env, own process group, timeout + output cap (docs).
            proc = subprocess.Popen(  # noqa: S603  # nosec B603
                list(argv),
                stdout=out,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                env=child_env(pass_env),
                start_new_session=True,
                preexec_fn=_limit_output,
            )
        except OSError as exc:
            raise KitError(f"cannot run {argv[0]!r}: {exc.strerror or exc}") from exc
        try:
            deadline = time.monotonic() + timeout_s
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    raise KitError(f"command timed out after {timeout_s:g}s")
                if os.fstat(out.fileno()).st_size > MAX_FILE_BYTES:
                    raise KitError(f"command output exceeds {MAX_FILE_BYTES} bytes")
                time.sleep(0.005)
        finally:
            _kill_group(proc)  # also reaps stragglers (grandchildren) after a normal exit
            proc.wait()
        if os.fstat(out.fileno()).st_size > MAX_FILE_BYTES:  # also the RLIMIT_FSIZE stop
            raise KitError(f"command output exceeds {MAX_FILE_BYTES} bytes")
        if proc.returncode != 0:
            raise KitError(f"command exited with status {proc.returncode}")
        out.seek(0)
        return out.read(MAX_FILE_BYTES + 1)


def redact_command(argv: Sequence[str], *, record_argv: bool = False) -> list[str]:
    """What a report records of the command: all of it with ``record_argv``, else only
    ``argv[0]`` and the number of redacted arguments (arguments can carry secrets)."""
    if record_argv or len(argv) <= 1:
        return list(argv)
    return [argv[0], f"<{len(argv) - 1} args redacted>"]


def build_report(
    data: bytes,
    *,
    requested_level: str | None = None,
    require_chain: bool = False,
    source: str = "file",
    command: Sequence[str] | None = None,
    record_argv: bool = False,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Check ``data`` (JSON Lines) and return the report dict.

    ``passed``: the requested level (default ``basic``; ``wm`` for SAI-WM) is met and the hash
    chain is ``verified`` (or ``absent``, unless ``require_chain``). A chain that is present but
    broken always fails. ``sai_wm`` reports SAI-WM; ``sai_version`` is ``"0.2"`` when the trace
    holds a v0.2 message (SAI-WM errors are then listed under ``conformance.wm_errors``).
    """
    if requested_level is not None and requested_level not in ALL_LEVELS:
        raise ValueError(f"unknown level {requested_level!r}")
    conf = check_file(BytesIO(data))
    chain = verify_trace(BytesIO(data), keep_messages=True)
    has_chain = any(("hash" in m or "prev_hash" in m) for m in chain.messages)
    if chain.ok:
        status = "verified"
    elif not has_chain and chain.messages:
        status = "absent"
    else:
        status = "failed"
    level_ok = conf.passes(requested_level)
    chain_ok = status == "verified" or (status == "absent" and not require_chain)
    stamp = (now or datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
    report: dict[str, Any] = {
        "report_version": REPORT_VERSION,
        "tool": "pg sai conformance",
        "sai_version": SAI_VERSION_V02 if SAI_VERSION_V02 in conf.versions else SAI_VERSION,
        "assessment": SELF_ASSESSED,
        "created_at": stamp,
        "input": {
            "source": source,
            "command": redact_command(command, record_argv=record_argv) if command else None,
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        },
        "requested_level": requested_level,
        "achieved_level": conf.level or "none",
        "levels": {lvl: conf.passes(lvl) for lvl in LEVELS},
        "conformance": {
            "messages": conf.messages,
            "traces": conf.traces,
            "errors": [e.to_dict() for e in conf.errors],
        },
        "chain": {
            "status": status,
            "required": require_chain,
            "count": chain.count,
            "head": chain.head,
            "errors": [e.to_dict() for e in chain.errors] if status == "failed" else [],
        },
        "passed": level_ok and chain_ok,
    }
    if conf.has_v02 or requested_level == WM_LEVEL:
        report["sai_wm"] = conf.sai_wm
        report["conformance"]["wm_errors"] = [e.to_dict() for e in conf.wm_errors]
    harness = sum(1 for m in chain.messages if isinstance(m, dict) and "shift_context" in m)
    if harness:
        report["harness_fields"] = {
            "shift_context_messages": harness,
            "note": "self-asserted by the trace producer: only a Proving Ground harness run "
            "vouches for shift_context",
        }
    return report


CSS = (
    "body{font:16px/1.5 system-ui,sans-serif;max-width:60rem;margin:0 auto;padding:1rem}"
    "table{border-collapse:collapse;width:100%;margin:1rem 0}"
    "th,td{border:1px solid #888;padding:.4rem .6rem;text-align:left;vertical-align:top}"
    "caption{text-align:left;font-weight:600}code{word-break:break-all}"
    ".badge{display:inline-block;border:2px solid currentColor;border-radius:.4rem;"
    "padding:.1rem .6rem;font-weight:700}"
    "@media (prefers-color-scheme:dark){body{background:#121212;color:#eee}}"
)


def _row(*cells: Any) -> str:
    return "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in cells) + "</tr>"


def render_html(report: dict[str, Any]) -> str:
    """Self-contained, accessible HTML (no scripts or external assets; everything escaped)."""
    verdict = "PASS" if report["passed"] else "FAIL"
    inp, chain, conf = report["input"], report["chain"], report["conformance"]
    levels = "".join(
        f"<tr><th scope='row'>{escape(lvl)}</th><td>{'met' if ok else 'not met'}</td></tr>"
        for lvl, ok in report["levels"].items()
    )
    if report["sai_version"] != SAI_VERSION or report["requested_level"] == "wm":
        levels += (
            "<tr><th scope='row'>SAI-WM (world model)</th>"
            f"<td>{'met' if report.get('sai_wm') else 'not met'}</td></tr>"
        )
        errs_wm = conf.get("wm_errors", [])
        conf = {**conf, "errors": [*conf["errors"], *errs_wm]}
    errs = (
        "".join(
            _row(e["level"], e["line"] or "stream", e["code"], e["message"]) for e in conf["errors"]
        )
        or "<tr><td colspan='4'>none</td></tr>"
    )
    chain_errs = "".join(_row(e["line"], e["code"], e["message"]) for e in chain["errors"])
    cmd = " ".join(inp["command"]) if inp["command"] else "(file)"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>SAI v{escape(report["sai_version"])} conformance report</title><style>{CSS}</style></head>
<body><main>
<h1>SAI v{escape(report["sai_version"])} conformance report</h1>
<p role="status"><strong>{verdict}</strong> &middot; achieved level:
<span class="badge">{escape(report["achieved_level"])}</span>
(requested: {escape(str(report["requested_level"] or "basic"))})</p>
<p><span class="badge">{escape(report["assessment"])}</span> {escape(report["created_at"])}</p>
<table><caption>Input</caption><tbody>
<tr><th scope="row">Source</th><td>{escape(inp["source"])}: {escape(cmd)}</td></tr>
<tr><th scope="row">Bytes</th><td>{inp["bytes"]}</td></tr>
<tr><th scope="row">sha256</th><td><code>{escape(inp["sha256"])}</code></td></tr>
<tr><th scope="row">Messages / traces</th><td>{conf["messages"]} / {conf["traces"]}</td></tr>
</tbody></table>
<table><caption>Levels</caption><thead><tr><th scope="col">Level</th><th scope="col">Result</th></tr></thead><tbody>{levels}</tbody></table>
<table><caption>Hash chain</caption><tbody>
<tr><th scope="row">Status</th><td>{escape(chain["status"])}{" (required)" if chain["required"] else ""}</td></tr>
<tr><th scope="row">Head</th><td><code>{escape(str(chain["head"]))}</code></td></tr>
</tbody></table>
{f"<table><caption>Chain errors</caption><thead><tr><th scope='col'>Line</th><th scope='col'>Code</th><th scope='col'>Message</th></tr></thead><tbody>{chain_errs}</tbody></table>" if chain_errs else ""}
<table><caption>Conformance errors</caption><thead><tr><th scope="col">Level</th><th scope="col">Line</th><th scope="col">Code</th><th scope="col">Message</th></tr></thead><tbody>{errs}</tbody></table>
{"<p>Harness-only fields (<code>shift_context</code>) in this trace are self-asserted by its producer; only a Proving Ground harness run vouches for them.</p>" if report.get("harness_fields") else ""}
<p>This report is a vendor self-assessment produced by the open-source kit. It is not signed and is not a VEXLARI certification.</p>
</main></body></html>
"""

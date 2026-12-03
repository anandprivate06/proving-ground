"""Vendor conformance kit (``pg sai conformance``): run one trace through the SAI conformance
checker and the hash-chain verifier and produce a JSON + HTML report with the achieved level.

The trace comes from a file, or from stdout of a command the vendor supplies (the command is run
without a shell, with a timeout and an output cap). The result is a *self-assessed* statement:
the kit is open source and the report is not signed. See ``docs/sai/conformance-kit.md``.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from html import escape
from io import BytesIO
from typing import Any

from provingground.assessment import SELF_ASSESSED
from provingground.sai.conformance import LEVELS, MAX_FILE_BYTES, check_file
from provingground.sai.schemas import SAI_VERSION
from provingground.sai.trace import verify_trace

REPORT_VERSION = "1"
DEFAULT_TIMEOUT_S = 60.0


class KitError(RuntimeError):
    """The trace could not be obtained (command failed, timed out or produced too much)."""


def run_command(argv: Sequence[str], *, timeout_s: float = DEFAULT_TIMEOUT_S) -> bytes:
    """Run ``argv`` (no shell) and return its stdout, the trace. Hard timeout and size cap."""
    if not argv:
        raise KitError("no command given")
    with tempfile.TemporaryFile() as out:
        try:
            proc = subprocess.Popen(  # noqa: S603 - vendor-supplied argv, shell=False
                list(argv), stdout=out, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL
            )
        except OSError as exc:
            raise KitError(f"cannot run {argv[0]!r}: {exc.strerror or exc}") from exc
        deadline = time.monotonic() + timeout_s
        while proc.poll() is None:
            if time.monotonic() > deadline:
                proc.kill()
                proc.wait()
                raise KitError(f"command timed out after {timeout_s:g}s")
            if os.fstat(out.fileno()).st_size > MAX_FILE_BYTES:
                proc.kill()
                proc.wait()
                raise KitError(f"command output exceeds {MAX_FILE_BYTES} bytes")
            time.sleep(0.02)
        if proc.returncode != 0:
            raise KitError(f"command exited with status {proc.returncode}")
        out.seek(0)
        data = out.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise KitError(f"command output exceeds {MAX_FILE_BYTES} bytes")
    return data


def build_report(
    data: bytes,
    *,
    requested_level: str | None = None,
    require_chain: bool = False,
    source: str = "file",
    command: Sequence[str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Check ``data`` (JSON Lines) and return the report dict.

    ``passed``: the requested level (default ``basic``) is met and the hash chain is
    ``verified`` (or ``absent``, unless ``require_chain``). A chain that is present but broken
    always fails.
    """
    if requested_level is not None and requested_level not in LEVELS:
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
    return {
        "report_version": REPORT_VERSION,
        "tool": "pg sai conformance",
        "sai_version": SAI_VERSION,
        "assessment": SELF_ASSESSED,
        "created_at": stamp,
        "input": {
            "source": source,
            "command": list(command) if command else None,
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
<p>This report is a vendor self-assessment produced by the open-source kit. It is not signed and is not a VEXLARI certification.</p>
</main></body></html>
"""

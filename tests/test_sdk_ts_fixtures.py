"""Cross-language fixtures for sdk/ts: a trace written by the Python reference (checked by the
TypeScript tests) and a trace written by the TypeScript SDK (checked here)."""

from __future__ import annotations

import io
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from provingground.sai.trace import TraceRecorder, verify_trace

FIX = Path(__file__).resolve().parents[1] / "sdk" / "ts" / "test" / "fixtures"
TRACE_ID = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"


def build() -> TraceRecorder:
    t0 = datetime(2026, 12, 4, 9, 0, 0, tzinfo=UTC)
    ticks = iter(t0 + timedelta(milliseconds=250 * i) for i in range(100))
    rec = TraceRecorder(
        agent_id="py-ref",
        suite="demo",
        agent_version="1",
        trace_id=TRACE_ID,
        clock=lambda: next(ticks),
    )
    rec.append("observation", "env-1", {"observation": [0, 1.5, -0.0], "note": "café ☃"})
    rec.append(
        "tool_call",
        "env-1",
        {"call_id": "call-1", "tool": "search", "arguments": {"q": "x"}},
        domain="tool-agent",
        metrics={"latency_ms": 12.5},
    )
    rec.append(
        "tool_result",
        "env-1",
        {"call_id": "call-1", "result": {"ok": True}},
        domain="tool-agent",
        safety={"violations": [{"rule": "r", "severity": "low"}]},
        metrics={"latency_ms": 3},
    )
    # JCS edge cases: key order by UTF-16 code units, number formats, escapes
    rec.append(
        "action",
        "env-1",
        {
            "ﬁ": 1,
            "\U0001f600": 2,
            "b": 3,
            "a": 4,
            "é": 5,
            "nums": [1e21, 1e-7, 0.1, 100, 1.5e300, 123456789012345680000.0, 4.35, -0.0],
            "esc": 'tab\tquote"back\\slash\u0001\u2028 end',
        },
        metrics={"t": 1},
    )
    rec.append("event", "env-1", {"event": "episode_start"})
    return rec


def test_python_trace_fixture_is_current() -> None:
    rec = build()
    data = rec.to_bytes()
    result = verify_trace(io.BytesIO(data))
    assert result.ok
    expected = {"head": result.head, "count": result.count, "sha256": result.sha256}
    FIX.mkdir(parents=True, exist_ok=True)
    if os.environ.get("PG_UPDATE_SNAPSHOTS") == "1":  # pragma: no cover - maintenance path
        (FIX / "python-trace.jsonl").write_bytes(data)
        (FIX / "python-trace.expected.json").write_text(json.dumps(expected, indent=2) + "\n")
    assert (FIX / "python-trace.jsonl").read_bytes() == data
    assert json.loads((FIX / "python-trace.expected.json").read_text()) == expected


def test_ts_written_trace_verifies_in_python() -> None:
    path = FIX / "ts-trace.jsonl"
    result = verify_trace(io.BytesIO(path.read_bytes()))
    assert result.ok, result.errors
    assert result.count == 6
    assert result.sai_level == "full"
    expected = json.loads((FIX / "ts-trace.expected.json").read_text())
    assert {"head": result.head, "count": result.count, "sha256": result.sha256} == expected

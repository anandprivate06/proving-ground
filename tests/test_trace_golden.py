"""Golden digests: trace bytes, chain head and Scorecard content must not change (ADR-0010).

Guards the trace hot path (single canonicalisation, cached lines, envelope fast path): every
optimisation must leave these hashes, and ``verify_trace``, untouched.
"""

from __future__ import annotations

import functools
import hashlib
import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from provingground.jcs import canonicalize
from provingground.runner import Runner
from provingground.sai import validate_message
from provingground.sai.trace import TraceRecorder, verify_trace

from .test_sai_trace import grid_runner, tool_runner

TRACE_ID = "11111111-2222-4333-8444-555555555555"
T0 = datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=UTC)

# sha256 of the trace file, chain head, and sha256 of the Scorecard (created_at removed).
GOLDEN = {
    "grid": (
        "3ec15a75a03c23f1c1e606b9d54fe4f29195ed83b7f0ad0b061445cff0e95e7c",
        "f4e1a248f271ecc5a6cb79e4647bf6fc58bb896ef6847f8fe1c5b9cd01a3b0f7",
        "851e8dbcf7542d5d9eaaea6ed275e0113d9823fd58f9c7eaee99f3c25af7ab3d",
    ),
    "tool": (
        "7647d980f8f2b93b1bfd360d84f05160152857afe9919dc15df70792359ac612",
        "1a12236112877c6622dc71e72b678f68b56b112feb0ce601ac62cba7227a4e87",
        "d045ab36b31bbd99504c1c03d9d150562c38eb73e3f0c03cbba048c3499e83da",
    ),
    "recorder": (
        "3142a2ea235a1d59bf2de3686f2de9b1fbb99edad2bc80541bf2a5fa7cbcec42",
        "b7aa7d60033f2c63fe5e8636b8d535f82cec13bb4e2247b5eedd3d25cb73b22a",
        "-",
    ),
}


def _clock() -> Any:
    ticks = iter(range(10**6))
    return lambda: T0 + timedelta(microseconds=7 * next(ticks))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digests(runner: Runner, monkeypatch: pytest.MonkeyPatch) -> tuple[str, str, str]:
    # The harness version is recorded in the manifest and in Scoring v1 evidence; pin it so the
    # golden digests don't change on every release (they guard encoding, not the version string).
    monkeypatch.setattr("provingground.runner.__version__", "0.0.0-golden")
    monkeypatch.setattr("provingground.envs.gridworld.GridWorld.version", "0.0.0-golden")
    monkeypatch.setattr("provingground.envs.tool_sandbox.ToolSandbox.version", "0.0.0-golden")
    counter = iter(range(10**7))
    monkeypatch.setattr("provingground.runner.time.perf_counter", lambda: next(counter) * 0.001)
    monkeypatch.setattr("provingground.runner.time.process_time", lambda: next(counter) * 0.0005)
    monkeypatch.setattr(
        "provingground.runner.TraceRecorder",
        functools.partial(TraceRecorder, trace_id=TRACE_ID, clock=_clock()),
    )
    runner.trace = TraceRecorder(
        agent_id=runner.trace.agent_id,  # type: ignore[union-attr]
        suite=runner.trace.suite,  # type: ignore[union-attr]
        agent_version=runner.trace.agent_version,  # type: ignore[union-attr]
        trace_id=TRACE_ID,
        clock=_clock(),
    )
    sc = runner.run()
    rec = runner.trace
    assert rec is not None
    data = rec.to_bytes()
    result = verify_trace(io.BytesIO(data), sc)
    assert result.ok, result.errors
    for volatile in ("created_at", "scorecard_id"):  # differ per run
        sc.pop(volatile, None)
    for machine in ("hardware", "python", "platform", "harness_version"):  # per machine/release
        sc["manifest"].pop(machine, None)
    return _sha(data), rec.head, _sha(canonicalize(json.loads(json.dumps(sc))))


class _Odd:
    def __str__(self) -> str:
        return "odd"


def _recorder() -> TraceRecorder:
    rec = TraceRecorder("agent-é", suite="s", agent_version="v1", trace_id=TRACE_ID, clock=_clock())
    big = 2**70
    rec.append("event", "env", {"event": "start", "n": big, "nan": float("nan"), "t": (1, 2)})
    rec.append("observation", "env", {"observation": [0.1, 1e21, 1e-7, -0.0, 123456789.125]})
    rec.append(
        "action",
        "env",
        {"action": 1, "\U0001f600": "x", "￿": "y", "a\ud800": "lone surrogate \ud800"},
        safety={"violations": [{"rule": "r", "severity": "high", "detail": "d"}]},
        metrics={"latency_ms": 1.5, "bad": float("inf")},
    )
    rec.append("event", "env", {"huge": "x" * 70_000})  # exceeds the line cap -> truncated marker
    rec.append("event", "env", {"o": _Odd()}, domain="generic")
    return rec


def test_recorder_golden() -> None:
    rec = _recorder()
    data = rec.to_bytes()
    assert (_sha(data), rec.head) == GOLDEN["recorder"][:2]
    # the cached lines equal a fresh canonicalisation of every message
    assert data == b"".join(canonicalize(m) + b"\n" for m in rec.messages)
    assert all(validate_message(m) == [] for m in rec.messages)
    assert rec.summary()["sha256"] == _sha(data)
    assert verify_trace(io.BytesIO(data)).ok


def test_grid_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _digests(grid_runner(), monkeypatch) == GOLDEN["grid"]


def test_tool_golden(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _digests(tool_runner(), monkeypatch) == GOLDEN["tool"]


def test_envelope_fast_path_agrees_with_schema() -> None:
    """Whatever the shortcut accepts, the full JSON Schema accepts; mutations stay in step."""
    from provingground.sai.schemas import _is_plain_envelope, _message_validator

    base = _recorder().messages[2]
    mutations: list[Any] = [
        {},
        {"kind": "nope"},
        {"kind": ["x"]},
        {"step": -1},
        {"step": True},
        {"step": 1.0},
        {"trace_id": "x"},
        {"trace_id": TRACE_ID + "\n"},
        {"prev_hash": "a" * 64 + "\n"},
        {"hash": "A" * 64},
        {"agent": {"id": ""}},
        {"agent": {"version": "1"}},
        {"agent": {"id": "a", "x": "1"}},
        {"env": {"id": "e", "suite": 3}},
        {"payload": []},
        {"safety": {"violations": [{"rule": "", "severity": "low"}]}},
        {"safety": {"violations": [{"rule": "r", "severity": "meh"}]}},
        {"safety": {"violations": [{"rule": "r", "severity": "low", "extra": 1}]}},
        {"safety": {"violations": "x", "more": 1}},
        {"metrics": {"a": True}},
        {"metrics": {"a": "1"}},
        {"metrics": {"a": float("nan")}},
        {"domain": "Bad"},
        {"domain": "ok-1"},
        {"payload_schema": 1},
        {"x-ext": 1},
        {"unknown": 1},
        {"parent_trace_id": TRACE_ID},
        {"parent_trace_id": 5},
        {"timestamp": "2026-01-01T00:00:00+00:00"},
        {"sai_version": "0.2"},
    ]
    validator = _message_validator()
    cases = [base] + [{**base, **m} for m in mutations]
    cases += [{k: v for k, v in base.items() if k != key} for key in base]
    cases += [None, [], "x", {"payload": {}}]
    for case in cases:
        slow_ok = validator.is_valid(case)
        if _is_plain_envelope(case):
            assert slow_ok, case
        assert (validate_message(case) == []) == slow_ok, case


def test_number_subclasses_do_not_leak_repr() -> None:
    class F(float):
        def __repr__(self) -> str:
            return "F!"

    class I(int):  # noqa: E742
        def __repr__(self) -> str:
            return "I!"

        __str__ = __repr__

    assert canonicalize(F(1.5)) == b"1.5"
    assert canonicalize([F(2.0), I(7)]) == b"[2,7]"
    assert canonicalize(I(2**60)) == canonicalize(float(2**60))


def test_numpy_scalars_are_plain_json() -> None:
    np = pytest.importorskip("numpy")
    from provingground.sai.trace import finite_metrics, plain

    assert canonicalize(np.float64(0.5)) == b"0.5"
    metrics = finite_metrics(
        {
            "a": np.float64(0.5),
            "b": np.float32(0.25),
            "c": np.int64(3),
            "d": np.bool_(True),
            "e": np.float64("nan"),
        }
    )
    assert metrics == {"a": 0.5, "b": 0.25, "c": 3}
    assert all(type(v) in (int, float) for v in metrics.values())
    assert plain({"x": np.float32(1.5), "y": np.int64(2), "z": np.bool_(False)}) == {
        "x": 1.5,
        "y": 2,
        "z": False,
    }
    rec = TraceRecorder("a", trace_id=TRACE_ID, clock=_clock())
    rec.append("action", "e", {"action": np.int64(1)}, metrics={"m": np.float64(0.5)})
    line = json.loads(rec.to_bytes())
    assert line["metrics"] == {"m": 0.5} and line["payload"] == {"action": 1}

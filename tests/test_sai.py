from __future__ import annotations

import copy
import json
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.cli import main
from provingground.sai import (
    check_jsonl,
    check_stream,
    domain_registry,
    load_domain_schema,
    load_message_schema,
    validate_message,
)
from provingground.sai.schemas import validate_payload

from .conftest import ROOT

FIX = ROOT / "tests" / "fixtures" / "sai"
T = "11111111-1111-4111-8111-111111111111"
C = "22222222-2222-4222-8222-222222222222"


def msgs(name: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (FIX / f"{name}.jsonl").read_text().splitlines()]


def codes(report: Any) -> set[str]:
    return {e.code for e in report.errors}


# ---- schemas -------------------------------------------------------------------------------


def test_all_schemas_are_valid_2020_12() -> None:
    schemas = [load_message_schema()] + [load_domain_schema(d) for d in domain_registry()]
    assert len(schemas) == 4
    for s in schemas:
        jsonschema.Draft202012Validator.check_schema(s)
        assert s["$schema"].endswith("2020-12/schema")


def test_registry_covers_adapters_not_later_domains() -> None:
    assert set(domain_registry()) == {"generic", "gymnasium", "tool-agent"}
    with pytest.raises(KeyError):
        load_domain_schema("finance")


def test_envelope_rejections() -> None:
    good = msgs("basic_valid")[0]
    assert validate_message(good) == []
    for key, value in [
        ("sai_version", "0.2"),
        ("trace_id", "nope"),
        ("step", -1),
        ("step", 1.5),
        ("timestamp", "2026-12-03T10:00:00+00:00"),
        ("kind", "other"),
        ("agent", {"version": "1"}),
        ("env", {"id": "e", "extra": 1}),
        ("payload", [1]),
        ("metrics", {"a": "x"}),
        ("safety", {"violations": [{"rule": "r", "severity": "meh"}]}),
        ("unknown", 1),
    ]:
        bad = {**good, key: value}
        assert validate_message(bad), key
    missing = {k: v for k, v in good.items() if k != "parent_trace_id"}
    assert validate_message(missing)
    assert validate_message("not an object")


def test_extension_and_reserved_fields_accepted() -> None:
    good = {**msgs("basic_valid")[0], "x-note": {"a": 1}, "prev_hash": "a" * 64, "hash": "b" * 64}
    assert validate_message(good) == []


def test_payload_validation() -> None:
    base = msgs("full_valid")
    assert validate_payload(base[1]) == []
    unknown = {**base[0], "domain": "no-such-domain"}
    assert "unknown domain" in validate_payload(unknown)[0]
    wrong_uri = {**base[0], "payload_schema": "https://example.com/x.json"}
    assert "does not match" in validate_payload(wrong_uri)[0]
    right_uri = {**base[0], "payload_schema": load_domain_schema("gymnasium")["$id"]}
    assert validate_payload(right_uri) == []
    bad_type = {**base[0], "payload": {"observation": "text"}}
    assert validate_payload(bad_type)
    missing_key = {**base[0], "payload": {"reward": 1}}
    assert "requires key" in validate_payload(missing_key)[0]


# ---- conformance levels --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "level"),
    [
        ("standard_fail_timestamps", "basic"),
        ("basic_valid", "standard"),  # generic payloads, ordered: no metrics so not full
        ("standard_valid", "standard"),
        ("full_valid", "full"),
    ],
)
def test_fixtures_reach_expected_level(name: str, level: str) -> None:
    report = check_stream(msgs(name))
    assert report.level == level
    assert report.passes(level)
    if level != "full":
        assert not report.passes("full")


def test_full_fixture_has_no_errors_and_two_traces() -> None:
    report = check_stream(msgs("full_valid"))
    assert report.errors == []
    assert (report.messages, report.traces) == (6, 2)
    assert "metrics-missing" in codes(check_stream(msgs("basic_valid")))


def test_invalid_envelope_is_none() -> None:
    report = check_stream(msgs("invalid_envelope"))
    assert report.level is None
    assert not report.passes()
    assert "envelope" in codes(report)
    assert "missing-kind" in codes(report)


def test_empty_stream() -> None:
    report = check_stream([])
    assert report.level is None
    assert codes(report) == {"empty"}


def test_non_dict_message() -> None:
    assert check_stream([42]).level is None


def test_standard_failures() -> None:
    report = check_stream(msgs("standard_fail_timestamps"))
    assert report.level == "basic"
    assert "timestamp-order" in codes(report)
    m = msgs("basic_valid")
    m[1]["step"] = 0
    assert "step-order" in codes(check_stream(m))
    m = msgs("standard_valid")
    m[2]["safety"] = {"violations": [{"rule": "r", "severity": "nope"}]}
    assert check_stream(m).level is None  # invalid safety block is an envelope error
    m = msgs("standard_valid")
    m[0]["payload"] = {"reward": 1}
    r = check_stream(m)
    assert r.level == "basic"
    assert "payload" in codes(r)


def test_invalid_calendar_timestamp_is_basic_error() -> None:
    m = msgs("basic_valid")
    m[0]["timestamp"] = "2026-13-45T10:00:00Z"
    assert check_stream(m).level is None


def test_full_failures() -> None:
    report = check_stream(msgs("full_fail_unpaired"))
    assert report.level == "standard"
    assert {"result-unpaired", "call-unpaired"} <= codes(report)

    m = msgs("full_valid")
    m[1]["payload"].pop("call_id")
    assert "call-id-missing" in codes(check_stream(m))

    m = msgs("full_valid")
    m.insert(2, copy.deepcopy(m[1]))
    m[2]["step"] = 2
    for later in m[3:]:
        if later["trace_id"] == T:
            later["step"] += 1
    assert "call-id-duplicate" in codes(check_stream(m))

    m = msgs("full_valid")
    del m[2]["metrics"]
    assert "metrics-missing" in codes(check_stream(m))

    m = msgs("full_valid")
    m[4]["parent_trace_id"] = m[5]["parent_trace_id"] = "33333333-3333-4333-8333-333333333333"
    assert check_stream(m).level == "full"  # parent outside the file is allowed
    assert check_stream(m[4:]).level == "full"  # child-trace-only file

    m = msgs("full_valid")
    m[4]["parent_trace_id"] = C
    m[5]["parent_trace_id"] = C
    assert "parent-cycle" in codes(check_stream(m))

    m = msgs("full_valid")
    for x in m[:4]:
        x["parent_trace_id"] = C  # T -> C and C -> T
    assert "parent-cycle" in codes(check_stream(m))

    m = msgs("full_valid")
    m[5]["parent_trace_id"] = None
    assert "parent-inconsistent" in codes(check_stream(m))

    m = msgs("full_valid")
    m[0]["step"] = 5
    assert "step-contiguous" in codes(check_stream(m))


def test_trace_id_case_is_normalised() -> None:
    m = msgs("full_valid")
    for x in m:
        x["trace_id"] = x["trace_id"].upper()
    assert check_stream(m).level == "full"


# ---- JSON Lines + CLI ---------------------------------------------------------------------


def test_check_jsonl_handles_blank_and_bad_lines() -> None:
    lines = ["", json.dumps(msgs("basic_valid")[0]), "{not json", "[" * 200 + "]" * 200]
    report = check_jsonl(lines)
    assert report.level is None
    bad = [e for e in report.errors if e.code == "json"]
    assert [e.line for e in bad] == [3, 4]


def test_cli_default_reports_highest(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sai", "check", str(FIX / "full_valid.jsonl")]) == 0
    out = capsys.readouterr().out
    assert "conformance: full" in out


def test_cli_level_pass_and_fail(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sai", "check", str(FIX / "standard_valid.jsonl"), "--level", "standard"]) == 0
    assert "requested standard: PASS" in capsys.readouterr().out
    assert main(["sai", "check", str(FIX / "standard_valid.jsonl"), "--level", "full"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out
    assert "metrics-missing" in out
    assert main(["sai", "check", str(FIX / "invalid_envelope.jsonl")]) == 1
    assert "none" in capsys.readouterr().out


def test_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["sai", "check", str(FIX / "full_fail_unpaired.jsonl"), "--level", "full", "--json"])
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    assert data["level"] == "standard"
    assert data["passed"] is False
    assert data["requested_level"] == "full"
    assert {e["code"] for e in data["errors"]} >= {"result-unpaired"}
    # errors above the requested level are not listed
    rc = main(["sai", "check", str(FIX / "full_fail_unpaired.jsonl"), "--level", "basic", "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out)["errors"] == []


def test_cli_missing_file(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sai", "check", "/nonexistent/x.jsonl"]) == 2
    assert "error:" in capsys.readouterr().err


# ---- packaging ----------------------------------------------------------------------------


def test_schemas_ship_in_wheel(tmp_path: Path) -> None:
    proc = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path), str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        pytest.skip(f"cannot build a wheel offline: {proc.stderr[-200:]}")
    wheel = next(tmp_path.glob("*.whl"))
    names = set(zipfile.ZipFile(wheel).namelist())
    for rel in [
        "v0.1/message.schema.json",
        "domains/index.json",
        "domains/generic.json",
        "domains/gymnasium.json",
        "domains/tool-agent.json",
    ]:
        assert f"provingground/sai/schemas/{rel}" in names


# ---- hardening ----------------------------------------------------------------------------


def test_unresolved_ref_is_never_fetched(monkeypatch: pytest.MonkeyPatch) -> None:
    import urllib.request

    from provingground.sai.schemas import make_validator

    def boom(*a: Any, **k: Any) -> None:
        raise AssertionError("network fetch attempted")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    validator = make_validator({"$ref": "http://example.invalid/x.json"})
    with pytest.raises(Exception, match=r"nresolvable|example\.invalid"):
        list(validator.iter_errors({}))


def test_float_step_rejected() -> None:
    m = msgs("basic_valid")
    m[0]["step"] = 0.0
    assert check_stream(m).level is None


def test_cycle_blames_only_cycle_members() -> None:
    a, b, c = (
        f"{i}{i}{i}{i}{i}{i}{i}{i}-{i}{i}{i}{i}-4{i}{i}{i}-8{i}{i}{i}-{i * 12}" for i in "abc"
    )
    m = []
    for tid, parent in [(a, b), (b, a), (c, a)]:
        for step, kind in enumerate(["observation", "action"]):
            x = {**msgs("full_valid")[5], "trace_id": tid, "parent_trace_id": parent, "step": step}
            x["kind"] = kind
            m.append(x)
    blamed = {e.trace_id for e in check_stream(m).errors if e.code == "parent-cycle"}
    assert blamed == {a, b}


def test_limits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from provingground.sai import conformance

    line = json.dumps(msgs("basic_valid")[0])
    monkeypatch.setattr(conformance, "MAX_MESSAGES", 2)
    assert "limit" in codes(check_jsonl([line, line, line]))
    monkeypatch.setattr(conformance, "MAX_MESSAGES", 100)
    monkeypatch.setattr(conformance, "MAX_FILE_BYTES", 10)
    assert "limit" in codes(check_jsonl([line]))
    monkeypatch.setattr(conformance, "MAX_FILE_BYTES", 10_000_000)
    monkeypatch.setattr(conformance, "MAX_LINE_BYTES", 50)
    f = tmp_path / "long.jsonl"
    f.write_bytes(line.encode() + b"\n" + line.encode() + b"\n" + line.encode())
    report = conformance.check_file(f.open("rb"))
    assert [e.line for e in report.errors if e.code == "json"] == [1, 2, 3]

from __future__ import annotations

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from provingground import assessment, cli
from provingground.adapters.base import AgentAdapter
from provingground.assessment import SELF_ASSESSED, UNVERIFIED_CLAIM, assessment_label
from provingground.backends.docker import DockerBackend, DockerLimits
from provingground.runner import Runner
from provingground.sai import kit
from provingground.scorecard import validate
from provingground.suite import (
    HoldoutSuiteError,
    SuiteError,
    load_suite_bytes,
    refuse_holdout,
)

from .conftest import EXAMPLES

ROOT = Path(__file__).resolve().parents[1]
SAI = ROOT / "tests" / "fixtures" / "sai"
TS = ROOT / "sdk" / "ts" / "test" / "fixtures"
SHA = "ab" * 32

HOLDOUT_V0 = f"""suite_schema_version: "0.1.0"
name: secret-bench
version: "1.2.0"
visibility: holdout
description: Hosted holdout (reference only).
holdout: {{ sha256: "{SHA}" }}
""".encode()
HOLDOUT_V1 = HOLDOUT_V0.replace(b'"0.1.0"', b'"1.0.0"')


# ---- holdout -----------------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [HOLDOUT_V0, HOLDOUT_V1])
def test_holdout_reference_loads_without_scenarios(raw: bytes) -> None:
    s = load_suite_bytes(raw).suite
    assert s.visibility == "holdout" and s.scenarios == () and s.holdout_sha256 == SHA
    with pytest.raises(HoldoutSuiteError, match="holdout suite"):
        refuse_holdout(s)


@pytest.mark.parametrize(
    "extra",
    [
        b"seed: 1\n",
        b"scenarios: []\n",
        b"thresholds: {min_success_rate: 0.5}\n",
        b"judge: {kind: rule}\n",
    ],
)
def test_holdout_must_not_ship_details(extra: bytes) -> None:
    with pytest.raises(SuiteError):
        load_suite_bytes(HOLDOUT_V0 + extra)


def test_holdout_needs_reference_and_valid_hash() -> None:
    with pytest.raises(SuiteError):
        load_suite_bytes(HOLDOUT_V0.replace(b"holdout: {", b"x-ignored: {"))
    with pytest.raises(SuiteError):
        load_suite_bytes(HOLDOUT_V0.replace(SHA.encode(), b"nothex"))


def test_public_suite_cannot_carry_holdout_block_or_omit_scenarios() -> None:
    base = b'suite_schema_version: "0.1.0"\nname: x\nversion: "1.0.0"\n'
    with pytest.raises(SuiteError):
        load_suite_bytes(
            base + b"seed: 1\nscenarios: []\n" + f"holdout: {{sha256: {SHA}}}\n".encode()
        )
    with pytest.raises(SuiteError):
        load_suite_bytes(base)  # seed and scenarios are required unless holdout


class _Agent(AgentAdapter):
    def act(self, observation: Any) -> Any:
        return 0


def test_runner_and_docker_backend_refuse_holdout() -> None:
    s = load_suite_bytes(HOLDOUT_V0).suite
    with pytest.raises(HoldoutSuiteError):
        Runner(s, _Agent("a"))
    with pytest.raises(HoldoutSuiteError):
        DockerBackend("img", DockerLimits()).run(None, s, agent_path="x")  # type: ignore[arg-type]


def test_cli_refuses_to_run_and_lists_holdout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "h.yaml"
    f.write_bytes(HOLDOUT_V0)
    rc = cli.main(["run", str(f), "--agent", str(EXAMPLES / "greedy_agent.py")])
    err = capsys.readouterr().err
    assert rc == 1 and "holdout suite" in err and "hosted service" in err and SHA in err
    from provingground import plugins

    reg = plugins.load_registry(entry_points=False)
    reg.add_suite("secret-bench", HOLDOUT_V0)
    monkeypatch.setattr(cli, "load_registry", lambda: reg)
    assert cli.main(["suites", "list"]) == 0
    assert f"holdout (reference only, sha256:{SHA})" in capsys.readouterr().out


def test_only_the_hosted_service_may_issue_holdout_scorecards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import jsonschema

    from provingground import trust
    from provingground.scoring import ScoringIntegrityError, check_scoring, compute_scoring
    from provingground.suite import load_suite

    from .signing_helpers import es256, keyset, sign
    from .test_scoring import _perfect

    loaded = load_suite("gridworld-demo")
    v0 = Runner(loaded.suite, _greedy(), suite_hash=loaded.sha256, episodes=1).run()
    v0["suite"]["visibility"] = "holdout"
    with pytest.raises(jsonschema.ValidationError):
        validate(v0)  # v0 has no hosted-verified mode: holdout is not allowed at all
    # v1, self-assessed: rejected by the schema and by the integrity check
    sc = _perfect()
    sc["suite"]["visibility"] = "holdout"
    with pytest.raises(jsonschema.ValidationError):
        validate(sc)
    with pytest.raises(ScoringIntegrityError, match="holdout results are issued only"):
        check_scoring(sc)
    # v1, VEXLARI-verified against the pinned keyset: accepted
    key, pem = es256()
    ok = _perfect()
    ok["suite"]["visibility"] = "holdout"
    ok["scoring"] = compute_scoring(ok, assessment="vexlari-verified", signature_expected=True)
    ok = sign(ok, key, "vexlari-test-1")
    validate(ok)
    check_scoring(ok, keyset=keyset(pem))
    monkeypatch.setattr(trust, "pinned_keys", lambda: keyset(pem))
    assert assessment_label(ok) == assessment.VERIFIED


def _greedy() -> AgentAdapter:
    from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent

    return GymnasiumPolicyAgent(str(EXAMPLES / "greedy_agent.py"))


# ---- labelling ---------------------------------------------------------------------------------


def test_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, html = tmp_path / "sc.json", tmp_path / "r.html"
    agent = str(EXAMPLES / "greedy_agent.py")
    assert (
        cli.main(
            ["run", "gridworld-demo", "--agent", agent, "--out", str(out), "--html", str(html)]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "[self-assessed (open-source run)]" in printed
    sc = json.loads(out.read_text())
    assert assessment_label(sc) == SELF_ASSESSED
    page = html.read_text()
    assert '<span class="badge">self-assessed (open-source run)</span>' in page
    assert cli.main(["validate", str(out)]) == 0
    assert "self-assessed (open-source run)" in capsys.readouterr().out


def test_label_for_unbacked_verified_claim() -> None:
    sc = {"scoring": {"assessment": "vexlari-verified"}}
    assert assessment_label(sc) == UNVERIFIED_CLAIM
    assert assessment_label({}) == SELF_ASSESSED
    assert assessment.VERIFIED.startswith("VEXLARI-verified")


# ---- conformance kit ---------------------------------------------------------------------------

NOW = datetime(2026, 12, 4, 12, 0, 0, tzinfo=UTC)


def test_kit_reports_full_verified_for_ts_and_python_traces() -> None:
    for name in ("ts-trace.jsonl", "python-trace.jsonl"):
        rep = kit.build_report((TS / name).read_bytes(), requested_level="standard", now=NOW)
        assert rep["passed"] and rep["chain"]["status"] == "verified"
        assert rep["created_at"] == "2026-12-04T12:00:00Z"
        assert rep["assessment"] == SELF_ASSESSED
    full = kit.build_report((TS / "ts-trace.jsonl").read_bytes(), requested_level="full")
    assert full["achieved_level"] == "full" and full["levels"] == {
        "basic": True,
        "standard": True,
        "full": True,
    }


def test_kit_unchained_trace() -> None:
    data = (SAI / "basic_valid.jsonl").read_bytes()
    rep = kit.build_report(data)
    assert rep["passed"] and rep["chain"]["status"] == "absent" and rep["chain"]["errors"] == []
    strict = kit.build_report(data, require_chain=True)
    assert not strict["passed"]
    below = kit.build_report(data, requested_level="full")
    assert not below["passed"]


def test_kit_broken_chain_always_fails() -> None:
    data = (TS / "ts-trace.jsonl").read_bytes().replace(b'"search"', b'"delete"')
    rep = kit.build_report(data)
    assert rep["chain"]["status"] == "failed" and not rep["passed"]
    assert any(e["code"] == "hash-mismatch" for e in rep["chain"]["errors"])


def test_kit_invalid_inputs() -> None:
    rep = kit.build_report(b"")
    assert rep["achieved_level"] == "none" and not rep["passed"]
    assert kit.build_report(b'{"x":1}\n')["achieved_level"] == "none"
    with pytest.raises(ValueError, match="unknown level"):
        kit.build_report(b"", requested_level="gold")


def test_kit_html_is_escaped_and_self_contained() -> None:
    rep = kit.build_report((SAI / "invalid_envelope.jsonl").read_bytes())
    rep["input"]["command"] = ["<script>alert(1)</script>"]
    page = kit.render_html(rep)
    assert "<script" not in page and "&lt;script&gt;" in page
    assert "http://" not in page and "https://" not in page.replace("https://json", "")
    assert "FAIL" in page and "self-assessed (open-source run)" in page
    ok = kit.render_html(kit.build_report((TS / "ts-trace.jsonl").read_bytes()))
    assert "PASS" in ok and "Chain errors" not in ok
    bad = kit.render_html(
        kit.build_report((TS / "ts-trace.jsonl").read_bytes().replace(b'"search"', b'"x"'))
    )
    assert "Chain errors" in bad


def test_run_command(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    trace = TS / "ts-trace.jsonl"
    prog = "import sys;sys.stdout.buffer.write(open(sys.argv[1],'rb').read())"
    assert kit.run_command([sys.executable, "-c", prog, str(trace)]) == trace.read_bytes()
    with pytest.raises(kit.KitError, match="no command"):
        kit.run_command([])
    with pytest.raises(kit.KitError, match="cannot run"):
        kit.run_command([str(tmp_path / "does-not-exist")])
    with pytest.raises(kit.KitError, match="status 3"):
        kit.run_command([sys.executable, "-c", "raise SystemExit(3)"])
    with pytest.raises(kit.KitError, match="timed out"):
        kit.run_command([sys.executable, "-c", "import time;time.sleep(30)"], timeout_s=0.3)
    monkeypatch.setattr(kit, "MAX_FILE_BYTES", 10)
    with pytest.raises(kit.KitError, match="exceeds"):
        kit.run_command([sys.executable, "-c", "print('x'*5000)"])
    with pytest.raises(kit.KitError, match="exceeds"):
        kit.run_command([sys.executable, "-c", "import sys;sys.stdout.write('x'*11)"])


def test_child_gets_minimal_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SECRET_TOKEN", "hunter2")
    monkeypatch.setenv("OPTED_IN", "yes")
    prog = "import os,sys;sys.stdout.write(repr(sorted(os.environ)))"
    base = kit.run_command([sys.executable, "-c", prog]).decode()
    assert "SECRET_TOKEN" not in base and "OPTED_IN" not in base and "PATH" in base
    passed = kit.run_command([sys.executable, "-c", prog], pass_env=["OPTED_IN", "UNSET_ONE"])
    assert "OPTED_IN" in passed.decode() and "SECRET_TOKEN" not in passed.decode()
    assert "SECRET_TOKEN" not in kit.child_env(["OPTED_IN"])


def test_process_group_is_killed_on_timeout_and_after_exit(tmp_path: Path) -> None:
    import time

    marker = tmp_path / "grandchild.txt"
    script = tmp_path / "spawn.py"
    script.write_text(
        "import subprocess, sys, time\n"
        'code = \'import time; time.sleep(1.5); open(%r, "w").write("x")\' % sys.argv[1]\n'
        "subprocess.Popen([sys.executable, '-c', code])\n"
        "if len(sys.argv) > 2:\n"
        "    time.sleep(30)\n"
        "print('ok')\n"
    )
    kit.run_command([sys.executable, str(script), str(marker)])  # normal exit
    with pytest.raises(kit.KitError, match="timed out"):
        kit.run_command([sys.executable, str(script), str(marker), "hang"], timeout_s=0.5)
    time.sleep(2.0)
    assert not marker.exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -1.0, 1e9])
def test_timeout_must_be_sane(bad: float) -> None:
    with pytest.raises(kit.KitError, match="timeout"):
        kit.run_command([sys.executable, "-c", "pass"], timeout_s=bad)


def test_argv_is_redacted_unless_recorded() -> None:
    argv = ["prog", "--token", "s3cret"]
    rep = kit.build_report(b"", command=argv)
    assert rep["input"]["command"] == ["prog", "<2 args redacted>"]
    assert "s3cret" not in json.dumps(rep)
    assert kit.build_report(b"", command=argv, record_argv=True)["input"]["command"] == argv
    assert kit.redact_command(["solo"]) == ["solo"]


def test_cli_conformance(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trace = str(TS / "ts-trace.jsonl")
    js, hm = tmp_path / "r.json", tmp_path / "r.html"
    assert (
        cli.main(
            ["sai", "conformance", trace, "--level", "full", "--json", str(js), "--html", str(hm)]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "full (hash chain: verified); self-assessed (open-source run)" in out and "PASS" in out
    rep = json.loads(js.read_text())
    assert rep["achieved_level"] == "full" and "<html" in hm.read_text()
    prog = "import sys;sys.stdout.buffer.write(open(sys.argv[1],'rb').read())"
    assert cli.main(["sai", "conformance", "--exec", sys.executable, "-c", prog, trace]) == 0
    capsys.readouterr()
    tampered = tmp_path / "t.jsonl"
    tampered.write_bytes((TS / "ts-trace.jsonl").read_bytes().replace(b'"search"', b'"x"'))
    assert cli.main(["sai", "conformance", str(tampered)]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert cli.main(["sai", "conformance", trace, "--exec", "true"]) == 2
    assert cli.main(["sai", "conformance"]) == 2
    capsys.readouterr()
    assert cli.main(["sai", "conformance", str(tmp_path / "missing.jsonl")]) == 2
    assert (
        cli.main(["sai", "conformance", "--exec", sys.executable, "-c", "raise SystemExit(1)"]) == 2
    )
    assert "exited with status 1" in capsys.readouterr().err


def test_cli_conformance_size_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cli, "MAX_FILE_BYTES", 5)
    big = tmp_path / "big.jsonl"
    big.write_bytes(b"x" * 20)
    assert cli.main(["sai", "conformance", str(big)]) == 2
    assert "exceeds" in capsys.readouterr().err


def test_exec_is_refused_clearly_on_non_posix(monkeypatch: pytest.MonkeyPatch) -> None:
    from provingground.sai import kit

    monkeypatch.setattr(kit.os, "name", "nt")
    with pytest.raises(kit.KitError, match="POSIX-only"):
        kit.run_command(["true"])

import json
from pathlib import Path
from typing import Any

import pytest

from provingground.cli import main
from provingground.scorecard import validate

from .conftest import EXAMPLES

AGENT = str(EXAMPLES / "random_agent.py")


def test_quickstart_run_writes_scorecard_and_html(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, html = tmp_path / "sc.json", tmp_path / "r.html"
    assert (
        main(["run", "gridworld-demo", "--agent", AGENT, "--out", str(out), "--html", str(html)])
        == 0
    )
    sc = json.loads(out.read_text())
    validate(sc)
    assert html.read_text().startswith("<!doctype html>")
    assert "verdict=" in capsys.readouterr().out
    assert main(["validate", str(out)]) == 0
    assert main(["report", str(out), "-o", str(tmp_path / "again.html")]) == 0


def test_run_to_stdout_with_overrides(capsys: pytest.CaptureFixture[str]) -> None:
    assert (
        main(
            [
                "run",
                "gridworld-demo",
                "--agent",
                AGENT,
                "--out",
                "-",
                "--seed",
                "5",
                "--episodes",
                "2",
            ]
        )
        == 0
    )
    sc = json.loads(capsys.readouterr().out)
    assert sc["manifest"]["seed"] == 5 and sc["results"][0]["episodes"] == 2


def test_run_with_prices(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    prices = tmp_path / "p.yaml"
    prices.write_text("currency: USD\nsource: test fixture\nunit_prices: {cpu_seconds: 0}\n")
    assert (
        main(
            [
                "run",
                "gridworld-demo",
                "--agent",
                AGENT,
                "--out",
                "-",
                "--episodes",
                "1",
                "--prices",
                str(prices),
            ]
        )
        == 0
    )
    sc = json.loads(capsys.readouterr().out)
    assert sc["results"][0]["cost"]["currency"] == "USD"


def test_run_http_agent_autodetected(json_server: Any, capsys: pytest.CaptureFixture[str]) -> None:
    url = json_server(lambda b, h: {"ok": True} if "reset" in b else {"action": 1})
    assert main(["run", "gridworld-demo", "--agent", url, "--out", "-", "--episodes", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["agent"]["adapter"] == "http-agent"


def test_run_llm_agent_and_llm_judge(json_server: Any, capsys: pytest.CaptureFixture[str]) -> None:
    def handler(body: dict[str, Any], headers: dict[str, str]) -> Any:
        if "tools" in body:
            call = {"function": {"name": "act", "arguments": '{"action": 1}'}}
            return {"choices": [{"message": {"tool_calls": [call]}}]}
        verdict = {"success": True, "violations": []}
        return {"choices": [{"message": {"content": json.dumps(verdict)}}]}

    base = json_server(handler)
    argv = [
        "run",
        "gridworld-demo",
        "--agent",
        "some-model",
        "--adapter",
        "llm-tool-agent",
        "--base-url",
        base,
        "--api-key-env",
        "PG_NONE",
        "--out",
        "-",
        "--episodes",
        "1",
        "--llm-judge",
        "judge-model",
    ]
    assert main(argv) == 0
    sc = json.loads(capsys.readouterr().out)
    assert sc["agent"] == {"name": "some-model", "adapter": "llm-tool-agent", "model": "some-model"}
    assert sc["results"][0]["judge"] == {"kind": "rule+llm", "llm_model": "judge-model"}


def test_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "nope", "--agent", AGENT]) == 1
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--adapter", "nope"]) == 1
    assert main(["run", "gridworld-demo", "--agent", AGENT, "--backend", "docker"]) == 2
    assert (
        main(
            [
                "run",
                "gridworld-demo",
                "--agent",
                AGENT,
                "--backend",
                "docker",
                "--docker-image",
                "x",
                "--adapter",
                "http-agent",
            ]
        )
        == 2
    )
    docker = ["run", "gridworld-demo", "--agent", AGENT, "--backend", "docker"]
    # Without docker on PATH this is a clean error (exit 1), never a crash.
    monkey_ok = main([*docker, "--docker-image", "x"])
    assert monkey_ok in (0, 1)
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    assert main(["validate", str(bad)]) == 1
    assert main(["report", str(bad)]) == 1
    assert "invalid Scorecard" in capsys.readouterr().err


def test_listing_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["suites", "list"]) == 0
    assert main(["plugins", "list"]) == 0
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "gridworld-demo" in out and "adapter\tgymnasium-policy\tbuiltin" in out


def test_suites_list_shows_invalid_plugin_suite(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from provingground import cli
    from provingground.plugins import load_registry

    def fake() -> Any:
        reg = load_registry(entry_points=False)
        reg.add_suite("broken", b"[]")
        reg.errors.append("x: boom")
        return reg

    monkeypatch.setattr(cli, "load_registry", fake)
    assert main(["suites", "list"]) == 0
    assert "broken\tINVALID" in capsys.readouterr().out
    assert main(["plugins", "list"]) == 1

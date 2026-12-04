"""Issue #55: the shift-ladder nonce records where it came from; host-bound runs (the hosted
service, which draws its own nonce) record ``host``."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.backends import docker as dk
from provingground.backends.local import LocalBackend
from provingground.cli import _nonce_note, main
from provingground.runner import Runner, deterministic_view
from provingground.scorecard import validate
from provingground.scoring.compute import compute_scoring
from provingground.scoring.config import ScoringConfig

from .shift_helpers import GREEDY, NONCE, run, suite
from .test_scoring import _es256, _keyset, _sign


@pytest.fixture(scope="module")
def generated() -> dict[str, Any]:
    return Runner(suite(), GymnasiumPolicyAgent(GREEDY)).run()


@pytest.fixture(scope="module")
def host() -> dict[str, Any]:
    return Runner(suite(), GymnasiumPolicyAgent(GREEDY), host_bound=True).run()


def _source(sc: Mapping[str, Any]) -> Any:
    return sc["manifest"]["shift_ladder"].get("nonce_source")


def test_each_source_is_recorded(generated: dict[str, Any], host: dict[str, Any]) -> None:
    _, supplied = run(shift_nonce=NONCE)
    assert _source(supplied) == "supplied"
    assert supplied["manifest"]["shift_ladder"]["nonce"] == NONCE
    assert _source(generated) == "generated"
    assert _source(host) == "host"
    for sc in (supplied, generated, host):
        validate(sc)
    assert (
        generated["manifest"]["shift_ladder"]["nonce"] != host["manifest"]["shift_ladder"]["nonce"]
    )


def test_runs_without_a_ladder_record_no_nonce() -> None:
    from provingground.suite import load_suite

    sc = Runner(load_suite("gridworld-demo").suite, GymnasiumPolicyAgent(GREEDY)).run()
    assert "shift_ladder" not in sc["manifest"]


def test_host_bound_runs_record_the_hosts_nonce() -> None:
    """The hosted service draws its own nonce and passes it in (it checks the recorded nonce
    against its job spec afterwards), so a host-bound run accepts it and records ``host``."""
    host_nonce = "a" * 32
    agent = GymnasiumPolicyAgent(GREEDY)
    sc = Runner(suite(), agent, shift_nonce=host_nonce, host_bound=True).run()
    assert sc["manifest"]["shift_ladder"]["nonce"] == host_nonce and _source(sc) == "host"
    validate(sc)
    # Through a backend too (the hosted path passes options on to the Runner).
    via = LocalBackend().run(
        GymnasiumPolicyAgent(GREEDY), suite(), shift_nonce=host_nonce, host_bound=True
    )
    assert _source(via) == "host" and via["manifest"]["shift_ladder"]["nonce"] == host_nonce
    # Same nonce, same results, whatever the source.
    _, supplied = run(shift_nonce=host_nonce, trace=False)
    assert deterministic_view(supplied) == deterministic_view(sc)
    # The format check still applies.
    with pytest.raises(ValueError, match="32 lower-case hex"):
        Runner(suite(), GymnasiumPolicyAgent(GREEDY), shift_nonce="xyz", host_bound=True)


def test_schema_accepts_only_known_sources(generated: dict[str, Any]) -> None:
    legacy = copy.deepcopy(generated)
    del legacy["manifest"]["shift_ladder"]["nonce_source"]
    validate(legacy)  # optional: 0.4.0 Scorecards did not record it
    for bad in ("fresh", "", None, 1):
        doc = copy.deepcopy(generated)
        doc["manifest"]["shift_ladder"]["nonce_source"] = bad
        with pytest.raises(jsonschema.ValidationError):
            validate(doc)


def _as_verified(sc: Mapping[str, Any]) -> dict[str, Any]:
    """The shape of a hosted-service Scorecard (signature shape only; check_scoring verifies
    the signature against the pinned keyset, which is out of scope here)."""
    doc = copy.deepcopy(dict(sc))
    doc["scoring"] = compute_scoring(
        doc,
        ScoringConfig.from_scorecard(doc["scoring"]["config"]),
        assessment="vexlari-verified",
        signature_expected=True,
    )
    doc["signature"] = {
        "alg": "ES256",
        "key_id": "vexlari-test-1",
        "value": "AAAA",
        "verify_url": "https://example.invalid/key.pem",
    }
    return doc


def test_verified_scorecards_must_not_record_a_non_host_nonce(host: dict[str, Any]) -> None:
    validate(_as_verified(host))
    for source in ("supplied", "generated"):
        doc = _as_verified(host)
        doc["manifest"]["shift_ladder"]["nonce_source"] = source
        with pytest.raises(jsonschema.ValidationError, match="must be 'host'"):
            validate(doc)


def test_a_0_4_0_verified_scorecard_without_nonce_source_stays_valid(
    host: dict[str, Any],
) -> None:
    """Regression: Scorecards issued by 0.4.0 (verified ones included) have no nonce_source;
    absent means unknown, a note and never an error."""
    legacy = _as_verified(host)
    del legacy["manifest"]["shift_ladder"]["nonce_source"]
    validate(legacy)
    assert "unknown" in _nonce_note(legacy)
    # A verified claim with `host` is flagged only when its signature does not verify (see
    # test_nonce_note_trusts_the_signature_not_the_claim).


def test_reproducing_a_generated_run_keeps_the_deterministic_view(
    generated: dict[str, Any],
) -> None:
    nonce = generated["manifest"]["shift_ladder"]["nonce"]
    again = Runner(suite(), GymnasiumPolicyAgent(GREEDY), shift_nonce=nonce).run()
    assert _source(again) == "supplied"
    assert deterministic_view(again) == deterministic_view(generated)


def test_cli_records_and_flags_a_supplied_nonce(tmp_path: Path, capsys: Any) -> None:
    fresh, supplied = tmp_path / "fresh.json", tmp_path / "supplied.json"
    argv = ["run", "gridworld-shift", "--agent", GREEDY, "--no-trace", "--out"]
    assert main([*argv, str(fresh)]) == 0
    assert main([*argv, str(supplied), "--shift-nonce", NONCE]) == 0
    assert _source(json.loads(fresh.read_text())) == "generated"
    assert _source(json.loads(supplied.read_text())) == "supplied"
    capsys.readouterr()
    assert main(["validate", str(fresh)]) == 0
    assert "self-reported" in capsys.readouterr().out  # not verified
    assert main(["validate", str(supplied)]) == 0
    assert "nonce was supplied" in capsys.readouterr().out
    legacy = json.loads(fresh.read_text())
    del legacy["manifest"]["shift_ladder"]["nonce_source"]
    fresh.write_text(json.dumps(legacy))
    assert main(["validate", str(fresh)]) == 0
    assert "does not record where" in capsys.readouterr().out


def test_cli_docker_backend_passes_the_nonce_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Before #55 the docker branch silently dropped --shift-nonce (a fresh nonce was used)."""
    seen: dict[str, Any] = {}

    def fake_run(self: Any, agent: Any, s: Any, **options: Any) -> Mapping[str, Any]:
        seen.update(options)
        options = {k: v for k, v in options.items() if k not in {"agent_path", "agent_name"}}
        options.pop("adapter")
        return Runner(s, GymnasiumPolicyAgent(GREEDY), **options).run()

    monkeypatch.setattr(dk.DockerBackend, "run", fake_run)
    out = tmp_path / "sc.json"
    argv = ["run", "gridworld-shift", "--agent", GREEDY, "--out", str(out), "--no-trace"]
    argv += ["--backend", "docker", "--docker-image", "img", "--shift-nonce", NONCE]
    assert main(argv) == 0
    assert seen["shift_nonce"] == NONCE
    sc = json.loads(out.read_text())
    assert sc["manifest"]["shift_ladder"]["nonce"] == NONCE and _source(sc) == "supplied"


def test_nonce_note_trusts_the_signature_not_the_claim(host: dict[str, Any]) -> None:
    """A Scorecard that only *claims* ``vexlari-verified`` (dummy or unpinned signature) gets
    the self-reported note; one whose signature verifies against the keyset does not."""
    claimed = _as_verified(host)  # dummy signature value
    assert "self-reported" in _nonce_note(claimed)
    key, pem = _es256()
    doc = copy.deepcopy(host)
    doc["scoring"] = _as_verified(host)["scoring"]
    signed = _sign(doc, key, "vexlari-test-1")
    assert "self-reported" in _nonce_note(signed)  # not pinned in the shipped keyset
    assert _nonce_note(signed, _keyset(pem)) == ""  # pinned: attested

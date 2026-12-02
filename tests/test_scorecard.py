import copy
import json
from pathlib import Path

import jsonschema
import pytest

from provingground.cli import main
from provingground.core import QuantumBackend, Suite
from provingground.scorecard import load_schema, validate

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "scorecard.illustrative.json"


def example() -> dict:
    return json.loads(EXAMPLE.read_text())


def test_schema_is_valid_draft_2020_12() -> None:
    jsonschema.Draft202012Validator.check_schema(load_schema())


def test_illustrative_example_validates() -> None:
    validate(example())


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("manifest"),
        lambda d: d["results"][0].__setitem__("success_rate", 1.5),
        lambda d: d["manifest"].__setitem__("agent_hash", "not-a-hash"),
        lambda d: d.__setitem__("unexpected", True),
        lambda d: d["summary"].__setitem__("verdict", "maybe"),
    ],
)
def test_invalid_scorecards_are_rejected(mutate) -> None:
    doc = copy.deepcopy(example())
    mutate(doc)
    with pytest.raises(jsonschema.ValidationError):
        validate(doc)


def test_cli_validate(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["validate", str(EXAMPLE)]) == 0
    assert "valid Scorecard v0" in capsys.readouterr().out


def test_quantum_backend_is_stub_only() -> None:
    with pytest.raises(NotImplementedError):
        QuantumBackend().run(agent=None, suite=Suite("s", "0", 0, ()))  # type: ignore[arg-type]

from pathlib import Path

import jsonschema
import pytest

from provingground.suite import (
    SuiteError,
    builtin_suites,
    load_suite,
    load_suite_bytes,
    load_suite_schema,
)

GOOD = b"""
suite_schema_version: "0.1.0"
name: tiny
version: "1.0.0"
seed: 7
thresholds: {min_success_rate: 0.5}
scenarios:
  - {name: a, environment: gridworld, episodes: 2, max_steps: 5, perturbations: [slip]}
"""


def test_suite_schema_is_valid() -> None:
    jsonschema.Draft202012Validator.check_schema(load_suite_schema())


def test_load_from_bytes_and_hash_is_stable() -> None:
    a, b = load_suite_bytes(GOOD), load_suite_bytes(GOOD)
    assert a.sha256 == b.sha256 and len(a.sha256) == 64
    s = a.suite
    assert (s.name, s.version, s.seed) == ("tiny", "1.0.0", 7)
    assert s.scenarios[0].perturbations == ("slip",)
    assert s.thresholds == {"min_success_rate": 0.5}


def test_load_from_path(tmp_path: Path) -> None:
    p = tmp_path / "s.yaml"
    p.write_bytes(GOOD)
    loaded = load_suite(p)
    assert loaded.path == p
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "missing.yaml")


def test_builtin_and_unknown() -> None:
    assert "gridworld-demo" in builtin_suites()
    assert load_suite("gridworld-demo").suite.name == "gridworld-demo"
    assert load_suite("x", {"x": GOOD.replace(b"tiny", b"x")}).suite.name == "x"
    with pytest.raises(SuiteError, match="unknown suite"):
        load_suite("nope")


@pytest.mark.parametrize(
    ("raw", "msg"),
    [
        (b"[1, 2]", "mapping"),
        (b"a: [", "YAML"),
        (GOOD.replace(b"seed: 7", b"seed: -1"), "seed"),
        (GOOD.replace(b"min_success_rate", b"bogus"), "thresholds"),
        (GOOD.replace(b'"1.0.0"', b'"one"'), "version"),
        (
            GOOD + b"  - {name: a, environment: gridworld, episodes: 1, max_steps: 1}\n",
            "unique",
        ),
    ],
)
def test_invalid_suites(raw: bytes, msg: str) -> None:
    with pytest.raises(SuiteError, match=msg):
        load_suite_bytes(raw)

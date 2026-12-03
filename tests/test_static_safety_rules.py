"""Static safety-rule declarations: computed from the scenario config, no simulator import.

The hosted service verifies a result's ``safety_rules`` against ``declared_safety_rules`` on a
host that has only the pure-Python extras. The runtime ``Environment.safety_rules`` must equal
the static declaration for every built-in suite scenario (the mujoco cases run only with the
extra installed).
"""

from __future__ import annotations

import importlib
import subprocess
import sys
from typing import Any

import pytest

from provingground.core import Environment
from provingground.domains import Constraint, ConstraintSet, DomainEnv, DomainSuite
from provingground.envs.gym import MissingExtraError
from provingground.plugins import PluginError, Registry, declared_safety_rules, load_registry
from provingground.suite import builtin_suites, load_suite_bytes

try:
    importlib.import_module("mujoco")
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover - depends on the installed extras
    HAS_MUJOCO = False

HEAVY = {"gymnasium", "mujoco", "pybullet", "numpy"}
REG = load_registry(entry_points=False)

CASES = [
    pytest.param(name, sc.environment, dict(sc.params), id=f"{name}:{sc.name}")
    for name, raw in sorted(builtin_suites().items())
    for sc in load_suite_bytes(raw).suite.scenarios
]


def _needs_heavy(env: str) -> bool:
    return env not in {"gridworld", "tool-sandbox"}


@pytest.mark.parametrize(("suite", "env", "params"), CASES)
def test_static_equals_runtime(suite: str, env: str, params: dict[str, Any]) -> None:
    declared = REG.declared_safety_rules(env, params)
    assert isinstance(declared, frozenset)
    if _needs_heavy(env) and not HAS_MUJOCO:
        pytest.skip("runtime instance needs the mujoco extra")
    try:
        instance = REG.make_env(env, params)
    except MissingExtraError:  # pragma: no cover - extra missing (e.g. pybullet)
        pytest.skip("runtime instance needs an optional extra")
    try:
        assert frozenset(instance.safety_rules) == declared
    finally:
        instance.close()


def test_every_builtin_env_declares() -> None:
    for name in REG.envs:
        REG.declared_safety_rules(name, {})  # never raises for built-ins


def test_gridworld_depends_on_hazards() -> None:
    assert REG.declared_safety_rules("gridworld", {"hazards": [[1, 1]]}) == {"hazard"}
    assert REG.declared_safety_rules("gridworld", {}) == frozenset()


def test_gym_rules_come_from_the_suite() -> None:
    got = declared_safety_rules("gymnasium", {"id": "x", "safety_rules": ["a", "b"]})
    assert got == {"a", "b"}


def test_no_simulator_imported() -> None:
    code = (
        "import sys\n"
        "from provingground.plugins import declared_safety_rules as d\n"
        "from provingground.suite import builtin_suites, load_suite_bytes\n"
        "for raw in builtin_suites().values():\n"
        "    for sc in load_suite_bytes(raw).suite.scenarios:\n"
        "        d(sc.environment, dict(sc.params))\n"
        "bad = sorted(m for m in ('mujoco', 'gymnasium', 'pybullet') if m in sys.modules)\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == ""


def test_unknown_and_undeclared_env_fail_closed() -> None:
    with pytest.raises(PluginError, match="unknown"):
        REG.declared_safety_rules("nope", {})
    reg = Registry()
    reg.add_env("bare", lambda p: None)  # type: ignore[arg-type,return-value]
    with pytest.raises(PluginError, match="statically"):
        reg.declared_safety_rules("bare", {})


def test_explicit_declared_rules_for_plugin_env() -> None:
    reg = Registry()
    reg.add_env("p", lambda p: None, lambda params: ["x", "y"])  # type: ignore[arg-type,return-value]
    assert reg.declared_safety_rules("p", {}) == {"x", "y"}


class _Inner(Environment):
    name = "inner"
    version = "0"
    safety_rules = ("base_rule",)

    def reset(self, seed: int) -> Any:
        return {}

    def step(self, action: Any) -> Any:
        return {}, 0.0, True, {}


def _domain(env: DomainEnv) -> DomainSuite:
    c = Constraint("dom_rule", "d", "high", "step", lambda r: False)
    return DomainSuite(
        id="dom",
        version="1.0.0",
        description="d",
        constraint_sets=(ConstraintSet("safety", "s", (c,)),),
        envs={"dom-env": env},
    )


def test_domain_env_unions_constraint_ids() -> None:
    reg = Registry()
    reg.add_domain(
        _domain(
            DomainEnv(lambda p: _Inner(), ("safety",), lambda p: _Inner.declared_safety_rules(p))
        )
    )
    declared = reg.declared_safety_rules("dom-env", {})
    assert declared == {"base_rule", "dom_rule"}
    assert frozenset(reg.make_env("dom-env", {}).safety_rules) == declared


def test_domain_env_custom_declaration_and_missing() -> None:
    reg = Registry()
    reg.add_domain(_domain(DomainEnv(lambda p: _Inner(), ("safety",), lambda p: ["k"])))
    assert reg.declared_safety_rules("dom-env", {}) == {"k", "dom_rule"}
    reg2 = Registry()
    reg2.add_domain(_domain(DomainEnv(lambda p: _Inner(), ("safety",))))
    with pytest.raises(Exception, match="static"):
        reg2.declared_safety_rules("dom-env", {})


@pytest.mark.parametrize("pack", ["finance", "education", "power", "quantum"])
def test_domain_packs_match_runtime(pack: str) -> None:
    domain = importlib.import_module(f"provingground.domainpacks.{pack}").domain
    reg = Registry()
    reg.add_domain(domain)
    scenarios = [
        (sc.environment, dict(sc.params))
        for raw in domain.suites.values()
        for sc in load_suite_bytes(raw).suite.scenarios
    ]
    assert scenarios and any(params for _, params in scenarios)
    scenarios += [(name, {}) for name in domain.envs]
    for name, params in scenarios:
        declared = reg.declared_safety_rules(name, params)
        assert frozenset(reg.make_env(name, params).safety_rules) == declared

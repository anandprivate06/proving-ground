"""Plugin registry.

Third-party packages extend Proving Ground through the entry point group
``provingground.plugins``. Each entry point must resolve to a callable taking a
:class:`Registry` and registering things on it::

    # pyproject.toml of your plugin
    [project.entry-points."provingground.plugins"]
    my_plugin = "my_pkg.pg_plugin:register"

    # my_pkg/pg_plugin.py
    def register(registry):
        registry.add_env("my-env", MyEnv)                # factory(params) -> Environment
        registry.add_adapter("my-adapter", MyAdapter)    # factory(ref, name=..., **opts)
        registry.add_metric("my-metric", MyMetric)       # factory() -> Metric
        registry.add_judge("my-judge", MyJudge)          # factory() -> Judge
        registry.add_suite("my-suite", yaml_bytes)       # raw suite YAML

Whole domains (SAI payload schema, constraint sets, envs, suites) use the separate group
``provingground.domains``; each entry point resolves to a ``DomainSuite`` or a zero-argument
callable returning one (see :mod:`provingground.domains` and ``docs/domains.md``).
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from provingground.adapters.anthropic_tool_agent import AnthropicToolAgent
from provingground.adapters.base import AgentAdapter
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.hardware_bridge import HardwareBridgeEnv
from provingground.adapters.http_agent import HTTPAgent
from provingground.adapters.llm_tool_agent import LLMToolAgent
from provingground.adapters.ros2 import Ros2BridgeEnv
from provingground.adapters.world_model import WorldModelFileAdapter
from provingground.core import Environment, Judge, Metric
from provingground.domains import ENTRY_POINT_GROUP as DOMAIN_ENTRY_POINT_GROUP
from provingground.domains import DomainSuite, bind_env, declared_env_rules
from provingground.envs import gym as gym_envs
from provingground.envs.gridworld import GridWorld
from provingground.envs.india_pack import IndiaPackEnv
from provingground.envs.locomotion import LocomotionEnv
from provingground.envs.manipulation import PickPlaceEnv
from provingground.envs.open_biped import OpenBipedEnv
from provingground.envs.pick_place_battery import PickPlaceBatteryEnv
from provingground.envs.tool_sandbox import ToolSandbox
from provingground.judges import RuleJudge
from provingground.realtosim.env import SceneEnv
from provingground.sai import schemas as sai_schemas
from provingground.suite import SuiteError, load_suite_bytes

ENTRY_POINT_GROUP = "provingground.plugins"

EnvFactory = Callable[[Mapping[str, Any]], Environment]
RulesFn = Callable[[Mapping[str, Any]], Iterable[str]]
AdapterFactory = Callable[..., AgentAdapter]
MetricFactory = Callable[[], Metric]
JudgeFactory = Callable[[], Judge]


class PluginError(RuntimeError):
    """A plugin failed to load or registered a duplicate name."""


@dataclass
class Registry:
    envs: dict[str, EnvFactory] = field(default_factory=dict)
    env_rules: dict[str, RulesFn] = field(default_factory=dict)
    adapters: dict[str, AdapterFactory] = field(default_factory=dict)
    metrics: dict[str, MetricFactory] = field(default_factory=dict)
    judges: dict[str, JudgeFactory] = field(default_factory=dict)
    suites: dict[str, bytes] = field(default_factory=dict)
    domains: dict[str, DomainSuite] = field(default_factory=dict)
    origins: dict[str, str] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    _current: str = "builtin"

    def _add(self, kind: str, table: dict[str, Any], name: str, value: Any) -> None:
        if name in table:
            raise PluginError(
                f"{kind} {name!r} is already registered by {self.origins[f'{kind}:{name}']}"
            )
        table[name] = value
        self.origins[f"{kind}:{name}"] = self._current

    def add_env(
        self, name: str, factory: EnvFactory, declared_rules: RulesFn | None = None
    ) -> None:
        """Register an environment. ``declared_rules(params)`` statically returns its rule ids
        (see :meth:`declared_safety_rules`); optional when ``factory`` is an ``Environment``
        subclass, which provides ``declared_safety_rules`` itself."""
        self._add("env", self.envs, name, factory)
        if declared_rules is not None:
            self.env_rules[name] = declared_rules

    def add_adapter(self, name: str, factory: AdapterFactory) -> None:
        self._add("adapter", self.adapters, name, factory)

    def add_metric(self, name: str, factory: MetricFactory) -> None:
        self._add("metric", self.metrics, name, factory)

    def add_judge(self, name: str, factory: JudgeFactory) -> None:
        self._add("judge", self.judges, name, factory)

    def add_suite(self, name: str, raw_yaml: bytes) -> None:
        self._add("suite", self.suites, name, raw_yaml)

    def add_domain(self, domain: DomainSuite) -> None:
        """Register a whole domain. All-or-nothing: on any conflict nothing is registered."""
        if not isinstance(domain, DomainSuite):
            raise PluginError(f"expected a DomainSuite, got {type(domain).__name__}")
        if domain.id in self.domains:
            raise PluginError(
                f"domain {domain.id!r} is already registered by "
                f"{self.origins[f'domain:{domain.id}']}"
            )
        for other in self.domains:
            if domain.id.startswith(f"{other}-") or other.startswith(f"{domain.id}-"):
                raise PluginError(
                    f"domain {domain.id!r} overlaps the reserved '<id>-*' space of {other!r}"
                )
        for kind, table, names in (
            ("env", self.envs, domain.envs),
            ("suite", self.suites, domain.suites),
        ):
            for name in names:
                if name in table:
                    raise PluginError(
                        f"{kind} {name!r} is already registered by {self.origins[f'{kind}:{name}']}"
                    )
        for name, raw in domain.suites.items():
            try:
                load_suite_bytes(raw)
            except SuiteError as exc:
                raise PluginError(
                    f"domain {domain.id!r}: suite {name!r} is invalid: {exc}"
                ) from exc
        done: list[str] = []
        try:
            for ps in domain.payload_schemas:
                fresh = ps.domain not in sai_schemas.known_domains()
                sai_schemas.register_domain(
                    ps.domain,
                    dict(ps.schema),
                    description=ps.description or domain.description,
                    kind_requires={k: list(v) for k, v in ps.kind_requires.items()},
                )
                if fresh:
                    done.append(ps.domain)
        except ValueError as exc:
            for d in done:
                sai_schemas.unregister_domain(d)
            raise PluginError(f"domain {domain.id!r}: {exc}") from exc
        self.domains[domain.id] = domain
        self.origins[f"domain:{domain.id}"] = self._current
        for name, env in domain.envs.items():
            self.add_env(name, bind_env(domain, env), declared_env_rules(domain, env))
        for name, raw in domain.suites.items():
            self.add_suite(name, raw)

    def make_env(self, name: str, params: Mapping[str, Any]) -> Environment:
        if name not in self.envs:
            raise PluginError(
                f"unknown environment {name!r} (known: {', '.join(sorted(self.envs))})"
            )
        return self.envs[name](params)

    def declared_safety_rules(self, name: str, params: Mapping[str, Any]) -> frozenset[str]:
        """Safety rule ids the environment ``name`` declares for scenario ``params``.

        Pure computation from the config: never instantiates the environment and imports no
        simulator, so it works where the MuJoCo / Gymnasium extras are not installed. Fails
        closed with :class:`PluginError` for an unknown env or one without a static declaration.
        """
        if name not in self.envs:
            raise PluginError(
                f"unknown environment {name!r} (known: {', '.join(sorted(self.envs))})"
            )
        fn = self.env_rules.get(name) or getattr(self.envs[name], "declared_safety_rules", None)
        if fn is None:
            raise PluginError(f"environment {name!r} declares no safety rules statically")
        return frozenset(str(r) for r in fn(params))

    def listing(self) -> list[tuple[str, str, str]]:
        """(kind, name, origin) rows, sorted."""
        return sorted(tuple([*key.split(":", 1), origin]) for key, origin in self.origins.items())  # type: ignore[misc]


def _register_builtins(reg: Registry) -> None:
    reg.add_env("gridworld", GridWorld)
    reg.add_env("gymnasium", gym_envs.GymnasiumEnv)
    reg.add_env("mujoco", gym_envs.MujocoEnv)
    reg.add_env("pybullet", gym_envs.PyBulletEnv)
    reg.add_env("tool-sandbox", ToolSandbox)
    reg.add_env("mujoco-pick-place", PickPlaceEnv)
    reg.add_env("mujoco-pick-place-battery", PickPlaceBatteryEnv)
    reg.add_env("mujoco-india-pack", IndiaPackEnv)
    reg.add_env("hardware-bridge", HardwareBridgeEnv)
    reg.add_env("hardware-ros2", Ros2BridgeEnv)
    reg.add_env("mujoco-locomotion", LocomotionEnv)
    reg.add_env("mujoco-open-biped", OpenBipedEnv)
    reg.add_env("mujoco-scene", SceneEnv)
    reg.add_adapter("gymnasium-policy", GymnasiumPolicyAgent)
    reg.add_adapter("http-agent", HTTPAgent)
    reg.add_adapter("llm-tool-agent", LLMToolAgent)
    reg.add_adapter("anthropic-tool-agent", AnthropicToolAgent)
    reg.add_adapter("world-model", WorldModelFileAdapter)
    reg.add_judge("rule", RuleJudge)
    from provingground.metrics import DEFAULT_METRICS

    for m in DEFAULT_METRICS:
        reg.add_metric(m.name, m)


def load_registry(*, entry_points: bool = True) -> Registry:
    """Built-ins plus every installed ``provingground.plugins`` entry point.

    A failing plugin is recorded in ``registry.errors`` instead of breaking the run.
    """
    reg = Registry()
    _register_builtins(reg)
    if not entry_points:
        return reg
    for ep in sorted(
        importlib.metadata.entry_points(group=ENTRY_POINT_GROUP), key=lambda e: e.name
    ):
        reg._current = f"plugin:{ep.name}"
        try:
            ep.load()(reg)
        except Exception as exc:
            reg.errors.append(f"{ep.name}: {type(exc).__name__}: {exc}")
    for ep in sorted(
        importlib.metadata.entry_points(group=DOMAIN_ENTRY_POINT_GROUP), key=lambda e: e.name
    ):
        reg._current = f"domain:{ep.name}"
        try:
            obj = ep.load()
            reg.add_domain(obj if isinstance(obj, DomainSuite) else obj())
        except Exception as exc:
            reg.errors.append(f"{ep.name}: {type(exc).__name__}: {exc}")
    reg._current = "builtin"
    return reg


def declared_safety_rules(
    env_id: str, config: Mapping[str, Any], registry: Registry | None = None
) -> frozenset[str]:
    """Safety rules environment ``env_id`` declares for a scenario's ``params`` (``config``).

    The hosted service compares this to a result's ``safety_rules`` without importing any
    simulator. Uses ``registry`` or, by default, the built-ins plus installed plugins.
    """
    return (registry or load_registry()).declared_safety_rules(env_id, config)

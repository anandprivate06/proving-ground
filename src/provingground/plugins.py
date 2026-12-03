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
"""

from __future__ import annotations

import importlib.metadata
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from provingground.adapters.base import AgentAdapter
from provingground.adapters.gymnasium_policy import GymnasiumPolicyAgent
from provingground.adapters.http_agent import HTTPAgent
from provingground.adapters.llm_tool_agent import LLMToolAgent
from provingground.core import Environment, Judge, Metric
from provingground.envs import gym as gym_envs
from provingground.envs.gridworld import GridWorld
from provingground.envs.locomotion import LocomotionEnv
from provingground.envs.manipulation import PickPlaceEnv
from provingground.envs.pick_place_battery import PickPlaceBatteryEnv
from provingground.envs.tool_sandbox import ToolSandbox
from provingground.judges import RuleJudge

ENTRY_POINT_GROUP = "provingground.plugins"

EnvFactory = Callable[[Mapping[str, Any]], Environment]
AdapterFactory = Callable[..., AgentAdapter]
MetricFactory = Callable[[], Metric]
JudgeFactory = Callable[[], Judge]


class PluginError(RuntimeError):
    """A plugin failed to load or registered a duplicate name."""


@dataclass
class Registry:
    envs: dict[str, EnvFactory] = field(default_factory=dict)
    adapters: dict[str, AdapterFactory] = field(default_factory=dict)
    metrics: dict[str, MetricFactory] = field(default_factory=dict)
    judges: dict[str, JudgeFactory] = field(default_factory=dict)
    suites: dict[str, bytes] = field(default_factory=dict)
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

    def add_env(self, name: str, factory: EnvFactory) -> None:
        self._add("env", self.envs, name, factory)

    def add_adapter(self, name: str, factory: AdapterFactory) -> None:
        self._add("adapter", self.adapters, name, factory)

    def add_metric(self, name: str, factory: MetricFactory) -> None:
        self._add("metric", self.metrics, name, factory)

    def add_judge(self, name: str, factory: JudgeFactory) -> None:
        self._add("judge", self.judges, name, factory)

    def add_suite(self, name: str, raw_yaml: bytes) -> None:
        self._add("suite", self.suites, name, raw_yaml)

    def make_env(self, name: str, params: Mapping[str, Any]) -> Environment:
        if name not in self.envs:
            raise PluginError(
                f"unknown environment {name!r} (known: {', '.join(sorted(self.envs))})"
            )
        return self.envs[name](params)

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
    reg.add_env("mujoco-locomotion", LocomotionEnv)
    reg.add_adapter("gymnasium-policy", GymnasiumPolicyAgent)
    reg.add_adapter("http-agent", HTTPAgent)
    reg.add_adapter("llm-tool-agent", LLMToolAgent)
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
    reg._current = "builtin"
    return reg

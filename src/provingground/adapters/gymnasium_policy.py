"""``gymnasium-policy``: a Python file (or package directory) exposing ``act(obs)`` and,
optionally, ``reset(seed)``, ``usage()`` and ``sai_extension()``. Loaded by path; **this
executes the file's code in-process**, so only run agents you trust, or use the docker backend.

``sai_extension()``, if defined, is called after every ``act`` and may return the SAI v0.2 agent
fields for that step: ``{"world_model": {...}, "escalation_flag": bool}`` (see
docs/sai/world-model-extension.md). The runner validates them; ``shift_context`` is rejected.

``usage()``, if defined, is called after every ``act`` and may return per-step numbers the runner
records like an adapter's usage counters: ``tokens_in``, ``tokens_out``, ``gpu_seconds`` and
``confidence`` (the agent's probability of success, 0..1, read by calibration metrics). Other
keys and non-numeric values are ignored."""

from __future__ import annotations

import hashlib
import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from provingground.adapters.base import AgentAdapter, AgentError, hash_path
from provingground.core import Action, Observation

USAGE_KEYS = ("tokens_in", "tokens_out", "gpu_seconds", "confidence")


def _load_module(path: Path) -> ModuleType:
    target = path / "__init__.py" if path.is_dir() else path
    if not target.is_file():
        raise AgentError(f"agent not found: {path}")
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()[:12]
    mod_name = f"_pg_agent_{digest}"
    spec = importlib.util.spec_from_file_location(
        mod_name, target, submodule_search_locations=[str(path)] if path.is_dir() else None
    )
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise AgentError(f"cannot import agent from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise AgentError(f"agent {path} failed to import: {type(exc).__name__}: {exc}") from exc
    return module


class GymnasiumPolicyAgent(AgentAdapter):
    adapter = "gymnasium-policy"

    def __init__(self, ref: str, name: str | None = None, model: str | None = None) -> None:
        self.path = Path(ref)
        super().__init__(ref, name or self.path.stem, model)
        self.module = _load_module(self.path)
        act = getattr(self.module, "act", None)
        if not callable(act):
            raise AgentError(f"{ref} must define a callable act(obs)")
        self._act: Any = act
        reset = getattr(self.module, "reset", None)
        self._reset: Any = reset if callable(reset) else None
        ext = getattr(self.module, "sai_extension", None)
        self._ext: Any = ext if callable(ext) else None
        usage = getattr(self.module, "usage", None)
        self._usage_fn: Any = usage if callable(usage) else None

    def reset(self, seed: int) -> None:
        if self._reset is not None:
            self._reset(seed)

    def act(self, observation: Observation) -> Action:
        action = self._act(observation)
        if self._usage_fn is not None:
            reported = self._usage_fn()
            if isinstance(reported, dict):
                for key in USAGE_KEYS:
                    value = reported.get(key)
                    if isinstance(value, int | float) and not isinstance(value, bool):
                        if not math.isfinite(value) or value < 0:
                            continue
                        if key.startswith("tokens"):
                            if isinstance(value, int):
                                self._usage[key] = value
                        else:
                            self._usage[key] = float(value)
        if self._ext is not None:
            try:
                reported = self._ext()
            except Exception as exc:  # a broken report must not fail the action
                reported = {"sai_extension_error": f"{type(exc).__name__}"}
            self._set_sai_extension(reported)
            if isinstance(reported, dict) and "sai_extension_error" in reported:
                self._sai_ext = {"sai_extension_error": reported["sai_extension_error"]}
        return action

    def fingerprint(self) -> str:
        return hash_path(self.path)

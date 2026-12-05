"""MOCK reference policy agent for the ``humanoid-adaptation`` and ``locomotion-robustness``
suites (ADR-0023, docs/reference-policies.md).

This is a **mock**: a PD posture hold with no trained weights, wrapped by
:class:`provingground.adapters.reference_policy.ReferencePolicyAgent`. It picks the mock that
matches the observation length on its first step (45: ``Humanoid-v5``, 105: ``Ant-v5``). Its
scores say nothing about any real robot or trained policy.

    pg run humanoid-adaptation --agent examples/reference_policy_agent.py
"""

from __future__ import annotations

from provingground.adapters.reference_policy import MOCKS_BY_OBS_LEN, ReferencePolicyAgent

_agent: ReferencePolicyAgent | None = None
_seed: int | None = None


def reset(seed: int) -> None:
    global _seed
    _seed = seed
    if _agent is not None:
        _agent.reset(seed)


def act(obs: list[float]) -> list[float]:
    global _agent
    if _agent is None:
        factory = MOCKS_BY_OBS_LEN.get(len(obs))
        if factory is None:
            raise ValueError(f"no mock reference policy for a {len(obs)}-entry observation")
        _agent = ReferencePolicyAgent(factory())
        if _seed is not None:
            _agent.reset(_seed)
    return _agent.act(obs)


def sai_extension() -> dict:
    return dict(_agent.sai_extension()) if _agent is not None else {}

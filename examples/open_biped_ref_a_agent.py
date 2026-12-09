"""``open-biped-ref-a`` reference agent for the ``open-biped-locomotion`` suite (ADR-0026
amendment 3, docs/reference-policies.md).

A real trained policy, simulation only. Needs the ``mujoco`` and ``reference`` extras and the
pinned ONNX weights. The release download is [TBD] until the founder approves the release
asset, so for now point ``PG_OPEN_BIPED_REF_A_ONNX`` at a local copy; its sha256 must be the
pinned one or nothing is loaded:

    PG_OPEN_BIPED_REF_A_ONNX=/path/to/open-biped-ref-a.onnx \
        pg run open-biped-locomotion --agent examples/open_biped_ref_a_agent.py

Results are simulation facts under demo settings [VALIDATE], not claims about a physical robot.
"""

from __future__ import annotations

from provingground.adapters.open_biped_ref_a import load_open_biped_ref_a
from provingground.adapters.reference_policy import ReferencePolicyAgent

_agent: ReferencePolicyAgent | None = None


def _get() -> ReferencePolicyAgent:
    global _agent
    if _agent is None:
        _agent = load_open_biped_ref_a()  # weights checked before anything is loaded
    return _agent


def reset(seed: int) -> None:
    _get().reset(seed)


def act(obs: list[float]) -> list[float]:
    return _get().act(obs)


def sai_extension() -> dict:
    return dict(_agent.sai_extension()) if _agent is not None else {}

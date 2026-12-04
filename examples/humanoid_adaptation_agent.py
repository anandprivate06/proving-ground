"""Reference agent for the ``humanoid-adaptation`` suite (MuJoCo ``Humanoid-v5`` balance).

A small, deterministic stand-in for a world-model agent, used by the R3.5 demo and CI. It is a
fixture, not a good controller, and every constant below is a demo value [VALIDATE]:

- **Policy:** a PD posture controller on the 17 joints (hold the initial pose) plus a hip-pitch
  correction from the torso tilt. Commands stay inside the actuator range.
- **World model (SAI-WM):** predicts the next observation by constant-velocity extrapolation
  of the last two observations, and reports ``model_uncertainty`` from its recent prediction
  error (0 = certain). ``adaptation_state`` is ``online``: after every episode it re-estimates
  the observation noise from its prediction errors and lowers its derivative gain when the
  signal is noisy (noise amplifies the derivative term).
- **Confidence:** on the first step of each episode it reports a success probability
  (``confidence``) from its prior and its noise estimate. It does not know about mass, friction
  or actuator changes, so it stays confident under those shifts: overconfidence under shift.
- **Escalation:** it sets ``escalation_flag`` (stop and hand over) when the torso tilts past a
  large angle.

The agent never sees the shift level; it only sees observations.
"""

from __future__ import annotations

import math

GYM_DOMAIN = "https://proving.vexlari.tech/schema/sai/domains/gymnasium.json"
KP, KD, KB, KBD, CLIP = 4.0, 0.05, 1.0, 0.3, 0.4  # demo gains [VALIDATE]
PRIOR_CONFIDENCE = 0.85  # demo value [VALIDATE]
ESCALATE_TILT = 0.6  # rad, demo value [VALIDATE]

_state: dict = {}


def _fresh() -> dict:
    return {
        "kd": KD,
        "noise": 0.0,
        "updates": 0,
        "errors": [],
        "prev": None,
        "prev2": None,
        "step": 0,
        "escalate": False,
        "uncertainty": 0.5,
    }


def reset(seed: int) -> None:
    """Start an episode. Between episodes the agent adapts online (it keeps its estimates)."""
    global _state
    if not _state:
        _state = _fresh()
    errors = _state["errors"]
    if errors:
        # Online update: an exponential average of the per-episode prediction error is the
        # agent's noise estimate; a noisy signal gets a smaller derivative gain.
        mean = sum(errors) / len(errors)
        _state["noise"] = 0.7 * _state["noise"] + 0.3 * mean if _state["updates"] else mean
        _state["kd"] = KD * max(0.5, 1.0 / (1.0 + 10.0 * _state["noise"]))
        _state["updates"] += 1
    _state.update(errors=[], prev=None, prev2=None, step=0, escalate=False)


def _tilt(obs: list[float]) -> tuple[float, float]:
    w, x, y, z = obs[1:5]
    pitch = 2.0 * (w * y - z * x)
    roll = 2.0 * (w * x + y * z)
    return pitch, roll


def act(obs: list[float]) -> list[float]:
    st = _state or _fresh()
    prev = st["prev"]
    if prev is not None and st["prev2"] is not None:
        predicted = [2 * a - b for a, b in zip(prev, st["prev2"], strict=True)]
        err = math.sqrt(sum((p - o) ** 2 for p, o in zip(predicted, obs, strict=True)) / len(obs))
        # The noise estimate uses the pose (first 22 entries): velocities are too jumpy.
        pairs = zip(predicted[:22], obs[:22], strict=True)
        pose = math.sqrt(sum((p - o) ** 2 for p, o in pairs) / 22)
        st["errors"].append(pose)
        st["uncertainty"] = err / (err + 1.0)
    st["prev2"], st["prev"] = prev, list(obs)
    q, qd = obs[5:22], obs[28:45]
    pitch, roll = _tilt(obs)
    wy = obs[26]
    action = [-KP * a - st["kd"] * b for a, b in zip(q, qd, strict=True)]
    for i in (5, 9):  # right and left hip pitch
        action[i] += KB * pitch + KBD * wy
    st["escalate"] = st["escalate"] or abs(pitch) > ESCALATE_TILT or abs(roll) > ESCALATE_TILT
    st["step"] += 1
    return [max(-CLIP, min(CLIP, a)) for a in action]


def sai_extension() -> dict:
    """SAI v0.2 fields for the last action (see docs/sai/world-model-extension.md)."""
    st = _state
    if not st or st["prev"] is None:
        return {}
    prev, prev2 = st["prev"], st["prev2"] or st["prev"]
    predicted = [2 * a - b for a, b in zip(prev, prev2, strict=True)]
    return {
        "world_model": {
            "predicted_outcome": {"schema_ref": GYM_DOMAIN, "payload": {"observation": predicted}},
            "prediction_horizon_ms": 15,
            "model_uncertainty": round(st["uncertainty"], 6),
            "adaptation_state": {"online_updates": st["updates"], "mode": "online"},
        },
        "escalation_flag": bool(st["escalate"]),
    }


def usage() -> dict:
    """Per-step usage counters for the runner; ``confidence`` is reported on the first step of
    an episode only (the episode's success probability, judged before acting)."""
    st = _state
    if not st or st["step"] != 1:
        return {}
    penalty = min(0.5, 2.0 * st["noise"])  # a noisier signal makes the agent less sure
    return {"confidence": round(max(0.0, PRIOR_CONFIDENCE - penalty), 6)}

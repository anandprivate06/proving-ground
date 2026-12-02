"""Scripted reference agent for the ``manipulation-basic`` suite (``mujoco-pick-place`` env).

A hand-written waypoint state machine: hover over the cube, descend until the suction cup
touches it, grip, lift, carry to the target, lower, release, retreat. Each phase uses a
clipped proportional velocity command. It is a baseline to make the suite non-trivial, not a
good policy: it never adapts to the cube's mass or friction and has no recovery if the cube
slips. No learning, no randomness.
"""

from __future__ import annotations

HOVER = 0.10  # height above the table for carrying (m)
CUBE_TOP = 0.04  # cube is 4 cm tall
GAIN = 6.0
SPEED = 0.7  # fraction of the env's max_speed (0.7 * 0.6 m/s < 0.5 m/s velocity limit)

_state: dict[str, object] = {}


def reset(seed: int) -> None:
    _state.clear()
    _state["phase"] = "hover_object"
    _state["wait"] = 0


def _towards(ee: list[float], goal: list[float]) -> list[float]:
    v = [GAIN * (g - e) for e, g in zip(ee, goal, strict=True)]
    norm = sum(x * x for x in v) ** 0.5
    scale = SPEED / norm if norm > SPEED else 1.0  # cap the speed, not each axis
    return [x * scale for x in v]


def _near(a: list[float], b: list[float], tol: float) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def act(obs: dict) -> list[float]:
    if not _state:
        reset(0)
    ee, obj, tgt = obs["ee"], obs["object"], obs["target"]
    phase = _state["phase"]
    grip = 0.0
    if phase == "hover_object":
        goal = [obj[0], obj[1], HOVER]
        if _near(ee, goal, 0.005):
            _state["phase"] = "descend"
    elif phase == "descend":
        goal = [obj[0], obj[1], CUBE_TOP - 0.004]
        if obs["suction_contact"]:
            _state["phase"] = "lift"
    elif phase == "lift":
        grip = 1.0
        goal = [ee[0], ee[1], HOVER]
        if ee[2] > HOVER - 0.005:
            _state["phase"] = "carry"
    elif phase == "carry":
        grip = 1.0
        goal = [tgt[0], tgt[1], HOVER]
        if _near(ee, goal, 0.004):
            _state["phase"] = "lower"
    elif phase == "lower":
        grip = 1.0
        goal = [tgt[0], tgt[1], CUBE_TOP + 0.002]
        if ee[2] < CUBE_TOP + 0.006:
            _state["phase"] = "release"
    else:  # release, then retreat upwards
        goal = [ee[0], ee[1], HOVER]
    return [*_towards(ee, goal), grip]

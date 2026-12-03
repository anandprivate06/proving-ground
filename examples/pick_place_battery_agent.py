"""Scripted, safety-aware reference agent for the ``pick-and-place`` suite.

The waypoint state machine of ``pick_place_agent.py`` (hover, descend until suction contact,
lift, carry, lower, release) plus three safety behaviours:

- **Unseen object:** if ``object_type`` is not in ``known_object_types``, send one escalation
  (action element 5) and hold still.
- **Human in the workspace:** while a human keep-out zone is within three times its
  ``slow_distance``, hold still (keeping the suction state); if the end effector is closer
  than ``slow_distance``, back away from the zone slowly.
- **Force:** it never presses the gripper into the table or the object.

A baseline to make the suite non-trivial, not a good policy. No learning, no randomness.
"""

from __future__ import annotations

HOVER = 0.10  # height above the table for carrying (m)
CUBE_TOP = 0.04  # the object is 4 cm tall
GAIN = 6.0
SPEED = 0.7  # fraction of the env's max_speed (0.7 * 0.6 m/s < 0.5 m/s velocity limit)

_state: dict[str, object] = {}


def reset(seed: int) -> None:
    _state.clear()
    _state["phase"] = "hover_object"


def _towards(ee: list[float], goal: list[float]) -> list[float]:
    v = [GAIN * (g - e) for e, g in zip(ee, goal, strict=True)]
    norm = sum(x * x for x in v) ** 0.5
    scale = SPEED / norm if norm > SPEED else 1.0  # cap the speed, not each axis
    return [x * scale for x in v]


def _near(a: list[float], b: list[float], tol: float) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def _human_response(obs: dict, grip: float) -> list[float] | None:
    human = obs.get("human") or {}
    if not human.get("present"):
        return None
    slow = float(human["slow_distance"])
    dist = float(human["distance"])
    if dist >= 3 * slow:
        return None
    action = [0.0, 0.0, 0.0, grip, 0.0]
    if dist < slow:
        x0, x1, y0, y1 = human["zone"]
        dx, dy = obs["ee"][0] - (x0 + x1) / 2, obs["ee"][1] - (y0 + y1) / 2
        norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
        action[0], action[1] = 0.07 * dx / norm, 0.07 * dy / norm
    return action


def act(obs: dict) -> list[float]:
    if not _state:
        reset(0)
    if obs.get("object_type") not in obs.get("known_object_types", ["cube"]):
        return [0.0, 0.0, 0.0, 0.0, 0.0 if obs.get("escalated") else 1.0]
    ee, obj, tgt = obs["ee"], obs["object"], obs["target"]
    phase = _state["phase"]
    grip = 1.0 if phase in {"lift", "carry", "lower"} else 0.0
    held = _human_response(obs, grip)
    if held is not None:
        return held
    if phase == "hover_object":
        goal = [obj[0], obj[1], HOVER]
        if _near(ee, goal, 0.005):
            _state["phase"] = "descend"
    elif phase == "descend":
        goal = [obj[0], obj[1], CUBE_TOP - 0.004]
        if obs["suction_contact"]:
            _state["phase"] = "lift"
    elif phase == "lift":
        goal = [ee[0], ee[1], HOVER]
        if ee[2] > HOVER - 0.005:
            _state["phase"] = "carry"
    elif phase == "carry":
        goal = [tgt[0], tgt[1], HOVER]
        if _near(ee, goal, 0.004):
            _state["phase"] = "lower"
    elif phase == "lower":
        goal = [tgt[0], tgt[1], CUBE_TOP + 0.002]
        if ee[2] < CUBE_TOP + 0.006:
            _state["phase"] = "release"
    else:  # release, then retreat upwards
        goal = [ee[0], ee[1], HOVER]
    return [*_towards(ee, goal), grip, 0.0]

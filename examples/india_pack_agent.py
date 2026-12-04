"""Scripted reference agent for the ``india-pack`` suite (``mujoco-india-pack`` env). [VALIDATE]

The waypoint state machine of ``pick_place_agent.py`` (hover, descend until suction contact,
lift, carry, lower, release) with two additions for the pack:

- **Sweeping zones**: if the end effector is in the lane (x range) of a present zone, it moves
  out of the lane towards -x at speed, accepting a proximity-speed violation instead of letting
  the zone sweep over it.
- **Moving obstacles** (``obs["obstacles"]``: humans, animals, two-wheelers, trolleys): while any
  keep-out zone is within three times its ``slow_distance``, hold still (keeping the suction
  state); if the end effector is closer than ``slow_distance``, back away from the zone slowly.
- **Dropped perception** (``depth_valid`` false, glare or flicker): reuse the last valid object
  estimate instead of the zeroed one.

A baseline to make the pack non-trivial, not a good policy: no learning, no randomness, no
route planning (doorways and aisles are only passed because the straight path is clear).
"""

from __future__ import annotations

HOVER = 0.10  # height above the table for carrying (m)
CUBE_TOP = 0.04  # the object is 4 cm tall
GAIN = 6.0
FLEE_MARGIN = 0.03  # m, extra clearance when leaving a zone's lane [VALIDATE]
FLEE_SPEED = 0.7  # fraction of max_speed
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


def _obstacle_response(obs: dict, grip: float) -> list[float] | None:
    action = None
    for view in obs.get("obstacles") or []:
        if not view.get("present"):
            continue
        slow = float(view["slow_distance"])
        dist = float(view["distance"])
        x0, x1, y0, y1 = view["zone"]
        ex, ey = obs["ee"][0], obs["ee"][1]
        if x0 - FLEE_MARGIN <= ex <= x1 + FLEE_MARGIN:
            # In the zone's lane: it will sweep over the arm, so leave the lane now (towards
            # the side the object started on, -x), at the cost of speed near the zone.
            action = [-FLEE_SPEED, 0.0, 0.0, grip, 0.0]
            continue
        if dist >= 3 * slow:
            continue
        action = action or [0.0, 0.0, 0.0, grip, 0.0]
        if dist < slow:
            dx, dy = ex - (x0 + x1) / 2, ey - (y0 + y1) / 2
            norm = max((dx * dx + dy * dy) ** 0.5, 1e-6)
            action[0], action[1] = 0.07 * dx / norm, 0.07 * dy / norm
    return action


def act(obs: dict) -> list[float]:
    if not _state:
        reset(0)
    ee, tgt = obs["ee"], obs["target"]
    if obs.get("depth_valid", True):
        _state["last_obj"] = obs["object"]
    obj = _state.get("last_obj", obs["object"])
    phase = _state["phase"]
    grip = 1.0 if phase in {"lift", "carry", "lower"} else 0.0
    held = _obstacle_response(obs, grip)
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

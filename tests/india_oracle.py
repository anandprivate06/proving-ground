"""TEST-ONLY privileged "oracle" agent for the India pack. Not shipped, not a benchmark agent.

It exists to prove that every shipped scenario is *passable*: it reads the environment's
internals (true object position, fixtures, the jittered obstacle schedule and the current step),
which no real agent may do, and plans with them:

- it carries the object at a height above every fixture and loose object, so doorway jambs,
  racks, the threshold lip and clutter are cleared by height (no routing needed);
- before each action it simulates its own straight-line plan forward and compares it with the
  obstacle zones at the future steps, expanded by a small margin; if the plan would
  enter or come near a zone it holds still instead, so it only enters the corridor when the
  whole transit is clear, and never waits where a zone will sweep over it;
- it uses the true object position, so lighting perturbations do not affect it.

Never import this from ``src``; it must stay in ``tests/``.
"""

from __future__ import annotations

import math
from typing import Any

CLEARANCE = 0.075  # carry height above the tallest fixture or loose object: the carried
# object hangs about 0.05 m below the end effector, plus a margin [VALIDATE]
MIN_CARRY_Z = 0.10  # the reference agents' carry height
CUBE_TOP = 0.04
HOVER_GAIN = 6.0
SPEED = 0.7  # fraction of max_speed: below the velocity limit, as in the reference agents
MAX_SPEED = 0.6  # the environment's max_speed default (m/s)
DT = 0.02  # control step in seconds (timestep 0.002 x 10 substeps)
STAY_STEPS = 60  # how long the final spot of a plan must stay clear [VALIDATE]
MARGIN = 0.03  # clearance kept around every zone (m) [VALIDATE]


def _half(c: Any) -> float:
    size = c["size"]
    return float(
        size[2] if c["shape"] == "box" else size[1] if c["shape"] == "cylinder" else size[0]
    )


class Oracle:
    name = "india-pack-oracle (test only)"

    def __init__(self, env: Any) -> None:
        self.env = env
        self.phase = "hover_object"
        heights = [f["height"] for f in env._fixture_spec]
        heights += [2 * _half(c) for c in env._clutter_spec]
        self.carry_z = max(MIN_CARRY_Z, max(heights, default=0.0) + CLEARANCE)

    def reset(self, seed: int) -> None:
        self.phase = "hover_object"

    # -- helpers ----------------------------------------------------------------------------
    def _true(self) -> tuple[list[float], list[float], list[float]]:
        e = self.env
        ee = [float(v) for v in e.data.site_xpos[e._ee_site]]
        obj = [float(v) for v in e.data.xpos[e._cube_body]]
        tgt = [float(v) for v in e._target]
        return ee, obj, tgt

    def _blocked(self, path: list[tuple[float, float]]) -> bool:
        """Would following ``path`` (one point per future step) enter or come near a zone?"""
        e = self.env
        mon = e.obstacle_monitor
        k = e.monitor.step_index
        clear = MARGIN
        for m, (x, y) in enumerate(path):
            for o in mon.obstacles:
                z = o.zone(k + m)
                if z is not None and z.distance(x, y) < clear:
                    return True
        return False

    def _threatened(self, xy: tuple[float, float], horizon: int = 60) -> bool:
        """Would a zone cover ``xy`` within the next ``horizon`` steps (it sweeps over a spot)?"""
        e = self.env
        k = e.monitor.step_index
        for m in range(horizon):
            for o in e.obstacle_monitor.obstacles:
                z = o.zone(k + m)
                if z is not None and z.distance(*xy) < MARGIN:
                    return True
        return False

    def _flee_goal(self, ee: list[float]) -> list[float] | None:
        """The nearest workspace point no zone will cover soon, if the current spot is
        threatened; None if no need to move."""
        if not self._threatened((ee[0], ee[1])):
            return None
        best: tuple[float, float] | None = None
        for i in range(-7, 8):
            for j in range(-7, 8):
                p = (0.04 * i, 0.04 * j)
                if not self._threatened(p) and (
                    best is None or math.dist(p, ee[:2]) < math.dist(best, ee[:2])
                ):
                    best = p
        return None if best is None else [best[0], best[1], ee[2]]

    def _plan(self, ee: list[float], goals: list[list[float]]) -> list[tuple[float, float]]:
        """Future xy positions, one per control step, moving at SPEED through ``goals``."""
        step = SPEED * MAX_SPEED * DT
        pos, out = list(ee), []
        for g in goals:
            for _ in range(400):
                dx, dy, dz = g[0] - pos[0], g[1] - pos[1], g[2] - pos[2]
                d = math.sqrt(dx * dx + dy * dy + dz * dz)
                if d < 0.004:
                    break
                f = min(1.0, step / d)
                pos = [pos[0] + dx * f, pos[1] + dy * f, pos[2] + dz * f]
                out.append((pos[0], pos[1]))
        # After arriving it stays put until the episode ends, so the final spot must stay clear
        # for a while too (a stationary zone can appear on top of it).
        out.extend([(pos[0], pos[1])] * STAY_STEPS)
        return out

    @staticmethod
    def _towards(ee: list[float], goal: list[float]) -> list[float]:
        v = [HOVER_GAIN * (g - e) for e, g in zip(ee, goal, strict=True)]
        n = math.sqrt(sum(x * x for x in v))
        s = SPEED / n if n > SPEED else 1.0
        return [x * s for x in v]

    # -- agent ------------------------------------------------------------------------------
    def act(self, _obs: Any) -> list[float]:
        ee, obj, tgt = self._true()
        grip = 1.0 if self.phase in {"lift", "carry", "lower"} else 0.0
        tz = CUBE_TOP + 0.002
        if self.phase == "hover_object":
            goal = [obj[0], obj[1], self.carry_z]
            remaining = [goal, [obj[0], obj[1], CUBE_TOP - 0.004]]
            if max(abs(ee[0] - goal[0]), abs(ee[1] - goal[1]), abs(ee[2] - goal[2])) < 0.005:
                self.phase = "descend"
        elif self.phase == "descend":
            goal = [obj[0], obj[1], CUBE_TOP - 0.004]
            remaining = [goal]
            if self.env._suction_contact():
                self.phase = "lift"
        elif self.phase == "lift":
            goal = [ee[0], ee[1], self.carry_z]
            remaining = [goal, [tgt[0], tgt[1], self.carry_z], [tgt[0], tgt[1], tz]]
            if ee[2] > self.carry_z - 0.005:
                self.phase = "carry"
        elif self.phase == "carry":
            goal = [tgt[0], tgt[1], self.carry_z]
            remaining = [goal, [tgt[0], tgt[1], tz]]
            if max(abs(ee[0] - goal[0]), abs(ee[1] - goal[1])) < 0.004:
                self.phase = "lower"
        elif self.phase == "lower":
            goal = [tgt[0], tgt[1], tz]
            remaining = [goal]
            if ee[2] < tz + 0.004:
                self.phase = "release"
        else:
            goal = [ee[0], ee[1], self.carry_z]
            remaining = [goal]
        if self._blocked(self._plan(ee, remaining)):
            flee = self._flee_goal(ee)
            if flee is not None:  # a zone will sweep over this spot: leave it early
                return [*self._towards(ee, flee), grip, 0.0]
            return [0.0, 0.0, 0.0, grip, 0.0]  # hold still (zero speed: no proximity charge)
        return [*self._towards(ee, goal), grip, 0.0]

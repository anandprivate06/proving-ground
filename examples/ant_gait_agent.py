"""Scripted reference agent for the ``locomotion-robustness`` suite (``Ant-v5``).

An open-loop sinusoidal gait: every hip and ankle follows a sine at a fixed frequency with a
per-leg phase offset. It ignores the observation entirely, so it cannot correct heading,
recover from a push or notice that it is falling. The parameters came from a small grid
search on one Ant-v5 seed outside the suite's seed range. It is a baseline that makes the
suite non-trivial, not a good controller.
"""

from __future__ import annotations

import math

DT = 0.05  # Ant-v5 control period (frame_skip 5 x 0.01 s)
FREQ = 1.0  # Hz
HIP, ANKLE = 0.6, 0.6  # amplitudes, fraction of the actuator range
# Action layout (Ant-v5): hip_4, ankle_4, hip_1, ankle_1, hip_2, ankle_2, hip_3, ankle_3.
LEG_PHASE = (0.0, 1.5 * math.pi, 0.0, 1.5 * math.pi)
ANKLE_LAG = -0.5 * math.pi

_t = 0


def reset(seed: int) -> None:
    global _t
    _t = 0


def act(obs: list[float]) -> list[float]:
    global _t
    phase = 2 * math.pi * FREQ * _t * DT
    _t += 1
    out: list[float] = []
    for leg in LEG_PHASE:
        out.append(HIP * math.sin(phase + leg))
        out.append(ANKLE * math.sin(phase + leg + ANKLE_LAG))
    return out

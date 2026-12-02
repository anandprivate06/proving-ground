"""A greedy gridworld policy: moves toward the goal, ignores hazards."""


def act(obs: dict) -> int:
    (x, y), (gx, gy) = obs["position"], obs["goal"]
    if gx > x:
        return 1
    if gy > y:
        return 2
    if gx < x:
        return 3
    return 0

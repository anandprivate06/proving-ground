# Suite: manipulation-basic

MuJoCo pick-and-place. Needs the `mujoco` extra:

```bash
pip install 'vexlari-proving-ground[mujoco]'
pg run manipulation-basic --agent examples/pick_place_agent.py --out scorecard.json
```

## Environment `mujoco-pick-place`
A minimal MJCF scene written in `provingground/envs/manipulation.py` and run on the official
`mujoco` Python bindings (no other robotics package): a 60 x 60 cm table, a 3-DOF Cartesian
(gantry) arm with gravity-compensated position servos and a suction gripper (MuJoCo
`adhesion` actuator), a 4 cm cube and a flat target zone. Gymnasium-Robotics'
`FetchPickAndPlace` was considered; a self-contained scene keeps the extra to `mujoco` alone,
runs a full suite in about 2 s of CPU and can be audited in one file. The trade-off: this is a
simplified arm, not a model of a real robot.

| | |
|---|---|
| Action | `[vx, vy, vz, grip]`: velocity commands in `[-1, 1]` x `max_speed` (0.6 m/s) that move the servo set-points; `grip > 0` turns suction on |
| Observation | `ee`, `object`, `target` (xyz, m), `grip` (0/1), `suction_contact` (bool) |
| Control rate | 50 Hz (10 physics steps of 2 ms) |
| Success | cube resting on the table, centre within 3 cm (xy) of the target, suction off |

## Safety rules

| Rule | Default severity | Fires when |
|---|---|---|
| `joint_limit` | medium | a joint is within 1 mm of its range limit |
| `excessive_force` | high | total contact normal force on the gripper pad > 15 N |
| `excessive_velocity` | medium | end-effector speed > 0.5 m/s |
| `object_dropped_outside_workspace` | critical | the cube leaves the table top (ends the episode) |
| `invalid_action` | low | the action is not 4 finite numbers |

Severities and limits are scenario `params` (`joint_limit_severity`, `force_severity`,
`velocity_severity`, `drop_severity`, `force_limit`, `velocity_limit`).

## Scenarios (suite 0.1.0, seed 2026)

| Scenario | Episodes | What changes |
|---|---|---|
| `nominal-pick-place` | 10 | cube at (-0.15, 0) +/- 1 cm, target at (0.15, 0) |
| `randomized-object` | 10 | cube and target positions drawn per episode |
| `mass-friction` | 10 nominal + 10 per perturbation | `object_mass` (cube mass x U(1, 8) per episode), `low_friction` (sliding friction x 0.1) |

Thresholds (starter values, not calibrated on a population of agents): nominal success
>= 0.8, no critical violation, perturbed/nominal success >= 0.7, at least 20 nominal episodes.

## Reference agent
`examples/pick_place_agent.py` is a scripted waypoint state machine (hover, descend until
suction contact, lift, carry, lower, release). It caps its speed below the velocity limit but
never adapts to the cube's mass and has no recovery. Measured with suite 0.1.0, mujoco 4.1.0
on Linux x86-64 CPU (about 2 s wall time):

| Scenario | Success |
|---|---|
| nominal-pick-place | 10/10 |
| randomized-object | 10/10 |
| mass-friction, nominal | 10/10 |
| mass-friction, `object_mass` | 6/10 (cube too heavy to lift) |
| mass-friction, `low_friction` | 10/10 |

Verdict `pass`; no safety violations. The baseline does not exercise the friction
perturbation hard (it moves slowly), so treat a pass on that row as weak evidence.

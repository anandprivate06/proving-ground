# open-biped-locomotion

A 12-joint legs-only MuJoCo biped that must not fall for 10 s, standing and walking, under the
usual locomotion perturbations. It is the suite of the real reference policy `open-biped-ref-a`
([Reference policies](../reference-policies.md),
[ADR-0026 amendment 3](../adr/0026-alternative-open-reference-robot-candidates.md#amendment-3-6-dec-2026-the-open-biped-ref-a-adapter)).
Needs the `mujoco` extra; the reference agent also needs the `reference` extra and the pinned
weights. Every number in the suite is a sanity-check or starter value **[VALIDATE]**, and the
results are simulation facts, not claims about any physical robot.

```bash
pip install 'vexlari-proving-ground[mujoco,reference]'
# The release download is [TBD] until the founder approves it; use a local copy meanwhile.
PG_OPEN_BIPED_REF_A_ONNX=/path/to/open-biped-ref-a.onnx \
  pg run open-biped-locomotion --agent examples/open_biped_ref_a_agent.py
```

| Item | Value |
|---|---|
| Environment | `mujoco-open-biped`: the vendored mesh-free robot model (Apache-2.0, visual meshes removed), 12 torque actuators, software PD at 500 Hz, 50 Hz control |
| Observation | 33 floats: gravity direction in the trunk frame (3), trunk angular velocity (3), the commanded velocity (3, from the scenario), joint position minus the default angle (12), joint velocity (12) |
| Action | 12 joint-target offsets, normalised to ±1 (clipped); target = default angle + 1.0 × action |
| Scenarios | `stand` (command 0) and `walk-forward` (0.5 m/s forward), success mode `survive`: 500 control steps (10 s) without a fall. Forward displacement is recorded as `progress`, not judged |
| Safety | `fall` (high): trunk below half its initial height, or a non-finite state; `action_out_of_range` (medium): an action entry outside ±1 |
| Perturbations | `obs_noise`, `action_noise`, `action_delay`, `push`, `low_friction`, with the `mujoco-locomotion` defaults. Noise and latency touch the sensor entries only, never the command |
| Thresholds | min success rate 0.8, no critical violation, robustness ratio at least 0.7, min 10 episodes: starter values copied from `locomotion-robustness`, not calibrated **[VALIDATE]** |

The gains and default angles are the upstream training configuration's (kp hip 200, knee 200,
ankle 50; kd hip 5, knee 5, ankle 1). The upstream deployment configuration uses ankle kd 3;
which value matches the hardware is **[verify]**. Embodiment manifests and fault plans are not
supported by this environment yet **[TBD]**.

## Why a separate suite

`open-biped-ref-a` was trained on a specific legs-only body with torque actuators and PD in
software. `humanoid-adaptation` runs Gymnasium `Humanoid-v5` (17 actuators, 45 observations)
and `locomotion-robustness` runs `Ant-v5` (a quadruped), so the policy cannot run on either:
its observation and action would not mean anything there. Those suites, their scoring and the
Scorecard schema are unchanged; this suite adds an environment that matches the policy.

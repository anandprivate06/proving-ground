# Reference policies (mock)

A *reference policy* is a fixed-shape policy that a suite can run as a known baseline
(only a mock, a floor, ships today). It has a
declared observation length, action length and control rate, and the
`ReferencePolicyAgent` wrapper runs it like any other agent
(`provingground.adapters.reference_policy`).

!!! warning "Only a mock ships"
    `MockReferencePolicy` is a hand-written PD posture hold, `a = clip(-kp*q - kd*qd)`, with
    no trained weights. It is not a model of any robot, and its scores say nothing about any
    real robot or trained policy. Its gains are demo values **[VALIDATE]**.
    [ADR-0025](adr/0025-reference-robot-candidate-microduck.md) records why no real trained
    policy is used yet.

```bash
pip install 'vexlari-proving-ground[mujoco]'
pg run humanoid-adaptation --agent examples/reference_policy_agent.py
pg run locomotion-robustness --agent examples/reference_policy_agent.py
```

The example agent picks the mock that matches the observation length on its first step:

| Suite | Environment | Observation | Action | Control step | What to expect |
|---|---|---|---|---|---|
| `humanoid-adaptation` | `Humanoid-v5`, position and velocity only | 45 | 17 | 0.015 s | holds the pose; a floor for the balance task, not a trained baseline |
| `locomotion-robustness` | `Ant-v5`, default observation | 105 | 8 | 0.05 s | holds the pose and does not walk, so it fails the distance task (a floor, not a baseline) |

## What the wrapper does

- **Shape check:** an observation of the wrong length raises an agent error, because it means
  the policy is running on the wrong suite.
- **Fallback:** if the observation has a non-finite value, or the policy returns an action of
  the wrong length or with non-finite values, the wrapper sends a zero action instead. It also
  sets the SAI v0.2 `escalation_flag` for that step, which means it handed over to a fallback.
- **No world model:** a reference policy is model-free, so the wrapper reports no
  `world_model` block. Its traces can reach SAI Full but not SAI-WM
  ([SAI-WM](sai/world-model-extension.md)). It reports no `confidence` either, so the
  calibration metrics that need confidence have no data for it.

## Switching to a real trained policy

A real policy uses the same interface. Its `ReferencePolicySpec` must have `mock=False`, a
pinned `source` URL, the `sha256` of the weights and their SPDX `licence`; the spec refuses to
build without them. All of the following are needed before a real policy is added
(ADR-0025 decision 3):

1. Every artefact the rollout needs is open or openly licensed for commercial use, read and
   recorded: code, weights, and the robot model including its collision meshes. Counsel
   confirms anything marked **[verify]**.
2. Trademark use is cleared, or the reference gets a neutral name.
3. A MuJoCo environment matching the policy's observation and action layout and control rate
   passes a CPU smoke test.
4. The adapter is an optional extra (for example `onnxruntime`) that the core never imports,
   and CI skips it when the extra is missing.
5. The weights are downloaded at runtime from the pinned URL and checked against the pinned
   sha256, failing closed on a mismatch. They are vendored only if the licence allows it, and
   then with attribution in `THIRD_PARTY_NOTICES.md`.
6. There is a `CHANGELOG` entry and an update to this page.

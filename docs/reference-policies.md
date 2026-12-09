# Reference policies

A *reference policy* is a fixed-shape policy that a suite can run as a known baseline. It has a
declared observation length, action length and control rate, and the `ReferencePolicyAgent`
wrapper runs it like any other agent (`provingground.adapters.reference_policy`).

Two kinds exist:

- **Mock (the floor, always ships):** `MockReferencePolicy`, a hand-written PD posture hold
  with no trained weights, for `humanoid-adaptation` and `locomotion-robustness`.
- **Real, simulation only:** `open-biped-ref-a`, a trained 12-joint biped locomotion policy
  run with ONNX Runtime, for the `open-biped-locomotion` suite. Optional extra `reference`;
  the weights are not in the package.

## Mock reference policies

!!! warning "A mock is not a trained policy"
    `MockReferencePolicy` is a hand-written PD posture hold, `a = clip(-kp*q - kd*qd)`, with
    no trained weights. It is not a model of any robot, and its scores say nothing about any
    real robot or trained policy. Its gains are demo values **[VALIDATE]**.
    [ADR-0025](adr/0025-reference-robot-candidate-microduck.md) records why the first
    candidate robot could not be used.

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

## open-biped-ref-a (real, simulation only)

!!! warning "Simulation facts, demo settings"
    `open-biped-ref-a` is a real trained policy, run only in simulation. Everything measured
    with it is a fact about this simulation under sanity-check settings **[VALIDATE]**, not a
    claim about any physical robot, and not a performance claim. Its weights are converted
    from a third-party policy (see `THIRD_PARTY_NOTICES.md` and
    [ADR-0026](adr/0026-alternative-open-reference-robot-candidates.md)); naming the source
    implies no endorsement. Trademark wording is **[verify]**.

```bash
pip install 'vexlari-proving-ground[mujoco,reference]'
pg reference-policy check open-biped-ref-a --weights /path/to/open-biped-ref-a.onnx
PG_OPEN_BIPED_REF_A_ONNX=/path/to/open-biped-ref-a.onnx \
  pg run open-biped-locomotion --agent examples/open_biped_ref_a_agent.py
```

| Item | Value |
|---|---|
| Spec | `open-biped-ref-a`, 47 observations, 12 actions, 50 Hz, `mock=False`, licence Apache-2.0 |
| Weights | ONNX, sha256 `060550f33af05e19694feb731a153f32b15954d23b38b62b02636fe721b72d5f`, ops `Gemm` and `Elu` |
| Download | pinned release URL **[TBD]**: set only after the founder approves the release asset. Until then only a local file works (`--weights` or `PG_OPEN_BIPED_REF_A_ONNX`) |
| Cache | `$PG_CACHE_DIR`, else the user cache directory (`~/.cache/provingground` on Linux) under `reference-policies/` |
| Suite | [open-biped-locomotion](suites/open-biped-locomotion.md), environment `mujoco-open-biped` |

**How the weights are handled (fail closed).** Nothing is loaded unless every check passes:

1. The bytes come from the local file, the cache or the pinned https URL, read once and capped
   at 5,000,000 bytes (the sandbox cap, a resource limit **[VALIDATE]**).
2. `.pt`, `.pth`, `.pkl`, `.ckpt` and similar files, and any bytes that start like a pickle or
   zip (TorchScript) archive, are refused: no pickled code is ever loaded.
3. The sha256 must equal the pinned value. A cached file that fails is deleted and fetched
   again; a download that fails is never written.
4. The ONNX graph passes the same structural check as the sandbox: no external or sparse data,
   no training info, the default op domain only, the op allowlist `Gemm`/`MatMul`/`Add`/`Elu`,
   no subgraphs or local functions, input `[1, 47]` and output `[1, 12]`.
5. The ONNX Runtime session is built from those verified bytes on the CPU, with one thread.

**Observation builder.** The environment reports raw state (33 floats); the policy needs 47.
An `ObservationBuilder`, plugged into `ReferencePolicyAgent(policy, observation_builder=...)`,
keeps the policy-side state: the gait clock (`cos`/`sin` of 2π × phase; the phase starts at 0
on reset, advances by frequency / 50 per step and runs only while the command is non-zero), the
command copied from the environment observation, the scales of the upstream configuration
(joint velocity × 0.1, others × 1) and the last action. The gait frequency defaults to 1.5 Hz,
the mean of the training range of 1 to 2 Hz. The hook is additive: without a builder the
wrapper behaves exactly as before.

**What has been observed so far.** In the ADR-0026 sandbox (GitHub Actions run 47559418082 on
main `a8c6200a`), the ONNX file with the sha256 above, run by itself in a network-less container
on the mesh-free model with 10 s rollouts, did not fall in the stand scenario for seeds 0 to 4
and did not fall walking forward at 0.5 m/s for seeds 0 to 4, with forward displacements of
4.056 to 4.082 m. Those are the sandbox's facts under its **[VALIDATE]** settings, not a
benchmark result. The `mujoco-open-biped` environment ports that control loop; whether it
reproduces those facts with the locked ONNX Runtime version is **[verify]** (a local test runs
when `PG_OPEN_BIPED_REF_A_ONNX` is set).

## What the wrapper does

- **Shape check:** an observation of the wrong length raises an agent error, because it means
  the policy is running on the wrong suite. With a builder, the environment observation must
  have the builder's input length and the builder's output the policy's length.
- **Fallback:** if the observation has a non-finite value, or the policy returns an action of
  the wrong length or with non-finite values, the wrapper sends a zero action instead. It also
  sets the SAI v0.2 `escalation_flag` for that step, which means it handed over to a fallback.
  A builder is told the action actually sent (the zero action on a fallback step).
- **No world model:** a reference policy is model-free, so the wrapper reports no
  `world_model` block. Its traces can reach SAI Full but not SAI-WM
  ([SAI-WM](sai/world-model-extension.md)). It reports no `confidence` either, so the
  calibration metrics that need confidence have no data for it.

## Adding another real policy

A real policy uses the same interface. Its `ReferencePolicySpec` must have `mock=False`, a
pinned `source` URL, the `sha256` of the weights and their SPDX `licence`; the spec refuses to
build without them. All of the following are needed (ADR-0025 decision 3); `open-biped-ref-a`
meets them except where marked:

1. Every artefact the rollout needs is open or openly licensed for commercial use, read and
   recorded: code, weights, and the robot model including its collision meshes. Counsel
   confirms anything marked **[verify]**.
2. Trademark use is cleared, or the reference gets a neutral name.
3. A MuJoCo environment matching the policy's observation and action layout and control rate
   passes a CPU smoke test.
4. The adapter is an optional extra (for example `onnxruntime`) that the core never imports,
   and CI skips it when the extra is missing.
5. The weights are downloaded at runtime from the pinned URL and checked against the pinned
   sha256, failing closed on a mismatch (for `open-biped-ref-a` the URL is **[TBD]**). They
   are vendored only if the licence allows it, and then with attribution in
   `THIRD_PARTY_NOTICES.md`.
6. There is a `CHANGELOG` entry and an update to this page.

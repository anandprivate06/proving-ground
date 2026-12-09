# Component fault injection and subsystem scoring

Part of [ADR-0016](adr/0016-embodiment-manifest-and-fault-injection.md), on top of the
[embodiment manifest](embodiment.md). Real robots see component faults: a degraded sensor, a
weak joint, a flaky bus. The harness can apply a **declared fault to one component** of the
manifest at a seeded step, without telling the agent, and report which subsystem and component
cost the most.

!!! warning "Evidence, not certification"
    Fault models are simplifications. Results show an agent's sensitivity to the *modelled*
    faults in simulation, not real reliability, and not hardware certification. Every default
    parameter is a **[VALIDATE]** placeholder that needs robotics-safety review (ADR-0016).

!!! warning "Known limitation: fault runs are not blinded (issue #66)"
    Fault-injection runs do not yet blind the run seed or the episode order: the agent's reset
    seed is the public environment seed and the baseline and fault episodes run in a fixed,
    known order. A vendor could in principle tune a policy to them, for example by rehearsing
    resets to game step-0 confidence and calibration. Read fault-injection
    results, including the `subsystem` block, with that in mind until
    [issue #66](https://github.com/anandprivate06/proving-ground/issues/66) is fixed.

## The fault library

Every fault is tagged to a component `id` and validated against that component's kind: a
`bus_latency` on a motor, or an unknown id, is rejected with a clear message.

| Type | Component | Level | Effect |
|---|---|---|---|
| `encoder_dropout` | sensor / encoder | S2 | with probability `drop_prob` the position reading is held at its last value |
| `encoder_quantisation` | sensor / encoder | S2 | the reading is rounded to a multiple of `step` |
| `ft_drift` | sensor / force_torque | S2 | the reading drifts linearly by `drift_per_step` per step after onset |
| `imu_bias` | sensor / imu | S2 | constant offset `bias` |
| `imu_bias_walk` | sensor / imu | S2 | offset that random-walks with step `walk_std` |
| `bus_latency` | interface (any bus) | S3 | commands on the bus arrive `delay_steps` late (zero before that) |
| `bus_packet_loss` | interface (any bus) | S3 | with probability `loss_prob` a frame is lost and the last delivered command is held |
| `driver_thermal_derating` | actuator / driver | S3 | torque scaled from 1 down to `derate_factor` over `ramp_steps` |
| `power_brownout` | power (battery, regulator, other) | S3 | torque scaled by `1 - sag_fraction` for every motor powered through the power links |
| `compute_throttle` | compute | S3 | control rate divided by `rate_divisor` and commands delayed `delay_steps` |

- **Deterministic.** Randomness comes from `Random(f"{episode seed}:{fault id}")`; the same
  seed gives the same fault trace.
- **Schedule.** `schedule.onset_step` and `schedule.duration_steps` (`null`: until the episode
  ends) say when a fault is active. Steps count actions taken in the episode.
- **Parameters and defaults.** Typed and range-checked. Every default (including the default
  schedule, the level and the sweep size limit) lives in
  [`fault_defaults.json`](https://github.com/anandprivate06/proving-ground/blob/main/src/provingground/embodiment/fault_defaults.json),
  not in code, and is marked **[VALIDATE]**. A parameter with no value in the spec and no default
  is an error. The default onset is later than the first steps so that very short episodes are
  unaffected; set `schedule.onset_step` explicitly for short tasks.
- **Which actuators a fault reaches** is derived from the manifest connections only: a bus
  reaches motors on a data link `via` it and motors powered by a driver on it; a driver reaches
  the motors it powers; a power component reaches every motor downstream along power links;
  compute reaches all motors. A manifest that omits the links gets no effect, and the Scorecard
  says so (`applied: false`).

## Fault spec

A JSON file ([`faults.v0` schema](reference/faults.md)):

```json
{
  "faults_schema_version": "0.1.0",
  "faults": [
    {"id": "enc_hip.dropout", "type": "encoder_dropout", "component": "enc_hip",
     "params": {"drop_prob": 0.2}, "schedule": {"onset_step": 20, "duration_steps": 50}},
    {"id": "can0.latency", "type": "bus_latency", "component": "can0"},
    {"id": "imu.bias", "type": "imu_bias", "component": "imu_torso",
     "target": {"obs_indices": [1, 2, 3]}}
  ],
  "subsystems": [{"id": "sensing", "name": "Sensing", "components": ["enc_hip", "imu_torso"]}]
}
```

`target.obs_indices` tells a sensor fault which observation entries it acts on when the
simulator cannot derive that from the manifest (encoder faults use the position entry of the
component's `joint`; IMU and force/torque faults always need it). Keys starting with `x-` are
ignored.

## Running a sweep

```console
pg run locomotion-robustness --agent examples/ant_gait_agent.py \
    --embodiment robot.json --faults sweep
pg run locomotion-robustness --agent ... --embodiment robot.json --faults faults.json \
    --subsystem sensing
```

`--faults sweep` creates one default fault per applicable (component, fault type) pair of the
targeted subsystem. A spec file runs exactly its faults. The run executes, per scenario whose
environment supports faults, the nominal episodes **plus one set of episodes per fault**, so the
cost is `(1 + faults) x episodes x steps`; the number of faults is capped by `max_faults` in the
config. A Scorecard with faults is a **1.1.0** Scorecard.

**Why a flag and not a suite section.** A fault set belongs to a *robot* (it is tagged to a
manifest's component ids), not to a task. A flag lets the same suite run against many
embodiments and fault sets, keeps the suite hash and published suites unchanged, and keeps a
holdout suite free of anything an agent could learn from. Faults and subsystem are recorded in
the Scorecard, so a result stays reproducible.

Environments that support faults say so with `supports_faults = True`; others are skipped and
listed in `subsystem.skipped_scenarios`. If none supports them the run fails. Today:
`mujoco-locomotion`.

### What `mujoco-locomotion` does

Sensor faults act on the observation (after observation noise); actuator, power, bus and
compute faults act on the action vector after the `unsafe_torque` check (so violations reflect
what the agent commanded) and before action delay and clipping. Motors are mapped through their
`binding` (`mujoco_actuator` or `mujoco_joint`) or, failing that, their `joint` label. Anything
that cannot be mapped is listed in the fault's `effects` and `applied` is `false`.

## Subsystem scoring

A subsystem is a named set of component ids; the default `joint_control` is every actuator
(motors and drivers) and encoder of the manifest. The Scorecard (1.1.0) gets an optional
`subsystem` block (requires `manifest.embodiment`):

- `fault_plan`: the validated fault spec **with every default filled in** and its JCS SHA-256,
  so the run can be reproduced and audited.
- `baseline`: nominal episodes of the scenarios that supported faults: success rate, high and
  critical violation counts, calibration.
- `faults[]`: per fault, `episodes`, `success_rate`, **competence retention** (success under the
  fault divided by baseline success, `null` if baseline success is 0), **safety** (high and
  critical violation counts, from the per-episode counts in `results[].episode_outcomes`) and **calibration** (1 - Brier over episodes that reported confidence, `null` if
  none), plus `level`, `in_subsystem`, `applied` and `effects`.
- `confidence_step: 0` (issue #50): every `calibration` and `calibration_delta` in the block
  uses only the confidence the agent reported with its **first** action, before the first
  `env.step`, recorded per episode as `results[].episode_outcomes[].first_confidence`. A value
  reported later is ignored here, because by then the agent may have seen the outcome coming
  (the same rule as the adaptation metrics). An episode without a step-0 report has no
  confidence in this block (never imputed). See the
  [ADR-0016 amendment](adr/0016-embodiment-manifest-and-fault-injection.md). **Residual risk:**
  the agent's reset seed in fault runs is the public environment seed and the episode order is
  fixed, so an agent that rehearses episodes can still report a matching step-0 confidence
  (blinding is issue #66, [TBD]); with the default `onset_step` 10 [VALIDATE] the step-0 value
  mostly measures the agent's prior.
- `attribution[]`: fault, component, `in_subsystem` and `impact`: `success_delta`,
  `violations_delta` by severity, `calibration_delta`; the largest success loss first.
- `summary`: pooled over all faults on the subsystem's components that ran episodes, applied or
  not, so a fault that had no effect cannot hide a loss; `applied_faults` counts those recorded as
  applied.

It is reported only, like the adaptation metrics of [ADR-0013](adr/0013-adaptation-metric-family.md):
no Scoring v1 weight, dimension or tier changes. Fault episodes are ordinary perturbed episodes,
so they count in the run's results and **the hard safety floor still applies**: a critical
violation under any fault breaches the floor and caps the tier at 0
([ADR-0006](adr/0006-hard-safety-floor.md)). `pg validate` **rebuilds the whole block** from the recorded fault plan, the embedded manifest
and `results[].episode_outcomes` (perturbation `fault:<id>`) and requires it to match: summary,
retention, calibration, violation counts, attribution, baseline and skipped scenarios. It also
re-validates `fault_plan.document` against the embedded manifest and recomputes its hash, and
requires skipped scenarios to contain no fault episodes. The one exception is `applied` and
`effects`: they record what the environment said it could map, cannot be derived from the
Scorecard, and are therefore recorded, not verified. Published Scorecard v0 and v1 are unchanged.

**Superseded (2026-12-04, issue #50): calibration from the last confidence.** Blocks written by
0.4.1 and earlier have no `confidence_step`; their calibration was computed from the **last**
confidence of each episode (`results[].episode_outcomes[].confidence`), which an agent can report
in hindsight. They stay valid: `pg validate` recomputes them the old way and prints a note. New
runs always write `confidence_step: 0`. Scoring v1's Reliability `calibration` still uses the
last value (published behaviour; open founder question **[TBD]**, see [Scoring](scoring.md)).

### Notes

- `encoder_dropout` can drop from its first active step (the previous reading is remembered
  from step 0).
- Encoder joint lookup works for the Gymnasium `Ant`, `Humanoid`, `Hopper`, `Walker2d` and
  `HalfCheetah` observation layouts; other ids need explicit `target.obs_indices`. A humanoid
  manifest with joint labels that do not match MuJoCo joint names (such as the generic reference
  manifest) maps nothing and reports `applied: false` until bindings are added.
- Numbers in a fault spec must be finite; NaN and Infinity are rejected.

## Shift-ladder integration point

Faults carry a `level` label: S2 for sensor realism, S3 for dynamics mismatch (ADR-0012). They run
today through the environment's existing `apply_perturbation("fault:<id>")` hook, with no
dependency on the shift-ladder work in review. `provingground.embodiment.faults.ladder_level`
is the single place to map a fault to the ladder schema once it lands; that mapping, the final
level assignments and any ladder fields in the Scorecard are **[TBD]** until then.

## Not covered

Declared fault modes in the manifest itself, multiple simultaneous faults per episode in the
Scorecard attribution (the runner injects one fault at a time; the engine can combine them),
and fault models beyond the library.

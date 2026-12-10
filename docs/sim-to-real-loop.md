# Sim-to-real loop: gap analysis

Founder addendum of 5 Dec 2026, items 1 and 2: a **system-ID calibration score** (fit
actuator friction, delay and strength from real logs, report the sim-to-real fit error per
component and flag over-wide randomisation ranges) and a **re-certification report** (compare
Scorecards across policy versions after "physical trials, refine sim, retrain"). Item 3 (a
reference robot) is tracked separately.

This page records what the harness already has, what is missing, and where each missing piece
is decided. The decisions are [ADR-0023](adr/0023-system-id-calibration-score.md) and
[ADR-0024](adr/0024-scorecard-diff-recertification-report.md), both **Proposed**.

!!! warning "Evidence, not certification"
    A system-ID fit says how well a simple actuator model, and the simulator's nominal
    parameters, reproduce the logs you supplied. It does not say that the simulator is
    correct, that a policy is safe on the robot, or that a robot meets any standard. A
    re-certification report compares two pieces of evidence; it does not certify either
    policy. Every number and threshold here is a placeholder **[VALIDATE]** or a founder
    decision **[TBD]**.

## The loop

```
physical trials (S5 / pilot logs)
  -> pg sysid fit        (ADR-0023: fitted friction, delay, strength + fit error + range flags)
  -> refine the sim      (suite author narrows or moves randomisation ranges: a new suite version)
  -> retrain the policy  (outside Proving Ground)
  -> pg run old and new policy on the SAME (refined) suite and seed
  -> pg recert old.json new.json   (ADR-0024: retention, calibration, safety and tier deltas)
```

Proving Ground does not train policies and does not edit suites automatically: the fit is
evidence a person uses to change the suite.

**Update (5 Dec 2026):** item 2 is implemented as `pg recert`; see
[Re-certification report](recert.md).

**Update (5 Dec 2026):** item 1 is implemented as `pg sysid`; see
[System-ID calibration score](system-id.md).

## What exists today (v0.4.2)

Since v0.4.3, `pg sysid` ([System-ID calibration score](system-id.md)) and `pg recert` ([Re-certification report](recert.md)) close parts of these gaps.

| Piece | Where | Relevance |
|---|---|---|
| Embodiment manifest v0: components, limits, `binding` to simulator actuators, JCS hash | [Embodiment](embodiment.md), ADR-0016 | names the components a fit is reported per; nominal limits |
| Component fault injection (`driver_thermal_derating`, `bus_latency`, `compute_throttle`, ...) and the `subsystem` block | [Fault injection](fault-injection.md) | sensitivity to *modelled* strength loss and delay; no link to measured values |
| Shift ladder S0 to S5, `$sample: {uniform: [lo, hi]}` randomisation in suite v1.1, S5 through a hardware bridge | ADR-0012, [Scoring v1](scoring.md#domain-shift-ladder) | the randomisation ranges a fit should be compared against; S5 is where real logs come from |
| Adaptation block: retention per level, Brier, ECE, calibration drift, overconfidence, `sim_to_real_gap` (S4 vs S5 success) | ADR-0013 | the metrics a re-certification diff compares |
| Scoring v1: four dimensions, hard safety floor, tiers, recomputed by `pg validate` | ADR-0005, ADR-0006 | the dimension, floor and tier deltas |
| HardwareBridge over ROS 2 | [Hardware bridge](hardware-bridge.md), ADR-0020 | a source of command and measured joint data (no log format defined) |
| Real-to-sim scene import, mock reconstructor, scene hash | [Real-to-sim](real-to-sim.md), ADR-0017 | its roadmap item 5, "fidelity reporting [TBD]", is the gap item 1 starts to fill for actuators |
| Signing (`pg sign`, ES256/PS256 over RFC 8785 JCS), `pg verify`, pinned keyset | ADR-0011, `provingground.verify` | the scheme a new report artefact reuses |
| Hardened parsing of untrusted input (`loads_bounded`, size and depth caps, defusedxml, safe paths) | [Security model](security-model.md) | the pattern for parsing customer logs |

*Caveat on fault-injection results:* fault runs do not yet blind the run seed or episode
order, so a vendor could in principle tune a policy to them ([issue #66](https://github.com/anandprivate06/proving-ground/issues/66)).

## Gaps

| # | Gap | Decided in |
|---|---|---|
| G1 | No format for real actuator logs (command vs measured response, per joint, with units and timestamps) | ADR-0023 §1 |
| G2 | No parameter fitting: friction, delay and strength are only ever *set* (suite perturbations, fault parameters), never *measured* | ADR-0023 §2 |
| G3 | No fit-error metric per component, and no measure of how far the simulator's nominal parameters are from the fitted ones | ADR-0023 §3 |
| G4 | Nothing compares a suite's randomisation ranges with what the robot actually does; a range can be far wider than reality (a conservative, slower policy) or miss reality (a policy trained on the wrong distribution) | ADR-0023 §4 |
| G5 | No artefact to hold calibration evidence; the Scorecard is about an agent, not about a simulator | ADR-0023 §5 |
| G6 | No way to compare two Scorecards: a reviewer diffs JSON by hand and may compare runs on different suites, seeds or embodiments without noticing | ADR-0024 §1, §2 |
| G7 | No per-dimension, per-level delta report (retention, calibration, safety, hard floor, tier) across policy versions | ADR-0024 §3 |
| G8 | Mixed Scorecard versions (0.1.0, 1.0.0, 1.1.0) and missing blocks have no defined comparison semantics | ADR-0024 §4 |
| G9 | Signature status of compared cards is not surfaced in one place | ADR-0024 §5 |

## Out of scope (now)

- Training or fine-tuning policies; automatic suite edits from a fit.
- Fitting multi-body dynamics (link masses, inertias, contact) or sensor models; only a
  per-joint actuator model is fitted ([ADR-0023](adr/0023-system-id-calibration-score.md)).
- Statistical significance of Scorecard deltas: no intervals are reported yet (ADR-0013 says
  retention intervals are [TBD]), so the diff reports raw deltas with episode counts.
- Changing Scorecard 1.1.0, Scoring v1 weights, tiers or the hard floor.

## Open items for the founder

Listed in each ADR; the main ones:

- **[VALIDATE]** whether a first-order actuator model with dead time and Coulomb friction is
  adequate for the first pilot robots, and the confidence level, sampling-jitter tolerance and
  size limits.
- **[TBD]** the over-wide ratio (how many times wider than the real envelope a randomisation
  range may be before it is flagged); no value is proposed.
- **[TBD]** whether a suite should pin the hash of the system-ID report it was calibrated
  against (a later, additive suite or Scorecard change).
- **[TBD]** whether re-certification needs statistical tests before a delta is called a
  regression.

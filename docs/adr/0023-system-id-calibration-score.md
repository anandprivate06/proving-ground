# ADR-0023: System-ID calibration score: actuator logs, a first-order fit and a separate report

- Status: Proposed
- Date: 2026-12-05

## Context
The shift ladder ([ADR-0012](0012-domain-shift-ladder.md)) randomises friction, mass, actuator
lag and similar parameters in simulation, and S5 runs on real hardware through the
[HardwareBridge](0020-hardware-bridge-over-ros2.md). Nothing measures the real values. A suite
author picks randomisation ranges by judgement, and nobody can say whether the simulator's
nominal actuator is close to the real one or whether a range is much wider than reality (which
tends to make a policy conservative) or misses it (the policy trains on the wrong
distribution). The founder addendum of 5 Dec 2026 asks for a calibration score: fit friction,
delay and strength from real actuator logs, report the sim-to-real fit error per component and
flag over-wide randomisation ranges. See the [gap analysis](../sim-to-real-loop.md).

## Decision

### 1. Actuator log v0 (untrusted input)
One log holds, per joint, a time series of the **command** sent to the actuator and the
**measured** response, both in physical units.

- **JSON Lines** (preferred). The first line is a header object:
  `{"actuator_log_version": "0.1.0", "joints": [{"id": "hip_l", "component": "act_hip_l",
  "command_unit": "N*m", "measured_unit": "N*m"}]}`; `component` (optional) is an embodiment
  manifest component id ([ADR-0016](0016-embodiment-manifest-and-fault-injection.md)). Every
  other line is a sample: `{"t_s": 0.002, "joint": "hip_l", "command": 1.5, "measured": 1.2}`.
- **CSV**. A header row exactly `t_s,joint,command,measured,command_unit,measured_unit`; units
  must be constant per joint. No component mapping (use JSON Lines or the fit config for it).
- **Units.** `t_s` is seconds (the unit is in the key name, as in the embodiment manifest).
  `command_unit` and `measured_unit` come from the embodiment manifest's fixed unit list. The
  command and the response may differ in unit (for example a current command in `A` and a
  measured torque in `N*m`); the fitted strength then carries the unit
  `measured_unit / command_unit`.
- **Sampling.** Per joint, `t_s` strictly increasing and uniform within a relative jitter
  tolerance (a setting, below); samples of different joints may interleave. Gaps are rejected,
  not interpolated.
- **Strict.** Unknown keys are rejected except `x-` keys (ignored, as in the embodiment
  manifest); joint ids match `^[a-z0-9][a-z0-9_.-]{0,63}$`.

### 2. Fitting method
Per joint, a discrete-time **first-order actuator model with dead time and Coulomb friction**,
fitted by **ordinary least squares**, with the delay found by an exhaustive search over whole
samples:

```
y[k+1] = a * y[k] + b * u[k - d] - c * sgn(y[k]) + e[k]
```

`u` is the command, `y` the measured response, `d` the delay in samples, `e` the residual.
For each candidate `d` in `0 .. max_delay_steps` the model is linear in `(a, b, c)`, so the fit
is a closed-form 3 x 3 least-squares solve over a common sample window (the same rows for every
`d`, so residual sums are comparable). The `d` with the smallest residual sum of squares wins;
ties go to the smaller `d`. Reported physical parameters:

| Component of the fit | Formula | Unit |
|---|---|---|
| **strength** (static gain) | `K = b / (1 - a)` | `measured_unit / command_unit` |
| **friction** (Coulomb, at steady state) | `F = c / (1 - a)` | `measured_unit` |
| **delay** | `D = d * dt` | s |
| time constant | `tau = -dt / ln(a)` | s |

At steady state the model reads `measured = K * command - F * sgn(measured)`. A fit with `a`
outside `(0, 1)` is reported as non-physical and its derived parameters are `null`.

**Why this method.** It is the textbook ARX-with-dead-time identification (equation-error least
squares, as in Ljung, *System Identification*): linear in the parameters for a fixed delay, so
there is no optimiser, no starting point and no random restart; the delay search is exhaustive,
so the result is the global optimum on the grid; it is deterministic and needs only the
standard library (no NumPy, SciPy or ML dependency in the core package, which keeps the
`pip install` light and the audit surface small). It fits the three quantities the addendum
names and nothing more.

**Known limits** (stated in the report): no saturation, backlash, Stribeck or viscous friction
term (viscous losses are absorbed into `a`); equation-error least squares is biased when the
measurement itself is noisy; residuals are rarely white, so the intervals below are optimistic.
The free-run error in section 3 exposes model mismatch that the one-step error hides. Whether
this model is adequate for the first pilot robots is **[VALIDATE]**.

**Confidence intervals.** `sigma^2 = SSE / (n - 3)`, `Cov(a, b, c) = sigma^2 (X^T X)^-1`, Wald
intervals at `z = Phi^-1((1 + level) / 2)`; intervals of `K`, `F` and `tau` by the delta method.
The delay interval is the profile-likelihood set `{d : n * ln(SSE_d / SSE_min) <= z^2}`
(chi-square with one degree of freedom), reported as `[min, max] * dt`. A joint with
`n <= 4` usable rows, or a singular normal matrix (checked against machine precision, not a
tuned tolerance), gets no fit and says why.

### 3. Fit error per component
For each joint (and its embodiment component when mapped):

- `one_step_rmse` and `one_step_nrmse` (RMSE divided by the standard deviation of the measured
  series): how well the fitted model predicts one sample ahead.
- `free_run_rmse` and `free_run_nrmse`: the fitted model simulated from the first measured
  value with the logged commands only.
- **Sim-to-real fit error**, when the fit config gives the simulator's nominal parameters for
  the joint (`strength`, `friction`, `delay_s`, `time_constant_s`): `sim_free_run_rmse` and
  `sim_free_run_nrmse` (the same free run with the nominal parameters) and, per parameter,
  `fitted - nominal`, `fitted / nominal` and whether the nominal value lies inside the fitted
  interval. Without nominal parameters these fields are `null` with a reason, never estimated.

No combined score, weight or grade is defined: like the adaptation `grade`
([ADR-0013](0013-adaptation-metric-family.md)), bands are **[TBD]** and the summary only names
the worst component per metric and counts the flags.

### 4. Over-wide randomisation flag
The fit config lists randomisation ranges: `{id, parameter (strength | friction | delay |
time_constant), components (default: all), range: [lo, hi], scale: "relative" | "absolute"}`.
A `relative` range multiplies the simulator's nominal value (like a suite's `friction_scale`),
so it needs the nominal parameter. A range may instead be read from a suite v1.1 file
(`suite_ref: {level, perturbation, param}` pointing at a `$sample: {uniform: [lo, hi]}` or a
fixed value).

The **real envelope** `E = [min lower bound, max upper bound]` of the fitted intervals over the
listed components. Rule:

| Status | Condition |
|---|---|
| `disjoint` | the range and `E` do not overlap: the simulator never sees the measured value |
| `does_not_cover` | they overlap but the range does not contain `E` |
| `over_wide` | the range contains `E` and `(hi - lo) / (E_hi - E_lo)` exceeds `over_wide_ratio` |
| `ok` | the range contains `E` and the ratio is at most `over_wide_ratio` |
| `contains` | the range contains `E` but `over_wide_ratio` is not configured, so no width judgement is made |
| `unavailable` | no fitted interval for the listed components, or a `relative` range without nominal values |

The report also gives both margins (`E_lo - lo`, `hi - E_hi`) so the author sees which side to
narrow. **No `over_wide_ratio` is proposed; it is a founder decision [TBD].** A range may be
wide on purpose (unit-to-unit spread across robots that one log does not show), so the flag is
advice for the suite author, not a failure.

### 5. Where results live: a separate, hashed and optionally signed report
A **system-ID report** (`sysid_report_version` `0.1.0`, JSON Schema
`schema/sysid-report.v0.schema.json`, generated reference docs) holds the inputs' SHA-256
(logs, fit config, optional embodiment manifest), the model name and equation, the settings
used, per-joint fits and errors, the range flags and a `digest`: SHA-256 of the RFC 8785
canonical form of the report without `digest` and `signature`. A report may carry a
`signature` in the same scheme as a Scorecard (ES256/PS256 over the JCS form without
`signature`), so the existing `verify_scorecard` primitive checks it. Reports are
**self-assessed**; VEXLARI-issued reports are **[TBD]**. The same inputs and settings give a
byte-identical report (no wall-clock time unless asked for).

**Scorecard 1.1.0 is not touched.** Reasons: the report describes a simulator and a robot, not
an agent; it is produced at a different time, often by a different person, and one report
serves many runs; and adding properties to Scorecard 1.1.0 has broken older validators twice
(`additionalProperties: false`, see the 0.4.1 and 0.4.2 notes). A later, additive link (a suite
or Scorecard field that pins the report digest it was calibrated against) is **[TBD]**.

### 6. Security
Logs and fit configs are untrusted. The reader caps the file size before reading, caps line
length, sample count and joint count, parses JSON strictly (no `NaN` or `Infinity`, no
duplicate keys, bounded nesting via `loads_bounded`), parses CSV with the standard `csv`
module and a field-size cap, and never uses `pickle`, `numpy.load`, `eval` or YAML for logs. No
network access, no telemetry. Error messages quote at most a short, truncated excerpt. The
report holds no log samples, only hashes, ids that match the joint-id pattern, units from the
fixed list and computed numbers. The caps are engineering limits **[VALIDATE]**.

### 7. Settings
Every setting the fit uses (confidence level, maximum delay, jitter tolerance) lives in a
defaults file shipped with the package and marked **[VALIDATE]**, like
`fault_defaults.json`, and may be overridden in the fit config; the values used are copied into
the report. `over_wide_ratio` has no default.

## Alternatives considered
- **Nonlinear least squares / maximum likelihood on a continuous-time model** (SciPy): better
  for noisy measurements, but adds a heavy dependency, starting points and non-determinism
  across BLAS builds. A later optional extra if pilots need it.
- **Subspace or black-box models** (N4SID, neural): no direct friction, delay and strength
  numbers, which is what the suite ranges are written in.
- **Bayesian / simulation-based inference over the full simulator** (domain-randomisation
  calibration): the right long-term tool, far beyond a first slice, and needs GPU time.
- **Extend Scorecard 1.1.0 with a `sysid` block**: rejected for the reasons in section 5.

## Consequences
- Suite authors get evidence for their randomisation ranges and the simulator's nominal
  actuator; customers get a reproducible, hashed artefact for a pilot file.
- The fit is only as good as the logs: excitation that is too small or too slow makes
  intervals wide and the flag `unavailable` or `contains`; the report says so.
- New CLI (`pg sysid ...`) and schema to maintain; no change to Scorecards, Scoring v1, tiers or
  the hard safety floor.

## Founder items
- **[VALIDATE]** model adequacy (first-order, dead time, Coulomb) for the pilot robots;
  confidence level; maximum delay; jitter tolerance; size caps; the unit list.
- **[TBD]** `over_wide_ratio`; grade bands (if any); pooling logs across several robots of one
  model; VEXLARI-signed reports; pinning a report digest in a suite or Scorecard.
- **[VALIDATE]** a first check on real logs from a partner pilot before any claim beyond the
  synthetic demo.

## Implementation status (5 Dec 2026, additive; the decision above is unchanged)
Implemented as `provingground.sysid` and `pg sysid synth|fit|verify|sign`, with the schemas
`schema/sysid-report.v0.schema.json`, `schema/sysid-config.v0.schema.json` and
`schema/sysid-synthetic.v0.schema.json` and the [System-ID calibration score](../system-id.md)
page. As decided: standard library only, a separate report, Scorecards untouched,
`over_wide_ratio` without a default. Details the ADR left open: the joint id pattern allows a
leading digit (component ids keep the manifest's pattern); several logs are pooled into one
envelope per range; `suite_ref` values are used as given; signing reuses the `pg sign` key rules
through a new `provingground.verify.sign_json_document`. Validated only on synthetic logs; no
real-robot validation is claimed **[VALIDATE]**.

## Amendment (5 Dec 2026): review of #72 (additive; the text above is kept)
- **§2 intervals.** Wald intervals use the Student t quantile on `n - 3` degrees of freedom
  instead of `z`; delta-method and profile-likelihood intervals are asymptotic. The delay
  interval is quantised to whole samples, so the report widens it by half a sample on each side
  (`delay.ci`) and keeps the grid set as `delay.grid_ci`.
- **§2 friction.** `sgn(y)` means Coulomb friction only for velocity- or torque-like responses,
  not for positions (`rad`, `deg`, `m`, `mm`; the report notes it). Friction is reported only
  when the response is positive and negative in at least `MIN_ROWS` (5) rows each, otherwise the
  constant `sgn(y)` column absorbs any offset; a negative `c` is flagged non-physical. The
  "a outside (0, 1)" rule is unchanged.
- **§4 zero-width envelope.** An envelope of zero width gives no width judgement: the status is
  `contains`, whatever `over_wide_ratio` is.
- **§6 limits.** Besides the caps listed, at most 50,000,000 rows x candidate delays per joint and
  200,000,000 per report **[VALIDATE]**; a joint over a cap (superseded; see the re-review section: the per-report cap
  refuses the whole report), or with a numerical overflow, is reported without a fit
  and the rest of the report still builds.

### Re-review of #72 (5 Dec 2026, additive; the amendment above is kept)
- **§6 limits, precisely.** The two caps act differently. The 200,000,000 per-report cap is
  checked before any fit: the whole report is refused with `SysidReportError` (split the logs or
  lower `max_delay_s`). The 50,000,000 per-joint cap only affects that joint: it is reported
  without a fit, with the reason, and the other joints still fit. A numerical overflow in the
  sums (for example commands near 1e200) is reported as "numerical overflow", not as singular
  regressors.
- **Negative friction, a change from the rule above.** Before the review, `physical: false`
  meant `a` outside `(0, 1)` and every derived parameter `null`. Now a stable fit with `c < 0`
  is also `physical: false`, but only friction is `null`: strength and time constant are still
  reported and still feed the randomisation range flags. A reader must not take
  `physical: false` to mean "no parameters".

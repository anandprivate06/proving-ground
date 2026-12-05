# System-ID calibration score

Item 1 of the [sim-to-real loop](sim-to-real-loop.md), designed in
[ADR-0023](adr/0023-system-id-calibration-score.md) (Proposed). From real actuator logs
(command against measured response, per joint) `pg sysid fit` fits **friction, delay and
strength** for each joint, reports the **sim-to-real fit error per component** and flags
randomisation ranges that are **over-wide** or that **miss** the measured values. The result is
a separate, hashed and optionally signed **system-ID report**; Scorecards are not changed.

!!! warning "Evidence, not certification"
    A fit says how well a first-order actuator model with dead time and Coulomb friction, and
    the simulator's nominal parameters, reproduce the logs you supplied. It does not show that
    the simulator is correct, that a policy is safe on the robot, or that a robot meets any
    standard. Every default setting and limit is **[VALIDATE]**; the over-wide ratio is a
    founder decision **[TBD]** and has no default. The demo below uses a **synthetic** log, not a
    real robot: its numbers are illustrative.

## Demo (synthetic log with a known ground truth)

```console
$ pg sysid synth examples/sysid/synthetic-spec.json --out /tmp/leg.jsonl --truth /tmp/truth.json
$ pg sysid fit /tmp/leg.jsonl --config examples/sysid/fit-config.json \
    --embodiment examples/embodiment/humanoid_joint_control.v0.json --out /tmp/sysid-report.json
system-ID report (3/3 joints fitted; digest ...); evidence, not certification [VALIDATE]
  0:l_ankle_pitch: strength 0.119894806 [0.119664307, 0.120125306], friction 0.0996625023 [...], delay 0.002 s [0.001, 0.003]; free-run NRMSE 0.00816062099; sim free-run NRMSE 0.381302947
  0:l_hip_pitch: strength 0.901228829 [0.898868815, 0.903588843], friction 0.404157938 [...], delay 0.006 s [0.005, 0.007]; free-run NRMSE 0.0114423308; sim free-run NRMSE 0.644793852
  0:l_knee: strength 0.796406743 [...], friction 0.596174953 [...], delay 0.004 s [0.003, 0.005]; free-run NRMSE 0.0202098476; sim free-run NRMSE 1.05480413
  range strength_scale (strength, relative): contains
  range actuator_delay (delay, absolute): does_not_cover
  range joint_friction (friction, absolute): contains
$ pg sysid verify /tmp/sysid-report.json
/tmp/sysid-report.json: digest valid; unsigned (self-assessed)
```

The ground truth in `examples/sysid/synthetic-spec.json` is strength 0.9 / 0.8 / 0.12, friction
0.4 / 0.6 / 0.1 and delay 6 / 4 / 2 ms; the fit recovers it (the tests check that every true
value lies inside its interval and within a few per cent). The demo config's nominal
simulator actuator is instantaneous with strength 1.0, so its free run reproduces the log far
worse than the fitted model (the *sim-to-real fit error*), and the 0 to 2 ms delay range
`does_not_cover` the measured 2 to 6 ms. The same inputs always give a byte-identical report.
*(Output updated after the #72 review: Wald intervals now use the Student t quantile, and delay
intervals are widened by half a sample on each side; the earlier output showed z-based
intervals and grid-only delay intervals such as `[0.002, 0.002]`.)*
CI runs this demo.

## Actuator log v0

**JSON Lines** (preferred). The first line is a header; every other line is one sample.

```json
{"actuator_log_version": "0.1.0", "joints": [{"id": "l_knee", "component": "act_l_knee", "command_unit": "N*m", "measured_unit": "N*m"}]}
{"t_s": 0.000, "joint": "l_knee", "command": 1.5, "measured": 0.0}
{"t_s": 0.002, "joint": "l_knee", "command": 1.5, "measured": 0.11}
```

**CSV**: header row exactly `t_s,joint,command,measured,command_unit,measured_unit`, units
constant per joint, no component mapping.

- `t_s` in seconds, strictly increasing per joint, uniform within `max_jitter_fraction` of the
  median period (gaps are rejected for that joint, never interpolated). Joints may interleave.
- Units come from the embodiment manifest's fixed list (`N*m`, `A`, `rad/s`, ...). Command and
  response may differ (a current command and a measured torque); strength then has the unit
  `measured_unit/command_unit`.
- Joint ids match `^[a-z0-9][a-z0-9_.-]{0,63}$`; `component` (optional) is an embodiment
  component id; with `--embodiment` every named component must exist and be an actuator.
- Unknown keys are rejected; `x-` keys are ignored.

## The fit

Per joint: `y[k+1] = a*y[k] + b*u[k-d] - c*sgn(y[k]) + e[k]` (`u` command, `y` measured, `d`
delay in samples), ordinary least squares for every `d` from 0 to `max_delay_s` over one common
window, smallest residual wins (ties: the smaller delay). Standard library only; no optimiser,
no random start. Reported:

| Parameter | Formula | Interval |
|---|---|---|
| strength | `b / (1 - a)` | Wald, delta method |
| friction (Coulomb) | `c / (1 - a)`, in the measured unit | Wald, delta method |
| delay | `d * dt` | profile likelihood over the searched delays (chi-square, 1 dof) |
| time constant | `-dt / ln(a)` | Wald, delta method |

A fit with `a` outside `(0, 1)` is reported as non-physical with `null` derived parameters; a
joint with too few rows or regressors that do not vary has no fit and says why. Limits (also in
every report): no saturation, backlash, Stribeck or viscous term; equation-error least squares
is biased under measurement noise; intervals assume white residuals and are optimistic
otherwise; delays are whole samples. Whether this model suits a given robot is **[VALIDATE]**.

**Additions from the #72 review (5 Dec 2026).** The table above still applies, with these
refinements:

- **Wald intervals use the Student t quantile on `n - 3` degrees of freedom**; the
  delta-method intervals (strength, friction, time constant) and the delay's profile-likelihood
  interval are asymptotic.
- **The delay interval is quantised to whole samples.** `delay.grid_ci` is the
  profile-likelihood set on the grid; `delay.ci` widens it by `dt/2` on each side (floored at 0),
  because a true delay between two samples is fitted to one of them. Range flags use `ci`.
- **Friction needs sign changes.** `sgn(y)` separates Coulomb friction from an offset only when
  the response is positive in at least 5 rows and negative in at least 5 rows (an engineering
  rule **[VALIDATE]**). Otherwise friction is `null` and `fit.notes` says why; strength and
  time constant are still reported.
- **Negative friction** (`c < 0`) is non-physical: `physical` is `false`, friction is `null`,
  strength and time constant are still reported, and the reason is given.
- **Units.** `sgn(y)` is Coulomb friction only for velocity- or torque-like responses. For a
  position response (`rad`, `deg`, `m`, `mm`) the report adds a note: read friction as a model
  term, not as joint friction.
- One joint that cannot be fitted (for example a sample period so small that the delay search
  overflows) is reported without a fit; the other joints still fit.

**Re-review of #72 (5 Dec 2026).** Two points made explicit:

- **The two compute caps act differently.** Over 200,000,000 rows x candidate delays for the
  whole report, `pg sysid fit` refuses the report before fitting anything (`SysidReportError`:
  split the logs or lower `max_delay_s`). Over 50,000,000 for one joint, only that joint is
  reported without a fit (with the reason); the other joints still fit. Sums that overflow (for
  example commands near 1e200) give the reason "numerical overflow", not "singular regressors".
- **`physical: false` does not always mean "no parameters".** This changes the earlier rule
  (non-physical meant every derived parameter `null`, which still holds for `a` outside
  `(0, 1)`): with negative friction (`c < 0`) the fit is `physical: false` and friction is
  `null`, but strength and time constant are still reported and still feed the range flags.
  The CLI summary prints friction as `null (see notes)` when it is not reported.

## Fit error per component

- `errors`: one-step and free-run RMSE and NRMSE (RMSE over the population standard deviation
  of the measured window) of the **fitted** model.
- `sim`: with nominal simulator parameters in the config (`sim.default` and per-joint
  `sim.joints`; keys `strength`, `friction`, `delay_s`, `time_constant_s`), the free-run error
  of the **simulator's** actuator against the log (the sim-to-real fit error) and, per
  parameter, `fitted - nominal`, `fitted / nominal` and whether the nominal value is inside the
  fitted interval. Missing values are `null` with a reason, never estimated.
- `summary`: joints fitted, the worst free-run NRMSE (fitted and simulator), the count of each
  range status. `grade` is `null`: no grade bands are defined **[TBD]**.

## Randomisation ranges and the over-wide flag

The config lists ranges as `{id, parameter, scale, joints?, range | suite_ref}`. `relative`
ranges multiply the nominal value (the fitted intervals are divided by it); `absolute` ranges
use the parameter's unit. `suite_ref: {level, perturbation, param}` reads the range from a
suite v1.1 given with `--suite` (a `$sample: {uniform: [lo, hi]}` or a fixed number); whether a
suite parameter means the same physical quantity is your judgement (for example, the built-in
suites' `friction_scale` scales MuJoCo contact friction, not joint friction).

The real envelope `E` is the hull of the fitted intervals of the listed joints (pooled across
logs, so several robots of one model can be combined). Status:

| Status | Meaning |
|---|---|
| `disjoint` | range and `E` do not overlap |
| `does_not_cover` | they overlap, but part of `E` is outside the range |
| `over_wide` | the range contains `E` and is more than `over_wide_ratio` times as wide |
| `ok` | the range contains `E` and is not over-wide |
| `contains` | the range contains `E`; `over_wide_ratio` is not configured, so no width judgement |
| `unavailable` | no fitted interval, or a `relative` range without a positive nominal value |

`margin_low` and `margin_high` show which side to narrow. A wide range can be deliberate
(unit-to-unit spread one log does not show): the flag is advice, not a failure, and `pg sysid
fit` exits 0 whatever the statuses.

## Report, digest and signature

Schema: [`schema/sysid-report.v0.schema.json`](reference/sysid-report.md); config:
[`schema/sysid-config.v0.schema.json`](reference/sysid-config.md); synthetic spec:
[`schema/sysid-synthetic.v0.schema.json`](reference/sysid-synthetic.md). The report holds the
SHA-256 of every input (logs, config file, embodiment manifest, suite file), the settings used
and where each came from, and `digest` (SHA-256 of the RFC 8785 form without `digest` and
`signature`). No log samples are copied into it.

```console
pg sysid sign /tmp/sysid-report.json --key my-key.pem --key-id my-lab-1 --verify-url https://example.com/my-key.pem
pg sysid verify /tmp/sysid-report.signed.json --public-key my-pub.pem
```

Signing uses the Scorecard scheme and key rules of `pg sign` (P-256 or RSA of at least 2048
bits; no VEXLARI-like key ids; never a pinned key) and stays **self-assessed**. `verify` refuses
a signed report without `--public-key` rather than skipping the check.

## Settings

Defaults live in `src/provingground/sysid/sysid_defaults.json` (**[VALIDATE]**):
`confidence_level`, `max_delay_s`, `max_jitter_fraction`. Override them in the config's
`settings`; `over_wide_ratio` has no default (**[TBD]**).

## Security

Logs, configs, specs and reports are untrusted. Caps before parsing (log 64 MiB, line 4 KiB,
2,000,000 samples, 64 joints, delays of 0 to 1,000 samples searched per joint (so at most 1,001 candidate delays), at most 50,000,000 rows x candidate delays per joint and 200,000,000 per report, config 256 KiB, report 16 MiB; engineering limits
**[VALIDATE]**); strict JSON (no `NaN`/`Infinity`, no duplicate members, bounded nesting,
overflowing numbers rejected); CSV through the `csv` module with a field-size cap; only
`.jsonl`, `.ndjson` and `.csv` are read, nothing is unpickled, evaluated or fetched; no network.
Error messages quote at most a short excerpt.

## Python API

`provingground.sysid`: `read_actuator_log`, `parse_actuator_log`, `read_config`,
`parse_config`, `fit_joint`, `build_report`, `verify_report`, `sign_report`, `report_digest`,
`SuiteRanges`, `generate` and `render` (synthetic logs).

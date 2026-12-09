# ADR-0024: Scorecard diff and re-certification report

- Status: Proposed
- Date: 2026-12-05

## Context
The sim-to-real loop is "physical trials, refine sim, retrain" ([gap
analysis](../sim-to-real-loop.md)). After each turn a customer needs to see what changed
between two policy versions: retention per shift level, calibration, safety (including the
hard floor) and tier. Today that means diffing two Scorecard JSON files by hand, with nothing
stopping a comparison of runs on different suites, seeds or embodiments, and three Scorecard
versions (0.1.0, 1.0.0, 1.1.0) with optional blocks. The word "re-certification" is the
founder's; what the tool produces is evidence about two runs, **not a certification** of
either policy.

## Decision

### 1. Command and inputs
`pg recert OLD NEW [--public-key-old PEM] [--public-key-new PEM] [--json OUT] [--md OUT]
[--html OUT]` and a library function `compare_scorecards(old, new, ...)`. Both inputs are read
with the existing hardened loader (size, depth and finite-number caps) and must pass `pg
validate` (schema, Scoring v1 recomputation, adaptation and subsystem recomputation); an
invalid card is an error, not a diff.

### 2. Comparability
Two cards are **comparable** only if they evaluated the same thing the same way. Blocking
differences (any one makes the report say `comparable: false` and lists every reason):

| Check | Field |
|---|---|
| same suite | `suite.name`, `suite.version`, `manifest.suite_hash` |
| same seed policy | `manifest.seed`; shift-ladder level list; per-scenario `episodes` |
| same embodiment | `manifest.embodiment.sha256` (or both absent) |
| same scene | `manifest.scene.scene_hash` (or both absent) |
| same faults | `subsystem.fault_plan.sha256` and subsystem id (or both absent) |
| same scoring rules | the JCS hash of `scoring.config`; `manifest.shift_ladder.adaptation_config_sha256` |
| same S5 opt-in | `manifest.shift_ladder.hardware_opt_in` |
| same gate policy | the JCS hash of `manifest.gate` (or both absent) |

Warnings (reported, not blocking): different `harness_version`, `schema_version`, backend,
Python or platform; a `nonce_source` of `supplied`; a calibration block written before issue
#50 (no `confidence_step`); an assessment label other than self-assessed on one side only.

An incomparable pair still gets its deltas (so the reader sees what moved), but the JSON,
Markdown and HTML say at the top that it is **not a like-for-like comparison**, and the command
exits with a distinct status. In the loop, the refined sim is a **new suite version**, so the
recommended protocol is to run the old and the new policy on the same, refined suite with the
same seed and compare those two cards.

### 3. Deltas
For every metric: `old`, `new`, `delta` (`new - old`, `null` when either side is missing or
unavailable), `status` (`both`, `only_old`, `only_new`, `neither`) and `direction` (`better`,
`worse`, `same`, or `n/a` where better is not defined, such as `confidence_gap` or
`calibration_drift`, which are compared by absolute value only where stated). Groups:

- **Scoring v1**: overall, each dimension score and each sub-metric value (including the
  Reliability `calibration`).
- **Safety**: violations by severity and by rule per scenario; **hard floor** status change
  (`newly_breached`, `cleared`, `unchanged`) and the floor violations that appeared or
  disappeared. A new floor breach is always listed first.
- **Tier**: `tier_claim`, `tier_computed`, `tier_status`, `verdict`, the adaptation
  `capped_tier`, and the v0 `summary.verdict`.
- **Retention and adaptation**: per level (overall and per scenario) success rate, retention,
  Brier, ECE, calibration drift, overconfidence rate, confidence gap, escalation rates,
  prediction error, the level's floor status; `retention_auc`, `sim_to_real_gap`.
- **Subsystem** (fault runs): baseline and per-fault success, retention, calibration and
  violations.
- **v0 cards**: per-scenario success rate and violations, `summary` fields only.

**No threshold decides that a delta matters.** No intervals are reported yet (retention
intervals are [TBD] in ADR-0013), so the report shows episode counts next to every rate and
says that small deltas may be noise. A significance rule is **[TBD]**.

### 4. Mixed versions and missing blocks
A metric present on one side only is reported with `status: only_old` or `only_new` and no
delta; a v0 card has no Scoring v1, so dimension deltas are `neither` or one-sided. Comparing a
0.1.0 card with a 1.x card is allowed (with a warning) because the v0 fields keep their meaning
in v1 ([ADR-0007](0007-scorecard-v1-additive.md)). Unknown future blocks are listed by name,
not compared.

### 5. Signatures
Each side reports its assessment label (`pg verify` semantics): VEXLARI-verified only if the
signature checks against the pinned keyset; with `--public-key-*` a self-signature is checked
and reported as valid (still self-assessed); a signed card without a key is reported as
"signature present, not checked"; a signature that fails is an error.

### 6. Output
A **re-certification report** (`recert_report_version` `0.1.0`, JSON Schema
`schema/recert-report.v0.schema.json` with generated reference docs) holding both cards'
identities (Scorecard id, schema version, JCS digest of each card, assessment label), the
comparability verdict with reasons and warnings, the delta groups and a `digest` (SHA-256 of
the JCS form without `digest`), deterministic for the same inputs. Markdown and a
self-contained HTML page (no scripts, no external resources, every string escaped) render the
same data with the "evidence, not certification" notice and the comparability banner first.

## Alternatives considered
- **A generic JSON diff**: no comparability rule, no direction, no floor or tier semantics.
- **A Scorecard block that points at the previous card**: changes Scorecard 1.1.0 and makes a
  card depend on another; rejected.
- **Refuse incomparable pairs outright**: hides useful information; the banner and the exit
  status are clearer.

## Consequences
- One command answers "what changed between policy v1 and v2" without hand-diffing.
- Customers may still over-read a positive delta; the report repeats that it is evidence, not
  certification, and that deltas carry no significance test.
- Links from a re-certification report to the system-ID reports of [ADR-0023](0023-system-id-calibration-score.md)
  (which calibration each suite version used) are a later, additive step **[TBD]**.

## Founder items
- **[TBD]** a significance rule or minimum episode count before a delta is called a regression.
- **[TBD]** whether "re-certification" stays the product word, given that the output is
  evidence, not certification.
- **[TBD]** whether the hosted service should issue signed re-certification reports.

## Implementation status (5 Dec 2026, additive; the decision above is unchanged)
Implemented as `provingground.recert` and `pg recert` (exit 0 comparable, 3 not comparable, 1
invalid input), with `schema/recert-report.v0.schema.json` and the
[Re-certification report](../recert.md) page. Details the ADR left open: the floor block also
lists shift levels still breached and the per-level floor status; level transitions are only
reported when both cards have an adaptation block; `--json`, `--md` and `--html` choose the
outputs (Markdown on stdout otherwise); reports are unsigned in v0.1.0 (digest only). The ADR
says `pg recert OLD NEW [--public-key-old PEM] [--public-key-new PEM] [--json OUT] [--md OUT]
[--html OUT]`; `--created-at` was added. Links to system-ID reports remain [TBD] (superseded: the system-ID side is now in
[System-ID calibration score](../system-id.md); a recert report does not link a system-ID
report itself).

## Amendment (5 Dec 2026): review of #73
Additive; the decision above is unchanged. Markdown output escapes untrusted strings; a custom keyset validates and labels VEXLARI-verified cards; the floor block adds `increased`, `decreased` and `scenario_levels`, and the headline covers a breach on one side when the other card has no floor block; environment, container image, hardware and judge differences are warnings; the banner names skipped checks. See [Re-certification report](../recert.md).

## Amendment (9 Dec 2026): fault runs are not blinded (issue #66)
Additive; the decision above is unchanged. The **Subsystem** (fault runs) section of a recert
report inherits a known limitation: fault-injection runs do not yet blind the run seed or the
episode order, so an agent could in principle rehearse them, for example to game its step-0
confidence and calibration. Read subsystem deltas with that in mind until
[issue #66](https://github.com/anandprivate06/proving-ground/issues/66) is fixed (also recorded
in ADR-0016).

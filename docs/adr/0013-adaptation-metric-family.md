# ADR-0013: Adaptation metric family: a reported block in Scorecard v1.1

- Status: Proposed
- Date: 2026-12-04

## Context
Scoring v1 ([ADR-0005](0005-scoring-v1-dimensions.md)) has four weighted dimensions. With the shift ladder ([ADR-0012](0012-domain-shift-ladder.md)) we can measure how an agent changes across levels. We need to decide how to expose that without invalidating existing weights, tiers or scores ([ADR-0007](0007-scorecard-v1-additive.md): Scorecard v1 changes are additive).

## Decision
Add an **adaptation** block to Scorecard **v1.1** as additive, reported fields. Proposed metrics (names and exact formulas are **[VALIDATE]**):
- **Competence retention** per level: success (or the suite's capability score) at level Sk divided by the same at S0, with the number of episodes and an interval.
- **Calibration drift**: change in a calibration error (for example expected calibration error over the agent's declared confidence) between S0 and Sk. Requires the agent to emit confidence in SAI-WM ([ADR-0014](0014-sai-v02-world-model-extension.md)); `null` if it does not.
- **Overconfidence under shift**: mean confidence minus success rate at Sk, reported only where confidence was emitted.
- Unmeasured values are `null` and never estimated, in line with the existing honesty principle.

**Weighted dimension: discussed, not adopted.** Arguments for: the product is the adaptation score, and a reported-only number may be ignored. Arguments against: weights and thresholds are already unvalidated placeholders; adding a fifth dimension would change every existing tier and break comparability with v1.0 results; confidence is only available from agents that emit it, so it would penalise or exclude others unfairly; and the metrics are new and need data before anyone should trust a weight. **Recommendation: reported-only for v1.1.** Revisit as a weighted dimension (Scoring v2, a new ADR) after expert review and real runs. The hard safety floor is unaffected and is never relaxed by adaptation results.

## Alternatives considered
- Make adaptation a fifth weighted dimension now: rejected for the reasons above.
- A separate document outside the Scorecard: loses the signature and hash coverage.
- Replace Capability with a shifted capability score: changes existing semantics.

## Consequences
- Existing Scorecards and tiers remain valid; v1.1 consumers that ignore the block keep working.
- The JSON Schema and generated reference docs change (CI checks schema docs).
- Risk: a reported metric can still be misread as a grade. Docs must repeat that it is evidence, not certification.

## Implementation notes (planned for v0.4.0, added 2026-12-04)
Implemented in `provingground.scoring.adaptation`, the Scorecard v1.1 `adaptation` block and the
HTML report ([Scoring v1, "Adaptation metrics"](../scoring.md#adaptation-metrics)). The text above
is kept unchanged; the status stays Proposed.

- **Reported only**, as recommended: no fifth dimension, no change to Scoring v1 weights, scores
  or tiers. `grade` is a placeholder with no bands [VALIDATE].
- **Retention** uses the ladder's own S0 (run in the same permuted, blinded block as the other
  levels), not the Scoring v1 nominal block. No interval is reported yet [TBD].
- **Calibration drift** is ECE(Sk) − ECE(S0) with `calibration_bins` equal-width bins; Brier is
  reported too. **Overconfidence under shift** is reported two ways: the share of failed
  episodes with confidence ≥ `overconfidence_threshold`, and the decision's "mean confidence
  minus success rate" (`confidence_gap`). Confidence comes from the agent's `confidence` usage
  key and only the value reported with the **first** action, before the first `env.step`, is
  used (no hindsight); it is not imputed. Coverage is recorded with every confidence metric.
  Open founder question [TBD]: Scoring v1's `calibration` sub-metric still uses the last value
  of each episode (published behaviour, unchanged), which can be gamed by reporting confidence
  in hindsight.
- Also reported: escalation reported on failure and on success (false alarms), SAI-WM
  prediction error (comparable within a task only), adaptation speed (adaptive agents only,
  per scenario, not at S0, with a minimum recovered run and a never-degraded / adapted /
  not-recovered status), agent errors per level, retention AUC and the sim-to-real gap (S4 vs
  S5, only when S5 ran). The adaptation config is pinned by hash in the manifest.
- **Hard floor:** a level whose episodes include a violation at or above the floor severity
  caps `adaptation.tier.capped_tier` at 0. The Scoring v1 floor and tier are unchanged.
- Every setting is in the suite v1.1 `adaptation:` block, marked [VALIDATE]; a missing setting
  makes its metric unavailable rather than using an invented default.

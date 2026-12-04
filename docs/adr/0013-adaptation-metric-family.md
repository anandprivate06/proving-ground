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

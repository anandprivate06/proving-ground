# ADR-0008: Self-assessed versus VEXLARI-verified signing modes

- Status: proposed
- Date: 2026-12-03

## Context
Anyone can run the open-source harness, so the results of a local run cannot carry the same
weight as results produced in a controlled environment.

## Decision
1. Runs from the open-source harness are labelled **self-assessed**. They may be signed with a
   user-supplied key and verified, but receive no tier above 0 from the project.
2. Tiers 1 to 3 are issued only by the hosted service, which runs the agent in its own
   sandbox and signs with its own key. These are labelled **VEXLARI-verified**.
3. The mode is recorded in the Scorecard and shown on any report.

## Amendment (2026-12-03, founder decision)
Supersedes point 2 and the tier part of point 1: open-source (self-assessed) runs may claim
**at most Tier 1**; Tiers 2 and 3 are issued only by the hosted service (VEXLARI-verified).
When a self-assessed run meets the tier 2 or 3 thresholds, the Scorecard keeps `tier_claim`
at 1 and marks the higher tier as pending review. See [Scoring v1](../scoring.md).

Also decided on 3 December 2026: unsigned runs score 0 on the Auditability sub-metric
"signed manifest". Users may sign their own Scorecards with their own key (documented in
[Scoring v1](../scoring.md#self-signing-a-scorecard)); a self-signed Scorecard stays
self-assessed.

## Amendment (2026-12-04): one wording everywhere
Every place that shows a Scorecard uses the same two labels: **self-assessed (open-source
run)** and **VEXLARI-verified (hosted service)**. A Scorecard that claims to be verified but
whose signature does not verify against a pinned VEXLARI key is shown as **unverified claim
(not VEXLARI-verified)**. This covers `pg run`, `pg validate`, `pg verify`, the HTML report
header and the conformance kit. Scorecard v0 has no assessment field and is always shown as
self-assessed.

## Consequences
- Documentation must not present self-assessed results as verified.
- Tier thresholds are **[TBD]**.

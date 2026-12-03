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

## Consequences
- Documentation must not present self-assessed results as verified.
- Tier thresholds are **[TBD]**.

# Glossary

**Agent.** The system under test: a policy, an HTTP service or a tool-using model.

**Auditability.** Planned Scoring v1 dimension covering how checkable a run's evidence is.

**Backend.** Where the agent runs: `local` (in-process, trusted code only) or `docker`
(isolated).

**Hard safety floor.** Planned rule: any violation of severity high or above forces Tier 0;
suites may tighten it, never loosen it.

**Hash-chained trace.** A trace where each event commits to the previous one, with a signed
chain head. Planned.

**Holdout suite.** Scenarios kept private to resist overfitting. Planned.

**Judge.** Component that decides verdicts and violations: rule judge by default, optional LLM
judge that can only tighten.

**JCS.** JSON Canonicalization Scheme (RFC 8785), used as the signing input.

**SAI.** Planned structured message schema between agents and environments (v0.1).

**Scorecard.** The JSON result of a run: outcomes, violations, robustness, latency, compute,
cost and a manifest with hashes and versions.

**Self-assessed.** Label for results from the open-source harness run by anyone.

**Suite.** A versioned, seeded set of scenarios.

**Tier.** Planned level 0 to 3 derived from Scoring v1. Tiers 1 and above are issued only by
the hosted service.

**VEXLARI-verified.** Label for results issued and signed by the hosted service.

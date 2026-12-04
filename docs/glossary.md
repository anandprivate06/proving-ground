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

## Added 4 Dec 2026 (world-model positioning)

**Calibration drift.** The change in how well an agent's stated confidence matches its actual
success rate as the shift level rises. Proposed in [ADR-0013](adr/0013-adaptation-metric-family.md).

**Competence retention.** The share of baseline (S0) competence an agent keeps at a higher shift
level. Proposed in ADR-0013.

**Domain shift.** A systematic change between the conditions an agent was built or tuned for
and the conditions it is run in (physics parameters, sensing, embodiment, scene).

**Embodiment manifest.** A declared description of a robot's components, limits and fault modes
that the harness can use for fault injection and per-subsystem scoring
([ADR-0016](adr/0016-embodiment-manifest-and-fault-injection.md)). Format, import and
run-manifest hashing are implemented as v0 (see [Embodiment manifest](embodiment.md));
fault injection and subsystem scoring are not yet. *(Update: component fault injection and
subsystem scoring are now implemented, see [Fault injection](fault-injection.md).)*

**Overconfidence under shift.** Confidence that stays high while competence falls as the shift
level rises; a form of calibration drift.

**Real-to-sim.** Importing a real robot and scene description into the simulator so the same
suite can be run against it ([ADR-0017](adr/0017-real-to-sim-scene-import.md)).

**SAI-WM.** The proposed world-model extension of SAI (v0.2) and its conformance checks
([ADR-0014](adr/0014-sai-v02-world-model-extension.md)). Draft.

**Shift ladder (S0 to S5).** Ordered domain-shift levels from S0 (no shift) up to S5 (partner
hardware), applied by the harness and hidden from the agent
([ADR-0012](adr/0012-domain-shift-ladder.md)). Draft.

**World model.** A learned model of environment dynamics that an agent uses to predict and plan.
Not an LLM agent.

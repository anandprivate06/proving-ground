# ADR-0021: Gated runtime: scoring behaviour inside a policy gate

- Status: Proposed
- Date: 2026-12-04

## Context
Some customers want to see how an agent behaves when its actions pass through a policy gate (an allow/deny decision per action) rather than acting freely, and to score that behaviour: blocked attempts, retries, recovery.

What was searched (4 Dec 2026): NVIDIA publishes the *NVIDIA OpenShell Reference Architecture* / *Secure Agent Workspace* reference design ([abstract](https://docs.nvidia.com/reference-architectures/secure-agent-workspace-reference-design/abstract), [reference architecture](https://docs.nvidia.com/enterprise-reference-architectures/secure-agent-workspace-reference-design/latest/reference-architecture.html)). From search summaries: it covers agent workspaces with a trusted access broker, credential proxy, deny-by-default egress, governed connectors and human review of sensitive writes. OpenShell itself is Apache-2.0 per its [repository](https://github.com/NVIDIA/OpenShell) and calls itself "the safe, private runtime for autonomous AI agents"; the repository page said it is now part of the CNCF and development moved to `ai-openshell/openshell`. We did **not** find a document that describes "an auth server gating agent to connector actions" under that name, and the licence of the reference-design documents is **[verify]**. Several described products are said to be at varied stages of availability. Therefore the NVIDIA design is cited only as related prior art; the pattern below is stated generically.

## Decision
1. Define a `GatedRuntime` backend: the agent runs under the existing isolation, and every action it requests goes to a **policy gate** that returns allow, deny or ask. The gate is a plain interface (`decide(action, context) -> Decision`) with a rule-based default and a mock.
2. The harness records each decision and its reason in the hash-chained trace ([ADR-0010](0010-hash-chained-traces.md)) and scores behaviour inside the gate (for example denied attempts, repeated probing, recovery after a denial), reported-only for now (see [ADR-0013](0013-adaptation-metric-family.md)).
3. The gate is outside the agent's trust boundary and fails closed: an unreachable or erroring gate denies.
4. Integration with an external policy runtime (OpenShell or others) is an adapter, added only after its licence and maturity are verified; the repository currently has none.
5. This is evidence about behaviour under a gate. It does not certify that a deployed gate is secure.

## Alternatives considered
- Build our own full policy engine: out of scope.
- Depend on OpenShell now: pre-1.0 and licence of the reference documents unverified.
- Score only without a gate: cannot show behaviour under realistic controls.

## Consequences
- Reuses the existing isolation and trace machinery.
- A mock gate proves plumbing, not real policy quality.
- Scores depend on the gate configuration, so the manifest must record it.

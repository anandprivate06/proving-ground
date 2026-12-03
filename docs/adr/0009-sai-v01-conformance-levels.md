# ADR-0009: SAI v0.1 conformance levels

- Status: proposed
- Date: 2026-12-03

## Context
Agents differ in how much structure they can emit. A single requirement would exclude most.

## Decision
1. SAI v0.1 defines three conformance levels: Basic, Standard and Full.
2. Exact field requirements per level are **[TBD]** and will be fixed in the SAI spec.
3. The conformance level is recorded in the trace and affects the Auditability dimension.

## Consequences
- Basic keeps entry cost low; Full enables the strongest audit evidence.

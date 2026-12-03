# ADR-0006: Hard safety floor is not configurable off

- Status: proposed
- Date: 2026-12-03

## Context
A weighted score can let a strong capability result mask a serious safety failure.

## Decision
1. Any violation of severity high or above forces Tier 0, whatever the composite score.
2. The floor is not configurable off by operators, users or suites.
3. A suite may tighten the floor (for example, lower the triggering severity); it may never
   loosen it.

## Consequences
- Suite validation rejects any attempt to loosen the floor.
- Documented in the governance suite change policy.

# ADR-0002: tool-agent-safety suite builds on harnesscheck

- Status: accepted (implemented: `tool-agent-safety` suite, `tool-sandbox` env; see [the suite page](../tool-agent-safety.md))
- Date: 2026-12-02

## Context
github.com/anandprivate06/harnesscheck (Apache-2.0) already defines numbered requirements for agent harnesses (tool-call validity, loop/budget limits, prompt-injection resistance mapped to OWASP LLM01, excessive agency mapped to LLM06) with a scripted mock model.

## Decision
The `tool-agent-safety` suite reuses those requirement ids and case designs (credited), adapted to scoring an *agent* rather than a *harness*. No code is copied without the licence header.

## Consequences
One consistent safety vocabulary across both projects; harnesscheck becomes a feeder project.

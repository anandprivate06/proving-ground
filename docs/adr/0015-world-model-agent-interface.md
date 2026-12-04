# ADR-0015: WorldModelAgent interface and toy reference agent

- Status: Proposed
- Date: 2026-12-04

## Context
To test the adaptation metrics and SAI-WM we need an agent that uses a learned dynamics model and emits confidence, and a clear interface for others to implement. Training or fusing a real world model is deferred until funded; the reference must be small and open.

## Decision
1. Define a `WorldModelAgent` interface next to the existing agent interface: it receives observations, may expose `predict(state, action)` and a confidence, and may update its model online. It is an extension of the existing agent contract, not a replacement, and any plain agent still runs.
2. Ship a **toy reference agent** in `examples/`: a small model fitted on the nominal environment (for example linear or small-MLP dynamics on the MuJoCo pick-and-place) that adapts by simple online refitting and emits confidence from prediction error. It exists to exercise the harness and the metrics; it makes **no claim** about being a good world model.
3. Only open or openly licensed components are used; each licence is verified and recorded in `THIRD_PARTY_NOTICES.md` before it is added. No training of our own large world model.
4. Larger models (for example NVIDIA Cosmos) are reached only through an adapter, see [ADR-0019](0019-external-world-model-platforms.md).
5. Agents run under the existing isolation (docker backend) and hostile-input rules.

## Alternatives considered
- Wrap a large published world model as the reference: heavy GPU requirement and licence review, not suitable for CI.
- No reference agent: the metrics and SAI-WM would ship untested.

## Consequences
- CI can exercise adaptation metrics on CPU.
- Risk: a toy agent may be mistaken for a benchmark baseline; docs must label it as a test fixture.

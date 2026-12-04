# ADR-0019: External world-model platforms behind interfaces, verify before integrating

- Status: Proposed
- Date: 2026-12-04

## Context
Large world-model platforms exist. We do not train our own or a fused world model until funded, and we use only open or openly licensed models.

What was confirmed for NVIDIA Cosmos from its official repository ([github.com/NVIDIA/Cosmos](https://github.com/NVIDIA/Cosmos), 4 Dec 2026): it describes itself as NVIDIA's open platform for physical AI (world models, datasets, tools); the current family is called Cosmos 3 with Super (64B), Nano (16B) and Edge (4B) base models; the page states "Source code and models are released under OpenMDW-1.1" and points to cosmos-license@nvidia.com for custom licensing; it warns of third-party components to review, a gated Guardrail repository on Hugging Face requiring accepted access conditions, and output artifacts such as "temporal inconsistency, object morphing, implausible dynamics". It did **not** name the NVIDIA Open Model License on that page. The full text of OpenMDW-1.1, and whether it permits our use of each checkpoint, is **[verify]**; model-card terms on Hugging Face are also **[verify]**. We did not check NVIDIA's separate product pages.

## Decision
1. Define a `WorldModelProvider` interface (predict, optional rollout, confidence) and make external platforms plug in as adapters. No platform is a dependency of the core.
2. Ship only a **mock provider** now. A real adapter (Cosmos or any other) is added only after: the licence text of code and the specific checkpoint is read and recorded, it is open or openly licensed, and it passes CI-neutral import (optional extra).
3. Heavy models run on the user's GPUs or hosted infrastructure, not in CI.
4. Outputs of generative models are treated as untrusted data and never as ground truth for scoring; the harness's own simulator remains the scoring reference.
5. No claim of integration or partnership with any vendor is made in docs until it exists.

## Alternatives considered
- Integrate Cosmos directly now: licence read incomplete, GPU heavy.
- Train our own: deferred until funded.
- Closed APIs: excluded by the open-or-openly-licensed rule.

## Consequences
- Keeps options open without legal or compute risk.
- Verification effort is paid per platform, once.
- A mock proves the interface only, not usefulness.

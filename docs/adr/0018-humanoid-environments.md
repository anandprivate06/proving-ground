# ADR-0018: Humanoid environments: MuJoCo by default, Isaac Lab optional (GPU, not in CI)

- Status: Proposed
- Date: 2026-12-04

## Context
A humanoid-adaptation suite is planned for v0.4.0. CI runs on CPU runners with the MuJoCo extra. Isaac Lab is a GPU-based framework from NVIDIA.

What was checked ([Isaac Lab repository](https://github.com/isaac-sim/IsaacLab), 4 Dec 2026): the core framework is BSD-3-Clause; the `isaaclab_mimic` extension is Apache-2.0; the page says workflows that use Isaac Sim include components under proprietary licensing, assets not listed in `docs/licenses` fall under the Isaac Sim License, and `isaaclab_mimic` depends on cuRobo with its own proprietary licence. The page names no GPU model or driver version; those are in the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html), which was not read, so GPU requirements are **[verify]**. MuJoCo models are available from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (mostly Apache-2.0, each model directory may carry its own licence).

## Decision
1. The default humanoid environments use **MuJoCo** (CPU, in CI), with models whose per-directory licence is checked and noted in `THIRD_PARTY_NOTICES.md`.
2. **Isaac Lab is an optional backend**, never required, never in CI, behind an environment adapter. It is installed by the user; we do not vendor it or its assets.
3. Isaac Lab runs are self-assessed unless re-run on hosted infrastructure by us. The Scorecard manifest records the simulator and versions.
4. Any Isaac Sim, cuRobo or other proprietary component is out of the open-source default path.
5. Hardware needed for Isaac Lab is the user's. Exact GPU requirements are **[verify]**.

## Alternatives considered
- Isaac Lab as the default: GPU needed, proprietary pieces, not CI-friendly.
- MuJoCo only: simpler, but excludes users who already work in Isaac Lab.
- Other simulators (Gazebo and so on): no demand shown yet.

## Consequences
- CI stays on CPU and reproducible.
- Results are not comparable across simulators; the manifest says which was used.
- Humanoid fidelity in MuJoCo is limited; claims stay modest.

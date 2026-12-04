# ADR-0017: Real-to-sim scene import (MJCF, URDF, USD) with reconstruction tools behind interfaces

- Status: Proposed
- Date: 2026-12-04

## Context
Real-to-sim is the year-1 product: bring the customer's robot and scene into the harness. Robots usually come as URDF, MJCF or USD; scenes may come from scans or reconstructions. We must not build a general simulator ([vision](../vision.md)), and reconstruction tools have varied licences.

What was checked, from official or project pages (4 Dec 2026):
- MuJoCo's native format is MJCF, documented in the [XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html); the [modeling guide](https://mujoco.readthedocs.io/en/stable/modeling.html) states "MuJoCo also supports loading models from other formats such as URDF". MuJoCo source code is Apache-2.0 per its [repository](https://github.com/google-deepmind/mujoco); docs are CC BY 4.0.
- OpenUSD is maintained by Pixar ([openusd.org](https://openusd.org/release/index.html)). The PyPI package [usd-core](https://pypi.org/project/usd-core/) (Pixar; version 26.11 at check time) provides the core libraries with Python bindings; its licence is shown as `LicenseRef-TOST-1.0`, a non-SPDX identifier, so the exact terms are **[verify]** before we add the dependency.
- Open reconstruction approaches exist, for example the authors' [3D Gaussian Splatting reference implementation](https://github.com/graphdeco-inria/gaussian-splatting) and [nerfstudio](https://docs.nerf.studio/). The Gaussian Splatting page links a custom LICENSE.md whose text was not shown; the licence of both is **[verify]**, and the first is believed non-commercial, which would exclude it (not confirmed from the page).

## Decision
1. Define a `SceneImporter` interface: input a file (MJCF, URDF or USD) plus options, output a harness environment description and an embodiment manifest draft ([ADR-0016](0016-embodiment-manifest-and-fault-injection.md)).
2. **MJCF and URDF**: use MuJoCo's own loaders, which are documented. Untrusted files are parsed with size limits and without resolving paths outside a given asset directory (no network, no absolute paths).
3. **USD**: an optional extra using `usd-core`, loaded only for `.usd*` inputs; the licence is **[verify]** before it ships. Until verified the USD importer is an interface plus a mock that returns a fixed fixture.
4. **Reconstruction** (images or scans to meshes or splats): behind a `SceneReconstructor` interface, implemented only as a mock now. A real backend is added only after its licence is verified and recorded, and only if it allows our use.
5. Imported scenes are treated as hostile input. Results from imported scenes are labelled as such in the manifest, with the import tool and versions.
6. The harness checks that the imported physics runs deterministically under a seed before a suite may use it.

## Alternatives considered
- Build our own scene format: a general simulator, out of scope.
- Require customers to hand-author MJCF: high friction for a year-1 product.
- Vendor a reconstruction tool now: licence and GPU cost unverified.

## Consequences
- Customers can start from the files they already have.
- Conversions lose information (for example URDF has no contact parameters beyond what MuJoCo defaults fill in); the report must list what was defaulted.
- Sim-fidelity is the customer's and the importer's limit; the product reports how a policy changes under shift, not that the sim is correct.

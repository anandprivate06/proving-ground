# ADR-0025: Reference robot candidate: Microduck (decision: mock for now)

- Status: Proposed
- Date: 2026-12-05

## Context
Founder addendum item 3 (5 Dec 2026) asks whether the open MuJoCo training stack and model of
Microduck, a small bipedal robot from Pollen Robotics, can be used as the first real-policy
reference in the humanoid and locomotion suites. If the licences allow it, its policy would be
wrapped with SAI. If not, a mock is used. The project rule is open or openly licensed models
only, verified. The harness is Apache-2.0, and HECOD Blockchain Inc. will also run it as a
commercial hosted service.

What was checked on 5 Dec 2026. The repositories were cloned read-only into a separate
directory. Nothing from them was executed, and the ONNX files were not downloaded; only their
Hub metadata was read.

| Artefact | Where (pinned) | Licence as published |
|---|---|---|
| Runtime ("the duck's brain": Rust daemons, `scripts/duck-sim`) | [github.com/pollen-robotics/microduck](https://github.com/pollen-robotics/microduck), commit `600d1236da80cde78352cdf07cb6efb3da3f2020` (2026-12-04) | `LICENSE` is the Apache License 2.0 text (added in `0177cf0475c0ed0c978f0920d79ca1dce1809a5c`, 2026-08-26). The copyright-notice appendix is the unfilled template, and there is no `NOTICE` file |
| Mesh-free kinematic MJCF `kinematics/assets/alpha/robot_walk.xml` (bodies, hinge joints, sites and inertials; no geoms) | same repo, last changed in `2a64ee5f27ebc9808a91a84b8c2999505638d244` (2026-12-04) | Apache-2.0 (the repository licence; the file has no header) |
| Training stack (mjlab tasks, PPO, export, `publish`) | [github.com/pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl), commit `29fe1f1a50ba2f05f196c3979da8b42622413d21` (2026-12-04) | `LICENSE` is Apache-2.0. `pyproject.toml` declares `license = "Apache-2.0 AND CC-BY-NC-SA-4.0"` |
| MJCF robot descriptions (`src/mjlab_microduck/robot/microduck/*.xml`), export configs, `.part` metadata | same repo | Apache-2.0, as stated in `LICENSE-MODELS.md` (last changed in `7cc1961674f78d4fca7064fde715e0c9bcd7b9c4`, 2026-10-09) |
| 3D meshes `src/mjlab_microduck/robot/microduck/assets/*.stl` and `.../xl330_test_bench/assets/*.stl` | same repo | **CC BY-NC-SA 4.0**, "Copyright Pollen Robotics" (`LICENSE-MODELS.md`, README "License") |
| Pretrained policies (`velstand.onnx`, `alpha_walking.onnx`, 9 others, `manifest.json`) | [huggingface.co/pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies), revision `236d1835b03ac7b45d962efbf2fe3a6940206112` (2026-11-12). LFS sha256 of `velstand.onnx`: `ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a`; of `alpha_walking.onnx`: `e36332d383997d51401897734cd3e79cf5038406feddb18b4d57ecfb141daa6c` | `license: apache-2.0` in the model-card YAML only. The README has no other text, and the repo has no `LICENSE` or `NOTICE` file |
| Other policies on the Hub (`microduck-*-reference`, `microduck-training`) | huggingface.co/pollen-robotics | no licence tag; not checked further, so treat as all rights reserved |
| Datasets | none needed for inference | not evaluated |

Technical facts, from the READMEs, `pyproject.toml`, `uv.lock` and the policy `manifest.json`
(schema 2):
- **Policy format:** ONNX, graph `[1,61] -> [1,14]`, run at 50 Hz, with the observation
  normaliser baked in. The 61 observation entries are 48 proprioception entries plus commands
  (twist 3, head pose 4, body pose 6). The 14 actions are servo targets (left leg 5, neck and
  head 4, right leg 5). Each file is about 794 kB. We have not read the exact proprioception
  layout or the action convention (absolute targets or offsets, and the scale) **[verify]**.
- **Simulator:** training uses mjlab 1.3.0 on MuJoCo Warp 3.8.1 with a CUDA GPU. CPU inference
  uses MuJoCo 3.10.0 and `onnxruntime>=1.24.4` (`scripts/infer_policy.py`). Our CI resolves
  MuJoCo 4.1.0 through `gymnasium[mujoco]`, so whether the MJCF loads unchanged on 4.x is
  **[verify]**. A model this small should run quickly on CPU, but we have not measured that
  **[verify]**.
- **Body:** in the training MJCF the collision geometry is mesh-based. For example,
  `left_foot_collision` is the STL `sole_left__insert_molding`. So any closed-loop rollout of
  the trained policy needs the CC BY-NC-SA meshes. Sim-to-real fidelity also depends on the BAM
  actuator model of the XL330 servo and on domain randomisation, which our
  `mujoco-locomotion` environment does not have.
- **Dependency licences** (from the GitHub licence API, 5 Dec 2026):
  - mjlab, MuJoCo, MuJoCo Warp and BAM: Apache-2.0.
  - rsl_rl: GitHub reports `NOASSERTION`, but the `LICENSE` text is a BSD-style licence ("Redistribution and use in source and binary forms..."); the exact SPDX id is **[verify]**.
  - onnxruntime: MIT, not checked through the API **[verify]**.
  - Inference needs only `mujoco` and `onnxruntime`.

Licence analysis for our two uses: the open-source repository (vendoring) and the hosted
service.

- **Apache-2.0 artefacts** (runtime code, training code, MJCF XML, and the ONNX weights going by
  their card): we may vendor, redistribute and download them at runtime. To do so we must ship
  the licence text, keep notices, and state any changes (Apache-2.0 §4). There is no upstream
  `NOTICE` file to carry. Apache-2.0 §3 grants a patent licence from contributors, which ends
  for anyone who brings patent litigation over the work. §6 grants no trademark rights.
- **The ONNX weights:** the licence comes only from the Hub metadata tag. The publisher's intent
  looks clear, but a tag without a licence file is weaker evidence. The weights were also
  trained in simulation against the CC BY-NC-SA meshes. Whether that makes them "Adapted
  Material" of the meshes is **[verify]** (counsel). We think it unlikely, because the weights
  do not reproduce the meshes, but it has not been checked.
- **CC BY-NC-SA 4.0 meshes:** NonCommercial (§1(i), §2(a)(1)) rules out reproducing them in a
  commercial hosted service, and that includes downloading them at runtime into our
  infrastructure. ShareAlike (§3(b)) means a modified mesh, such as a decimated or converted
  one, must stay CC BY-NC-SA, so we cannot relicense it under Apache-2.0 or vendor it into an
  Apache-2.0 package as if it were Apache. §2(b)(2) grants no patent or trademark rights.
- **Trademark:** "Microduck" is a product name of Pollen Robotics, a Hugging Face company
  (acquired April 2025, according to press reports). One secondary source reports US trademark
  filings by Pollen, but we did not check them against USPTO records **[verify]**. Using the
  name in code, suite names or marketing could suggest endorsement. Only a nominative, factual
  reference in this ADR is safe.

## Decision
1. **Mock for now.** The harness ships a clearly labelled **mock reference policy** with the
   same interface as the real one would have: a fixed observation length, action length and
   control rate, `reset(seed)` and `act(obs)`, wrapped by an SAI adapter. The code and docs
   contain no Microduck assets and no Microduck name. This ADR is the only document that
   discusses the project; it is never named in code.
2. **Why not use the real policy:** a meaningful real-policy reference is a closed-loop
   rollout on the robot it was trained for. That needs the CC BY-NC-SA collision meshes. We
   cannot use them in the commercial hosted service, and we cannot relicense them into the
   Apache-2.0 repo. The Apache-2.0 parts alone, the weights plus the mesh-free kinematic MJCF,
   give a body with no collision geometry. Putting our own primitive feet on it would make a
   different robot, and calling that result a "real-policy reference" would mislead users.
3. **Conditions to switch to the real policy** (all needed; founder and counsel decide):
   - (a) Pollen Robotics publishes, or grants us, an MJCF with collision geometry under an
     open licence. For example, an Apache-2.0 variant with primitive collision shapes, or the
     meshes under a licence that allows commercial use.
   - (b) Counsel confirms that the Apache-2.0 weights are not encumbered by the mesh licence
     **[verify]**.
   - (c) The weights licence is confirmed beyond the Hub tag, for example with a `LICENSE`
     file in the model repo or written confirmation **[verify]**.
   - (d) Trademark use is cleared, or the reference is given a neutral name **[verify]**.
   - (e) A biped environment with the matching 61/14 layout at 50 Hz and an actuator model
     close enough to keep the policy stable passes a CPU smoke test in the optional CI job.
4. **When the conditions are met**, the real adapter:
   - is an optional extra (`onnxruntime`) and is never imported by the core;
   - downloads the weights at runtime from a pinned Hub revision and checks them against a
     pinned sha256, failing closed on a mismatch;
   - is not vendored unless the licence allows it, and then only with the Apache-2.0 text and
     attribution in `THIRD_PARTY_NOTICES.md`;
   - is skipped in CI when the extra is missing.

   Results stay self-assessed unless re-run on hosted infrastructure (ADR-0008, ADR-0018).
5. Nothing in this decision claims an integration, endorsement or partnership with Pollen
   Robotics or Hugging Face.

**Outreach note (5 Dec 2026):** the founder is to contact Pollen Robotics about an open
collision model or a commercial mesh licence (condition 3a). Status: pending **[TBD]**.

## Alternatives considered
- **Use with conditions now** (Apache-2.0 weights plus the mesh-free MJCF and our own
  primitive feet): this is a different body from the one the policy was trained on, so it
  would likely fall over and would mislead users. Rejected.
- **Let users supply the meshes themselves** (non-commercial use on their own machines): this
  may be possible later for self-assessed runs. The hosted service still could not use it, and
  the terms are **[verify]** (counsel). Deferred.
- **Vendor everything with notices:** the ShareAlike and NonCommercial terms conflict with an
  Apache-2.0 package and a commercial service. Rejected.
- **Another open biped or humanoid** (for example a MuJoCo Menagerie model with an openly
  licensed trained policy): not evaluated here. A candidate for a later ADR **[TBD]**.

## Consequences
- CI stays CPU-only and needs no new dependency. The mock proves the interface and the wiring,
  not usefulness. Its scores say nothing about any real robot.
- Switching later is a contained change: one new adapter and one environment, behind an
  optional extra.
- Risks:
  - upstream licences or files may change, so the pins above must be re-checked before any
    switch;
  - the Hub `license` tag is self-declared;
  - the policy's behaviour depends on an actuator model we do not have;
  - using the name could be read as endorsement.
- Questions for the founder or counsel are listed in the conditions above, marked **[verify]**.

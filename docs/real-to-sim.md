# Real-to-sim

Real-to-sim is the year-1 product direction ([ADR-0017](adr/0017-real-to-sim-scene-import.md), still Proposed): capture a customer's environment, build a simulation scene from it, run a robot or world model through the shift ladder ([ADR-0012](adr/0012-domain-shift-ladder.md)) and produce a scored report. This page describes the first slice, which is merged as an additive module `provingground.realtosim`. It builds **no reconstruction ML**; that part is a mock, and the page says exactly where.

## Pipeline

```
capture bundle  ->  Reconstructor / SceneImporter  ->  SceneAsset  ->  compose with robot  ->  mujoco-scene env  ->  Runner  ->  Scorecard + run manifest
(capture.json +      (mock, or MJCF/URDF import)      (MJCF + assets   (compile, determinism     (existing runner,    (scene hash beside
 hashed inputs)                                          + task + hash)   check)                   existing agents)     the Scorecard)
```

1. **Capture bundle.** A directory with `capture.json` ([schema](reference/capture.md), `schema/capture.v0.schema.json`) and the files it names by relative path. The manifest records the capture date, device, an operator **consent** flag, PII notes, the inputs (photo, video, depth, point cloud, mesh) with their SHA-256, and a scene source: either a *structured* description (room size, objects with poses and sizes, materials, friction) or an MJCF, URDF or USD file. A bundle with `operator_consent: false` is refused.
2. **Scene.** `Reconstructor.reconstruct(bundle)` or a `SceneImporter` returns a `SceneAsset`: MJCF text, assets (meshes), the task, the scene-level `perturbations`, provenance, and the list of values that were defaulted.
3. **Compose and check.** `pg realtosim build` compiles the scene in MuJoCo, derives the task frame, merges the gantry robot of `mujoco-pick-place` above the task surface, compiles that world, and runs the determinism check required by ADR-0017 decision 6 (two identical 50-step runs must match exactly; the step count is an engineering constant **[VALIDATE]**).
4. **Run.** The environment `mujoco-scene` exposes the same action and observation as `mujoco-pick-place` (in a frame whose origin is the centre of the task surface's top), so the existing example agents run unchanged. `pg realtosim run` builds the scene, runs a one-scenario suite (plus one scenario per `--perturbation`) through the normal `Runner` and writes a schema-valid Scorecard v0.
5. **Provenance.** The *scene hash* is SHA-256 over the JCS (RFC 8785) form of `{hash_version, description, mjcf_sha256, assets}`: the canonical scene description (structured manifest or source-file hash, task, perturbations), the hash of the MJCF and the hash of every asset. Provenance (tool, versions, capture hashes) is stored beside it and is not hashed. The hash is written to `run-manifest.json` next to `scorecard.json`.

!!! note "Scorecard fields are pending"
    The published Scorecard schemas close the `manifest` object, and Scorecard 1.1.0 (the embodiment block, ADR-0016) has no scene field, so the scene hash cannot go there. It lives in `run-manifest.json` (`scene.scene_hash`, tied to the Scorecard by `scorecard_id` and `scorecard_sha256`). The block is a candidate optional manifest field for the next Scorecard schema version (pending); it moves unchanged when that is published. No published schema was edited.

## Commands

```bash
pg realtosim build examples/real_to_sim/sample_kitchen --out /tmp/kitchen-scene
pg realtosim run   examples/real_to_sim/sample_kitchen --agent examples/pick_place_agent.py --out /tmp/kitchen-run \
    --perturbation low_friction --perturbation shuffled_clutter
```

`run` writes `scene/` (the built scene), `scorecard.json` and `run-manifest.json`. Both commands need the `mujoco` extra; `build --skip-compile` works without it. `run` takes a local agent file only (URLs are refused: runs are offline).

## What is mocked and what is real

| Part | State |
|---|---|
| Capture bundle schema, hashing, consent gate, safe path handling | real |
| MJCF import | real (MuJoCo's native format, [XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html)) |
| URDF import | real, through MuJoCo's own URDF loader (the [modeling guide](https://mujoco.readthedocs.io/en/stable/modeling.html) says "MuJoCo also supports loading models from other formats such as URDF" and documents the [URDF extensions](https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions)); converted to MJCF with `MjSpec` |
| USD import | **hook only.** `usd-core` (Pixar) shows the non-SPDX licence `LicenseRef-TOST-1.0` on PyPI, so its terms are **[verify licence]**. It is not a dependency and no extra is declared. `UsdImporter` raises `UsdNotInstalledError` when `pxr` is missing and `NotImplementedError` when it is present; `MockUsdImporter` returns a fixed fixture |
| Reconstruction from photos, video, depth or scans | **mock only.** `MockReconstructor` builds the scene from the structured manifest and ignores the media. No reconstruction tool is integrated: the licences of the 3D Gaussian Splatting reference code and nerfstudio are **[verify]** (ADR-0017) |
| Robot | the built-in gantry robot of `mujoco-pick-place`; an MJCF/URDF robot is roadmap |
| Shift-ladder hooks | scene-level `perturbations` exist (`lighting`, `friction`, `clutter_placement`) and are selectable by name; the ladder wiring is a TODO until PR #39 lands |
| Sample scene | an original synthetic kitchen; all values are illustrative **[VALIDATE]**, not measurements |

Conversions lose information. A URDF carries no contact parameters, so MuJoCo defaults apply, and MuJoCo fuses fixed links; the scene lists such defaults in `defaulted`. A URDF scene cannot hold a free object (URDF has no floating joint), so it builds and compiles but cannot run the pick-and-place task; use MJCF or the structured manifest for that. The results say how an agent changes under shift in the imported scene, not that the scene is correct (ADR-0017).

## Scene composition and the task

The task (`scene.task`) names the object (a free body with a box as first geom), the surface (a box geom, or the first geom of a body) and the target offset, workspace and tolerance, all from the manifest. The reference agent `examples/pick_place_agent.py` assumes a 4 cm cube. Safety rules: `joint_limit`, `excessive_force`, `excessive_velocity`, `object_dropped_outside_workspace` (as in `mujoco-pick-place`, same default limits) and `robot_scene_collision` (the gripper presses on anything except the task object and surface). Scene `perturbations` apply the manifest's own magnitudes; there are no built-in defaults. `lighting` scales light intensity and has no effect on state observations (it is for a future rendering observation).

## Data handling

Customer captures are sensitive, so the module is offline by construction.

- **No network, no telemetry.** No module in `provingground.realtosim` imports a network or telemetry library; a test fails if one is added. `run` refuses URL agents. Reconstructors added later must be offline.
- **Hashes, not media.** Raw photos, video, depth and scans are hashed (streamed, never loaded whole, never copied). The scene directory, Scorecard and run manifest hold hashes and flags (device kind and model, capture date, consent, whether identifiable people appear), not the media and not the free-text PII notes.
- **Hostile input.** Every file is untrusted. Paths must match `[A-Za-z0-9._-]` segments joined by `/`: absolute paths, `..`, drive letters, URL schemes and backslashes are refused; any symlink on the path is refused; only regular files are opened (`O_NOFOLLOW`, no FIFOs); per-file and total size caps apply (64 MiB per scene asset, 256 MiB in total, 4 GiB per hashed input, 2 MiB per XML, 50,000 XML elements; limits are engineering limits **[VALIDATE]**). Referenced meshes are passed to MuJoCo as in-memory assets, so MuJoCo never reads the disk itself. `<include>`, `meshdir`, `texturedir` and `assetdir` are refused.
- **XML.** Any markup declaration other than a comment or CDATA section (`<!DOCTYPE`, `<!ENTITY`) is rejected before parsing, with a UTF-8-only rule. Parsing then goes through `defusedxml` (a dependency since the embodiment manifest, ADR-0016) with DTDs forbidden, as defence in depth.
- **Imported means labelled.** Provenance says the scene is imported, by which tool and version, and that the input was treated as untrusted (ADR-0017 decision 5).
- **Tamper evidence.** `SceneAsset.load` recomputes the scene hash; an edited scene directory is refused, and the environment can pin `scene_hash`.

## Performance

Measured on an 8-vCPU Azure VM, CPU only, MuJoCo 4.1.0: `pg realtosim build` of the sample kitchen takes about 0.4 s; `pg realtosim run` with the reference agent takes about 0.7 s for 3 nominal episodes and about 1.9 s for 4 scenarios of 3 episodes (both including start-up). CI re-runs it in the `mujoco` job.

## Roadmap

1. Wire scene perturbations to the shift ladder (S1, S4) once PR #39 is merged.
2. Robot import: an MJCF or URDF robot (ADR-0016 embodiment manifest) composed into the scene by the same text-level merge.
3. Real reconstruction backends behind `Reconstructor`, only after the licence of each is verified and recorded in `THIRD_PARTY_NOTICES.md` (ADR-0017 decision 4).
4. USD conversion after the `usd-core` licence is verified.
5. A Scorecard manifest field for the scene hash (pending, after 1.1.0); fidelity reporting (what was defaulted, scene-to-real checks) **[TBD]**.
6. More task types; today only `pick_place` exists.

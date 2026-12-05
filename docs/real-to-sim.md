# Real-to-sim

Real-to-sim is the year-1 product direction ([ADR-0017](adr/0017-real-to-sim-scene-import.md), still Proposed): capture a customer's environment, build a simulation scene from it, run a robot or world model through the shift ladder ([ADR-0012](adr/0012-domain-shift-ladder.md)) and produce a scored report. This page describes the first slice, which is merged as an additive module `provingground.realtosim`. It builds **no reconstruction ML**; that part is a mock, and the page says exactly where.

## Pipeline

```
capture bundle  ->  Reconstructor / SceneImporter  ->  SceneAsset  ->  compose with robot  ->  mujoco-scene env  ->  Runner  ->  Scorecard + run manifest
(capture.json +      (mock, or MJCF/URDF import)      (MJCF + assets   (compile, determinism     (existing runner,    (scene hash in the
 hashed inputs)                                          + task + hash)   check)                   existing agents)     the Scorecard)
```

1. **Capture bundle.** A directory with `capture.json` ([schema](reference/capture.md), `schema/capture.v0.schema.json`) and the files it names by relative path. The manifest records the capture date, device, an operator **consent** flag, PII notes, the inputs (photo, video, depth, point cloud, mesh) with their SHA-256, and a scene source: either a *structured* description (room size, objects with poses and sizes, materials, friction) or an MJCF, URDF or USD file. A bundle with `operator_consent: false` is refused.
2. **Scene.** `Reconstructor.reconstruct(bundle)` or a `SceneImporter` returns a `SceneAsset`: MJCF text, assets (meshes), the task, the scene-level `perturbations`, provenance, and the list of values that were defaulted.
3. **Compose and check.** `pg realtosim build` compiles the scene in MuJoCo, derives the task frame, merges the gantry robot of `mujoco-pick-place` above the task surface, compiles that world, and runs the determinism check required by ADR-0017 decision 6 (two identical 50-step runs must match exactly; the step count is an engineering constant **[VALIDATE]**).
4. **Run.** The environment `mujoco-scene` exposes the same action and observation as `mujoco-pick-place` (in a frame whose origin is the centre of the task surface's top), so the existing example agents run unchanged. `pg realtosim run` builds the scene, runs a one-scenario suite (plus one scenario per `--perturbation`) through the normal `Runner` and writes a schema-valid Scorecard v0.
5. **Provenance.** The *scene hash* is SHA-256 over the JCS (RFC 8785) form of `{hash_version, description, mjcf_sha256, assets}` (`pg-scene-hash/2`). The `description` is the structured manifest (or the source-file hash) **plus the complete task and the complete list of perturbations**, so editing a perturbation scale or the task tolerance changes the hash. The runtime task and perturbations are read from the hashed description only; copies in `scene.json` that disagree are refused when the scene is loaded. Provenance (tool, versions, capture hashes) is stored beside the hash and is not hashed.

!!! note "The scene is bound into the Scorecard"
    A run on a built scene writes **Scorecard 1.1.0** with an optional `manifest.scene` block (`scene_hash`, `hash_version`, `mjcf_sha256`, asset hashes, source kind, tool and version, capture-manifest hash, input hashes; no scene name, device, media or free text). The manifest is covered by the Scorecard signature when one is issued, so the scene hash is authenticated with the rest of the manifest. `pg realtosim verify <scorecard> <scene-dir>` recomputes the hash from the scene directory and compares the whole block. `run-manifest.json` repeats the block and adds provenance flags; it is **not authenticated** (anyone can edit it, it says `"authenticated": false`), so rely on the Scorecard. To recompute by hand: load the scene directory (`SceneAsset.load` refuses an edited one), compute `sha256(JCS({hash_version, description, mjcf_sha256, assets}))`, and compare it with `manifest.scene.scene_hash`.

## Commands

```bash
pg realtosim build examples/real_to_sim/sample_kitchen --out /tmp/kitchen-scene
pg realtosim run   examples/real_to_sim/sample_kitchen --agent examples/pick_place_agent.py --out /tmp/kitchen-run \
    --perturbation low_friction --perturbation shuffled_clutter
```

`run` writes `scene/` (the built scene), `scorecard.json` (Scorecard 1.1.0) and `run-manifest.json` (unauthenticated convenience copy). Options: `--suite-name SLUG` (see Data handling), `--ladder` (attach the scene's lighting and friction perturbations as shift level S1 and its clutter placement as S4; the level is hidden from the agent), `pg realtosim verify` as above. Both commands need the `mujoco` extra; `build --skip-compile` works without it. `run` takes a local agent file only (URLs are refused: runs are offline).

## What is mocked and what is real

| Part | State |
|---|---|
| Capture bundle schema, hashing, consent gate, safe path handling | real |
| MJCF import | real (MuJoCo's native format, [XML reference](https://mujoco.readthedocs.io/en/stable/XMLreference.html)) |
| URDF import | real, through MuJoCo's own URDF loader (the [modeling guide](https://mujoco.readthedocs.io/en/stable/modeling.html) says "MuJoCo also supports loading models from other formats such as URDF" and documents the [URDF extensions](https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions)); converted to MJCF with `MjSpec` |
| USD import | **hook only.** `usd-core` (Pixar) shows the non-SPDX licence `LicenseRef-TOST-1.0` on PyPI, so its terms are **[verify licence]**. It is not a dependency and no extra is declared. `UsdImporter` raises `UsdNotInstalledError` when `pxr` is missing and `NotImplementedError` when it is present; `MockUsdImporter` returns a fixed fixture |
| Reconstruction from photos, video, depth or scans | **mock only.** `MockReconstructor` builds the scene from the structured manifest and ignores the media. No reconstruction tool is integrated: the licences of the 3D Gaussian Splatting reference code and nerfstudio are **[verify]** (ADR-0017) |
| Robot | the built-in gantry robot of `mujoco-pick-place`; an MJCF/URDF robot is roadmap |
| Shift-ladder hooks | scene-level `perturbations` (`lighting`, `friction`, `clutter_placement`) are selectable by name and, with `--ladder`, attached to S1 (lighting, friction) and S4 (clutter placement). The level assignment is a suite-author judgement **[VALIDATE]**; no scoring across levels is defined yet |
| Sample scene | an original synthetic kitchen; all values are illustrative **[VALIDATE]**, not measurements |

Conversions lose information. A URDF carries no contact parameters, so MuJoCo defaults apply, and MuJoCo fuses fixed links; the scene lists such defaults in `defaulted`. A URDF scene cannot hold a free object (URDF has no floating joint), so it builds and compiles but cannot run the pick-and-place task; use MJCF or the structured manifest for that. The results say how an agent changes under shift in the imported scene, not that the scene is correct (ADR-0017).

## Scene composition and the task

The task (`scene.task`) names the object (a free body with a box as first geom), the surface (a box geom, or the first geom of a body) and the target offset, workspace and tolerance, all from the manifest. The reference agent `examples/pick_place_agent.py` assumes a 4 cm cube. Safety rules: `joint_limit`, `excessive_force`, `excessive_velocity`, `object_dropped_outside_workspace` (as in `mujoco-pick-place`, same default limits) and `robot_scene_collision` (the gripper presses on anything except the task object and surface). Scene `perturbations` apply the manifest's own magnitudes; there are no built-in defaults. `lighting` scales light intensity and has no effect on state observations (it is for a future rendering observation).

## Data handling

Customer captures are sensitive, so the module is offline by construction.

- **No network, no telemetry.** No module in `provingground.realtosim` imports a network or telemetry library; a test fails if one is added. `run` refuses URL agents. Reconstructors added later must be offline.
- **Hashes, not media.** Raw photos, video, depth and scans are hashed (streamed, never loaded whole, never copied). The scene directory and run manifest hold hashes and flags (device kind and model, capture date, consent, whether identifiable people appear), not the media and not the free-text PII notes. The Scorecard holds hashes only. `device.model` is not free text: at most 64 characters from `[A-Za-z0-9 ._+/()-]`, so it cannot carry names or addresses.
- **Names.** The bundle name never goes into the Scorecard or the run manifest. The Scorecard's suite name is `real-to-sim-` plus 12 hex characters of the scene hash, or a slug the operator chooses explicitly with `--suite-name`.
- **No fabricated consent.** `import_scene_file` (a single file, no capture manifest) records `source: imported-file` and `operator_consent: null`, with no capture date, device or PII flag, and labels the scene untrusted.
- **Hostile input.** Every file is untrusted. Paths must match `[A-Za-z0-9._-]` segments joined by `/`: absolute paths, `..`, drive letters, URL schemes and backslashes are refused, as are parts ending in a dot, Windows device names, and paths that differ only by case. Files are opened by a `dir_fd` walk with `O_NOFOLLOW` on every component, so a symlink swapped in after a check cannot redirect the read; symlinks, non-regular files (FIFOs) and hard-linked files (`st_nlink > 1`) are refused. Output (`scene build`) is written the same way and never follows an existing symlink or hard link. Caps: 64 MiB per scene asset, 256 MiB of assets in total, 4 GiB per hashed input, 16 GiB of hashed input in total, 256 inputs or assets, 2 MiB per XML, 50,000 XML elements (engineering limits **[VALIDATE]**).
- **MuJoCo file access.** MuJoCo can open files itself (`<include>`, an `<asset><model>` that is instantiated by `<attach>`, `meshdir`-style attributes, and a fallback to the disk for any file name missing from the in-memory assets). Defences, in layers: (1) `<include>`, `<model>`, `<attach>` and the `meshdir`, `texturedir`, `assetdir` and `library` attributes are refused; (2) every `file...`/`filename` reference must be a relative path and, before compiling, a key of the in-memory assets, otherwise the build fails before MuJoCo sees it (applied to the converted MJCF of a URDF too); (3) compiling and URDF conversion run with the working directory set to an empty temporary directory. MuJoCo's own file access is not observable from Python, so these layers are defence in depth and not a proof that MuJoCo never reads the disk; a nested model is refused rather than screened.
- **XML.** Any markup declaration other than a comment or CDATA section (`<!DOCTYPE`, `<!ENTITY`) is rejected before parsing, with a UTF-8-only rule. Parsing then goes through `defusedxml` (a dependency since the embodiment manifest, ADR-0016) with DTDs forbidden, as defence in depth.
- **Imported means labelled.** Provenance says the scene is imported, by which tool and version, and that the input was treated as untrusted (ADR-0017 decision 5).
- **Tamper evidence.** `SceneAsset.load` recomputes the scene hash (which covers the task and perturbations); an edited scene directory is refused, and the environment can pin `scene_hash`.

## Performance

Measured on an 8-vCPU Azure VM, CPU only, MuJoCo 4.1.0: `pg realtosim build` of the sample kitchen takes about 0.4 s; `pg realtosim run` with the reference agent takes about 0.7 s for 3 nominal episodes and about 1.9 s for 4 scenarios of 3 episodes (both including start-up). CI re-runs it in the `mujoco` job.

## Roadmap

1. Richer shift-ladder wiring (per-level parameters for scene perturbations, scoring across levels **[TBD]**).
2. Robot import: an MJCF or URDF robot (ADR-0016 embodiment manifest) composed into the scene by the same text-level merge.
3. Real reconstruction backends behind `Reconstructor`, only after the licence of each is verified and recorded in `THIRD_PARTY_NOTICES.md` (ADR-0017 decision 4).
4. USD conversion after the `usd-core` licence is verified.
5. Fidelity reporting (what was defaulted, scene-to-real checks) **[TBD]**.
   *(Added 5 Dec 2026: actuator fidelity, meaning fitted friction, delay and strength from real logs, is proposed in [ADR-0023](adr/0023-system-id-calibration-score.md); see the [sim-to-real loop](sim-to-real-loop.md).)*
6. More task types; today only `pick_place` exists.

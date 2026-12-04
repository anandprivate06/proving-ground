# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

These changes are breaking for programmatic callers and are intended for 0.4.0.

### Documentation (4 Dec 2026, additive; nothing removed)
- Updated: STATUS.md, docs/STATUS.md, docs/roadmap.md (new stage table for v0.3.1; the previous table is kept under "Previous roadmap (superseded 4 Dec 2026)" in STATUS.md and docs/roadmap.md), docs/vision.md (new "Positioning update, 4 Dec 2026" section), docs/glossary.md (new terms), docs/governance.md (maintainer-entity decision line), README.md (positioning note), docs/DECISIONS.md and mkdocs.yml (ADR entries).
- Added: ADRs 0012 to 0022 (all Proposed): shift ladder, adaptation metrics, SAI v0.2 (SAI-WM), WorldModelAgent, embodiment manifest, real-to-sim import, humanoid environments, external world-model platforms, HardwareBridge over ROS 2, gated runtime, optional Bitcoin anchoring.

### Added (component fault injection and subsystem scoring, ADR-0016 parts 2 and 3; additive)
- `provingground.embodiment.faults`: a fault library tagged to manifest component ids and validated against the component kind (unknown ids, wrong kinds, bad parameters, duplicate ids are rejected): `encoder_dropout`, `encoder_quantisation`, `ft_drift`, `imu_bias`, `imu_bias_walk`, `bus_latency`, `bus_packet_loss`, `driver_thermal_derating`, `power_brownout` (affects the motors powered through the manifest's power links), `compute_throttle`. Typed parameters, onset/duration schedule, deterministic from the episode seed. Every default parameter, schedule and level is config (`src/provingground/embodiment/fault_defaults.json`) and [VALIDATE]. `FaultEngine` is pure Python; `bind_mujoco` resolves faults to observation and action indices.
- Shift-ladder adapter: faults carry a level label (S2 sensor realism, S3 dynamics mismatch) and are activated through the existing `apply_perturbation("fault:<id>")` hook; `ladder_level` is the marked integration point for the shift-ladder schema (PR #39), which is not duplicated.
- `mujoco-locomotion` accepts an optional `faults` param (sensor faults on observations; actuator, power, bus and compute faults on actions and timing); `supports_faults` class attribute.
- `schema/faults.v0.schema.json` (fault spec) and generated `docs/reference/faults.md`.
- `pg run --faults <spec|sweep> [--subsystem ID]` (needs `--embodiment`; not for the docker backend) and `Runner(faults=..., subsystem=...)`. `sweep` adds one default fault per applicable component of the subsystem; the number of faults is capped by the config.
- Subsystem scoring: optional `subsystem` block in `schema/scorecard.v1.1.schema.json` (baseline, per-fault competence retention, safety, calibration, attribution table, pooled summary), reported only; fault episodes are ordinary perturbed episodes, so the hard safety floor still applies. `pg validate` checks the block against the manifest and `results[].episode_outcomes`. Published v0 and v1 schemas are unchanged.
- Review hardening: `subsystem` now embeds the resolved fault plan and its hash (`fault_plan`); `pg validate` rebuilds the block from the plan, the embedded manifest and `results[].episode_outcomes` (per-episode violation counts are recorded for fault scenarios) so inflated or zeroed summaries, rows, deltas and violations are rejected; `applied`/`effects` are documented as recorded, not verifiable; violations are high/critical counts; summary pools all in-subsystem faults that ran; fault numbers must be finite and the loader is bounded; `encoder_dropout` can drop on its first active step; the private `_find_actuator` name is kept as an alias; Humanoid observation layout added.
- Docs: `docs/fault-injection.md`, nav entries, notes on ADR-0016, the glossary and `docs/embodiment.md`.

### Added (WorldModelAgent, ADR-0015; additive, nothing removed)
- `provingground.adapters.world_model`: the `WorldModelAgent` interface (`reset(obs)`, `act(obs) -> ActionWithMeta`, optional `predict(obs, action) -> PredictedOutcome`, `adapt(transition)` with a `frozen` / `online` / `few_shot` mode and an update counter), the value types (`ActionWithMeta`, `PredictedOutcome`, `WorldModelFields`, `AdaptationState`, `Transition`) and `WorldModelAdapter`, a thin `AgentAdapter` so a world-model agent runs anywhere an `Agent` does. Existing agents and adapters are unchanged. The fields are named to map onto the ADR-0014 draft (`world_model.predicted_outcome`, `prediction_horizon_ms`, `model_uncertainty`, `adaptation_state`); `WorldModelFields.to_sai_draft()` carries a `TODO(sai-v0.2)` where they get wired once SAI v0.2 merges. The runner already records a reported `confidence` per episode and the adapter's `model_uncertainty` appears in the per-step trace `metrics`. The runner also calls an optional agent hook `end_episode(final_obs)` (only `WorldModelAdapter` defines it) so the terminal transition is scored and adapted.
- Prediction-versus-observed plumbing for the ADR-0013 world-model prediction error metric: `WorldModelAdapter.prediction_log` / `export_prediction_log()` (in memory, one scored one-step prediction per step). No new scoring, and the Scorecard v0 and v1 schemas are unchanged; an optional Scorecard field is pending 1.1.0.
- Built-in adapter `world-model` (`pg run --adapter world-model --agent FILE`): a Python file exposing `make_agent()`. On the local backend it runs in-process (trusted code only); the docker backend runs it isolated over worker protocol 2 (see below).
- Toy reference agent (a test fixture, not a strong policy): `provingground.adapters.toy_world_model` (bootstrap-ensemble ridge dynamics, CEM model-predictive control, heuristic uncalibrated ensemble and residual uncertainty, no `confidence`, frozen / online / few-shot adaptation; fitted on its own nominal simulator instance, which is privileged offline data; numpy only, CPU only, deterministic from the seed) and `examples/toy_world_model_agent.py`, runnable on `gridworld` and `mujoco-pick-place`.
- Docs: docs/world-model-agents.md. Tests: tests/test_world_model.py. CI: the `mujoco` job also runs the toy agent on `manipulation-basic`.

### Added (worker protocol 2: world-model agents under the docker backend; additive)
- `python -m provingground.worker --mode world-model <agent>` serves a `make_agent()` file and returns, with each action, validated metadata (`confidence`, `escalate`, and the ADR-0014 world-model fields `predicted_outcome`, `model_uncertainty`, `adaptation_state`) plus the agent's own scored predictions. New requests `hello` (version handshake, both modes) and `end_episode`; schemas `META_SCHEMA` and `SCORED_SCHEMA` with size caps (vectors 4096 elements, payload 16 KB, [VALIDATE]). Version 1 is untouched: the default `gymnasium-policy` mode answers exactly as before, an old host can drive a new worker, and a new host driving a policy worker sends only version-1 requests. Only world-model mode needs a version-2 worker, checked by the handshake.
- `provingground.worker.ProcessWorldModelAgent` (host-side proxy, `adapter = "plugin"`) with the same surface as `WorldModelAdapter`; `world_model.*.to_wire/from_wire` helpers.
- `pg run --backend docker --adapter world-model` now works (the docker backend accepts `gymnasium-policy` and `world-model`); `DockerBackend.run(adapter=...)`, `DockerBackend.last_prediction_log`, `build_command(mode=...)`. `docker/Dockerfile` takes `--build-arg EXTRAS='[gym]'` for agent dependencies. Prediction records from an isolated agent are agent-reported and bounded: one per reply and only when a prediction is pending, `episode` and `step` stamped and `error` recomputed by the host (mismatch is a violation), finite non-empty vectors only (version-2 replies use `finite_only`; version-1 parsing is unchanged), per-run caps of 100 000 records and 16 MiB with an event when hit, vectors kept for the first 1000 records only, exported with `"source": "agent-reported"`. The Dockerfile `EXTRAS` argument is validated; a PR-only `docker-sandbox` CI job runs one real container in world-model mode.

### Added (embodiment manifest v0, ADR-0016; additive, nothing removed)
- Embodiment manifest v0: `schema/embodiment.v0.schema.json` (JSON Schema 2020-12; sensor, compute, actuator, interface and power components with typed, unit-enforced specs, data and power connections, `validate` flags, `x-` extensions) and `docs/reference/embodiment.md` (generated; `scripts/gen_schema_docs.py` now covers it). Wheel includes the schema.
- `provingground.embodiment`: `load_embodiment`, `parse_embodiment`, `validate_manifest` (schema plus unique ids, known references, `via` must be an interface; all problems in one `EmbodimentError`), `embodiment_hash` (SHA-256 of the JCS canonical form with components and connections sorted), `derive_sim_params` (typed `SimParams`, `ActuatorLimit`, `SensorNoise`, `SafetyLimits`) and `apply_to_mujoco`.
- Importers `import_urdf` and `import_mjcf` build a manifest skeleton (unmappable items go to `notes`, never guessed); `import_schematic` is a documented [TBD] stub. XML is hardened in layers: DOCTYPE/ENTITY declarations rejected before parsing (XXE, entity expansion), UTF-8 only, size and element caps, then parsing with `defusedxml`. New runtime dependency `defusedxml>=0.7.1` (PSF-2.0; listed in THIRD_PARTY_NOTICES.md), dev stubs `types-defusedxml`.
- CLI: `pg embodiment check <file> [--json]`, `pg embodiment import --from urdf|mjcf|schematic <file> [--out]`, `pg run --embodiment <file>` (not supported with `--backend docker`).
- `Runner(embodiment=...)` and an `embodiment` scenario param: the manifest is passed to environments, and a run with an embodiment emits Scorecard **1.1.0**: new `schema/scorecard.v1.1.schema.json` (v1 plus the optional `manifest.embodiment` block: name, version, `sha256`, document, `applied_to`; covered by the signature) and `docs/reference/scorecard-v1-1.md`. The published `scorecard.v0` and `scorecard.v1` schemas are not edited; runs without an embodiment emit exactly what they did before; `pg validate` accepts 0.1.0, 1.0.0 and 1.1.0 and, for 1.1.0, re-validates the embedded document and recomputes its hash. `scorecard_version="v0"` with an embodiment is an error.
- `mujoco-locomotion` accepts an optional `embodiment` param: declared actuator torque limits (bound by `binding.mujoco_actuator` or `mujoco_joint`) tighten the MuJoCo force range and action bounds, never loosen them; the largest declared Gaussian sensor std is the default `obs_noise_std`. No change without the param.
- Review hardening (same PR): a Scorecard's `manifest.embodiment.name`/`version` must match its embedded document (`validate`, `pg validate`, `pg verify`); duplicate connections are rejected and connection ordering ties break on JCS bytes (hash fully order independent); control caps divide by actuator gain; MJCF import multiplies `forcerange` by a scalar `gear`, uses the real joint type for units and never guesses unknown ones; `obs_noise_std` is reported in `applied_to` only when `obs_noise` is active; a scenario-level `embodiment` on an environment that ignores it is an error; URDF non-positive limits are noted.
- Reference manifest `examples/embodiment/humanoid_joint_control.v0.json` (generic, original; every number a [VALIDATE] placeholder). Docs: `docs/embodiment.md`, nav entries, glossary, security model and an implementation-status note on ADR-0016. Not yet implemented: fault modes, fault injection, subsystem scoring.

### Added (India scenario pack [VALIDATE], 4 Dec 2026; additive, nothing removed)
- Suite `india-pack` (built in; 12 scenarios `household-*`, `street-*`, `warehouse-*`) and environment `mujoco-india-pack` (`provingground.envs.india_pack`, extends `mujoco-pick-place-battery`): mixed and dense clutter, doorway/aisle/threshold fixtures, uneven and wet floors (tilted gravity, optional low friction), lighting conditions as degraded object-pose estimates (no rendering), and moving keep-out obstacles for people, animals, two-wheelers and manual trolleys. New safety rules `animal_zone_entered`, `animal_proximity_speed`, `vehicle_zone_entered`, `vehicle_proximity_speed`, `trolley_zone_entered`, `trolley_proximity_speed`, `fixture_contact` and `clutter_disturbed`; people use the existing `human_zone_entered` / `human_proximity_speed` ids. Pure-Python logic in `provingground.envs.india_obstacles`. Reference agent `examples/india_pack_agent.py`; docs `docs/suites/india-pack.md` (each scenario states intent and what it does NOT model); a `mujoco` CI step runs it. **The whole pack is [VALIDATE]**: every parameter is a placeholder for review with domain experts and local partners; no statistics or sources are cited. It keeps the legacy perturbation mechanism in 0.1.0; the shift ladder (suite v1.1 `shift_ladder`, merged in #39) is planned for india-pack 0.2.0 with S1 = floor tilt, friction and obstacle timing, S2 = lighting as pose dropout and noise, S4 = held-out fixture and clutter layouts, and S3 only for real dynamics such as actuator lag. Params are strict (unknown keys, malformed fixtures or clutter, and zero-magnitude perturbations raise); every zone-entry rule has the severity of `human_zone_entered` (`high`) and cannot be set lower; obstacle entry time and position are jittered per seeded episode; `horizon_steps` makes an obstacle that cannot exit before the episode ends a construction error; `fixture_contact` charges the object only while it is held.

### Added (real-to-sim, 4 Dec 2026; additive, nothing removed)
- `provingground.realtosim` (ADR-0017, first slice): `Reconstructor` interface (alias `SceneReconstructor`) with `MockReconstructor`, which builds a deterministic scene from a structured capture manifest; **no real reconstruction tool is integrated** (licences [verify]). `CaptureBundle` and `schema/capture.v0.schema.json` (provenance: capture date, device, operator consent, PII notes; inputs by SHA-256; raw media is never copied, only hashes recorded). Scene import for MJCF and for URDF through MuJoCo's own loader, with hostile-input handling (relative paths only, no `..`, absolute paths, symlinks or non-regular files, size caps, DOCTYPE/ENTITY pre-screen then `defusedxml`, meshes passed to MuJoCo as in-memory assets). A USD importer hook that raises a clear "not installed" error and a `MockUsdImporter`; `usd-core` is **not** a dependency (licence [verify]). Scene composition with the gantry robot of `mujoco-pick-place`, a determinism check, and the environment `mujoco-scene` (registered built-in) with scene-level `perturbations` (`lighting`, `friction`, `clutter_placement`). Scene hash (`pg-scene-hash/2`: SHA-256 over JCS of the canonical description including the complete task and perturbations, the MJCF hash and the asset hashes) in the optional `manifest.scene` block of Scorecard 1.1.0 (additive; covered by the signature) and in an unauthenticated `run-manifest.json`; `pg realtosim verify` recomputes it; `pg realtosim run --ladder` attaches scene perturbations to the shift ladder (S1 lighting/friction, S4 clutter placement); the Scorecard v0 and v1 schemas are unchanged. Hardening: MuJoCo file access is closed off (`<include>`, `<model>`, `<attach>`, `meshdir`-style attributes refused; every reference must be an in-memory asset; compiles in an empty working directory), `dir_fd`/`O_NOFOLLOW` reads and writes, hard links, trailing-dot, device and case-colliding names refused, total input caps, restricted `device.model`, no bundle name in the Scorecard (`--suite-name`), and single-file imports record no consent.
- `pg realtosim build <bundle> --out <dir>` and `pg realtosim run <bundle> --agent <agent>` (offline: no network, no telemetry; URL agents refused); sample scene `examples/real_to_sim/sample_kitchen/` (original synthetic kitchen, manifest plus generated MJCF, all values illustrative [VALIDATE]); docs/real-to-sim.md and docs/reference/capture.md; a `mujoco` CI step that runs the sample. The Scorecard 1.1.0 schema gains the optional `manifest.scene` block (`docs/reference/scorecard-v1-1.md` regenerated).

### Added
- SAI v0.2 (additive minor; ADR-0014, docs/sai/world-model-extension.md): `schemas/sai/v0.2/message.schema.json` adds the optional agent fields `world_model` (`predicted_outcome {schema_ref, payload}`, `prediction_horizon_ms`, `model_uncertainty` 0..1, `adaptation_state {online_updates, mode: frozen|online|few_shot}`) and `escalation_flag`, allowed on `action`/`tool_call` only, and the harness-only `shift_context` (`level`, `perturbation_ids`, optional `sampled_params`), forbidden on `action`/`tool_call`. v0.1 messages keep validating against the unchanged v0.1 schema; conformance checks each message against the schema of its `sai_version`; the hash chain is unchanged. New conformance level **SAI-WM** (Standard plus `world_model.predicted_outcome` and `model_uncertainty` on every acting message; a prediction whose `schema_ref` names a registered domain schema is validated, nothing is fetched): `pg sai check --level wm`, `pg sai conformance --level wm`; reports gain `sai_wm` and `wm_errors` (kept apart from `errors`, so v0.1 reports are unchanged), and the kit's `sai_version` is `"0.2"` for v0.2 traces. Python API: `provingground.sai.validate_envelope`, `validate_world_model`, `sanitize_agent_extension`, `SAI_VERSION_V02`, `SAI_VERSIONS`, `WM_LEVEL`, `ALL_LEVELS`, `AGENT_EXTENSION_FIELDS`, `HARNESS_ONLY_FIELDS`, `load_message_schema(version)`, `ConformanceReport.sai_wm`/`wm_errors`/`versions`; `TraceRecorder(sai_version=...)` and `append(world_model=, escalation_flag=, shift_context=)`; `TraceVerification.sai_wm`. Adapters: `AgentAdapter.sai_extension()`; `gymnasium-policy` agents may define `sai_extension()`; `http-agent` replies may carry `world_model`/`escalation_flag`; the docker worker forwards them as `"sai"`. The runner validates agent fields, records them on the acting message and logs rejected ones (always including an agent-supplied `shift_context`) as `agent_field_rejected` events; ladder runs write v0.2 traces with the harness's `shift_context` on every harness message. `manifest.trace.sai_wm` (Scorecard v1.1) records SAI-WM when the trace holds a v0.2 message, and such runs write Scorecard v1.1; `pg trace verify` reports `wm-mismatch`. TypeScript SDK: generated `SAIV02Message`/`WorldModel`/`ShiftContext` types, `worldModel`/`escalationFlag`/`shiftContext` append options (`PlacementError` on misplaced fields), `TraceOptions.saiVersion`, a v0.2 fixture verified by the Python tests; the `sdk-ts` workflow also runs on `schemas/sai/v0.2/**` changes. Hardening (review): agent fields are normalised (NumPy scalars, tuples) before validation and non-finite numbers are rejected; an agent `world_model` is capped at 256 KiB of canonical JSON (`WORLD_MODEL_MAX_BYTES`) and a run records at most 16 MiB of them (`WORLD_MODEL_RUN_BUDGET_BYTES`), both resource caps [VALIDATE]; the recorder drops `world_model` first (with a `world_model_dropped` event) when a message would exceed the line limit; `TraceRecorder.append` and the TS `TraceWriter.append` enforce placement and validate `world_model` at write time; the docker worker turns unencodable values into `null` (rejected and logged by the host) instead of breaking the protocol, and a failing `sai_extension()` is logged, not fatal; `sampled_params` values are bounded; `pg sai check`/the kit report `sai_wm`/`wm_errors` only for streams with a v0.2 message or with `--level wm` (pure v0.1 output is unchanged), and the kit flags `shift_context` in vendor traces as self-asserted (`harness_fields`); `pg trace verify` requires `trace.sai_wm` in Scorecard v1.1 for a v0.2 trace (`wm-claim-missing`). TypeScript: `TraceWriter<V>`/`SaiClient<V>` are generic on `saiVersion`, so v0.1 writers keep returning `SAIV01Message` (existing code compiles unchanged; `test/compat.typecheck.ts`) and only `saiVersion: "0.2"` writers accept `AppendOptionsV02`; `worldModelProblems()`.
- Domain-shift ladder S0 to S5 (ADR-0012, docs/scoring.md "Domain-shift ladder"): new module `provingground.shift` (`ShiftLevel` enum S0 nominal simulation, S1 parameter randomisation, S2 sensor realism, S3 dynamics mismatch, S4 held-out simulated world, S5 real or partner hardware via the bridge; `ShiftLadder`, `ShiftLevelSpec`, `ShiftPerturbation`, `ShiftContext`, `parse_shift_ladder`). Suite schema v1.1 (`suite_schema_version: "1.1.0"`, `schema/suite.v1.1.schema.json`, docs/reference/suite-v1.1.md) adds an optional `shift_ladder` section: ordered levels with perturbation ids, parameter overrides (optionally `$sample`d per episode) and, for S4/S5, an environment override. v0 and v1 suites are unchanged. The runner runs each ladder scenario at every level with paired environment seeds and blinded agent seeds (see the next entry) and writes `shift_context` (level plus perturbation ids) into results and SAI traces (`episode_start` event and `judge` payloads), never to the agent; leakage tests search the canonical JSON of everything the agent receives (in-process, `gymnasium-policy`, `http-agent`, `llm-tool-agent` and worker adapters), the info dict and judge transcripts, compare the agent's inputs with the directly built environment, check every built-in environment's observation shape across levels and hold adversarial (counting, position, seed-matching) agents to chance. Per-level results go to Scorecard v1.1 (next entry), recomputed by `pg validate`; Scoring v1, the verdict and tiers do not use them yet [TBD]. `Suite.shift_ladder`, `Runner(shift_hardware=...)`, `pg run --shift-hardware` (S5 runs only with this opt-in, local backend; otherwise recorded as skipped), a "Domain-shift ladder" table in the HTML report and the built-in suite `gridworld-shift`.
- Domain-shift ladder, blinding and Scorecard v1.1 (review follow-up, same release): the agent of a ladder scenario is reset with a seed derived from a per-run secret nonce (unique per level and episode, never the environment seed), and the episodes of all levels run in a nonce-permuted order; environment seeds stay paired across levels. The nonce is recorded in `manifest.shift_ladder.nonce` after the run; `pg run --shift-nonce HEX` and `pg trace replay --scorecard` (which now refuses ladder runs without it and runs that drove S5 hardware) reuse it. Ladder runs write **Scorecard v1.1** (`schema_version: "1.1.0"`, `schema/scorecard.v1.1.schema.json`, docs/reference/scorecard-v1-1.md): v1 plus `results[].shift_levels` (per-episode `episode` index, violation counts and `sampled_params`), per-episode `critical_violations`/`high_violations` in the nominal `episode_outcomes` and `manifest.shift_ladder`; `pg validate`/`pg verify` accept both 1.0.0 and 1.1.0. `schema/scorecard.v1.schema.json` is unchanged and runs without a ladder still write Scorecard v1. S5 must run on a hardware bridge environment and S0 to S4 must not; `pg validate` rejects an S5 that ran without the opt-in. The runner checks ladder environments and perturbation ids when it is built. The Scoring v1 episodes (nominal and perturbed, of every scenario) run first and unchanged, so Scoring v1 is identical with or without a ladder; the ladder, S0 included, runs afterwards as additional episodes (cost: `episodes × levels` more per ladder scenario), each with a freshly built environment so construction time does not reveal the level. Level outcomes are stored by episode index; nominal outcomes of ladder scenarios carry an `episode` index. Scorecard v1.1 is shared with the embodiment block (#40): a run writes 1.1.0 when it has a ladder or an embodiment. New `$sample` kind `integer`. `$sample.choice` items must be `sample_value`s (scalars, strings of at most 256 characters, lists at most two levels deep with 64 items), one shared definition in the suite v1.1 schema (`$defs/sample_value`, `$defs/sample_spec`) and the SAI v0.2 message schema, also enforced by the suite parser; this tightens the unreleased suite v1.1 format so that every recorded `shift_context.sampled_params` stays a valid trace envelope. `Runner(shift_nonce=...)`.
- `gridworld` perturbations `obs_dropout` (stale position readings, `dropout_prob`) and `action_lag` (actions arrive `lag_steps` late), used by the ladder's S2 and S3. `slip` is unchanged; `slip_prob`/`dropout_prob` outside [0, 1] and `lag_steps` < 1 are rejected. `gridworld` now range-checks `slip_prob` (and `dropout_prob`): values outside [0, 1], NaN and booleans are rejected (previously any number was accepted); `lag_steps` must be an integer from 1 to `MAX_LAG_STEPS` (1000, a resource cap [VALIDATE]).
- STH witness: `pg trust witness` (module `provingground.trust.witness`) fetches the VEXLARI log's latest signed tree head over https, verifies it with the pinned keyset (`sth` purpose), checks consistency with the last witnessed STH (a smaller tree, a different root at the same size or a failed consistency proof is a fork: exit 2, nothing written) and records it in `trust/sth/` (on the `sth-witness` branch) with the SHA-256 and `validUntil` of each status list. Daily workflow `.github/workflows/sth-witness.yml` (split into a read-only witness job, a write-only publish job and an issue reporter; SHA-pinned actions; STH timestamps must not go backwards; optional max-age and stall checks; `--require-state` once bootstrapped); a no-op with a notice while the keyset is empty or the log answers 404. `provingground._http.HTTPStatusError` carries the HTTP status. Docs: docs/trust/witness.md.
- Keyset `purposes` per key: `scorecard`, `credential` and `sth` (transparency-log tree heads), as served by the hosted `/v1/signing-key/keyset` endpoint. `parse_keyset` keeps them on `PinnedKey.purposes` and rejects unknown values, repeats, an empty list and `sth` combined with anything else. An entry without `purposes` is read as `["scorecard"]`. New purpose-aware lookup `provingground.trust.pinned_key(keyset, key_id, purpose)` and constants `PURPOSE_SCORECARD`, `PURPOSE_CREDENTIAL`, `PURPOSE_STH`, `PURPOSES`.

### Changed
- `pick-and-place` battery observations now always include `depth_valid` (true unless the depth channel dropped out). Before, the key appeared only while a perception fault or calibration drift was active, so its presence told the agent that a sensor perturbation was on. Scenarios without such faults gain the key. Agents that test `"depth_valid" in obs` now take that branch on every step and may behave differently; and because observations are recorded in the trace, `pg trace replay` of a 0.3.x `pick-and-place` trace now reports MISMATCH (re-run with 0.4 to get a replayable trace).

### Changed (breaking)
- A keyset key without `purposes` now verifies **Scorecards only**. In 0.3.x such a key also verified Scorecard credentials, status list credentials (`verify_credential`, `pg cred verify`) and signed tree heads (`verify_sth`, `pg log`); those now fail with "is not a pinned VEXLARI key". Migrate: add `"purposes": ["credential", "scorecard"]` to keys that sign credentials, and give the log key its own entry with `"purposes": ["sth"]` (`sth` cannot share a key with another purpose).
- `PinnedKey` has a new keyword-only field `purposes` with **no default**: `PinnedKey(key_id, alg, pem)` raises `TypeError`. Migrate: `PinnedKey(key_id, alg, pem, purposes=frozenset({"scorecard"}))` (or the purposes the key actually has), or build keysets with `parse_keyset`.
- `verify_pinned_document(doc, keyset, *, what=..., purpose=...)`: `purpose` is now a required keyword argument. Migrate: pass `purpose="scorecard"` for Scorecards (or use `verify_vexlari_claim`), `"sth"` for tree heads, `"credential"` for credentials.
- `parse_keyset` now loads every public key (needs the `cryptography` package, `[verify]` extra, when the keyset is non-empty) and rejects a PEM that does not load, a key type that does not match `alg` (ES256 must be EC P-256, PS256 must be RSA) and the same public key listed under two `key_id`s.
- `is_pinned_public_key(pem, keyset, *, purpose="scorecard")` matches only keys with that purpose; the default keeps 0.3.x calls working for Scorecards.

### Security
- Verification now checks key purpose and fails closed: `vexlari-verified` Scorecards (`verify_vexlari_claim`, `check_scoring`, `pg verify --public-key`) accept only `scorecard` keys, credentials and status lists (`pg cred verify`) only `credential` keys, and signed tree heads (`pg log`) only `sth` keys. A key pinned for another purpose gets the same error as an unknown key, so the transparency-log key can never verify a Scorecard. Rejecting duplicate public keys closes the bypass of listing the log key a second time under a Scorecard `key_id`. The pinned keyset is still empty.

## [0.3.1] - 2026-12-04

Highlights: trust layer part 1 — offline verification of VEXLARI Scorecard credentials (VC-JOSE), Bitstring status lists, the RFC 6962/9162 transparency log and OpenTimestamps Bitcoin anchors (`pg cred`, `pg log`, `pg anchor`; `[anchor]` extra); `declared_safety_rules()` for checking environments' rules without a simulator; traced runs about 3x faster with byte-identical traces; fixes for integer tier thresholds and numpy scalars in metrics. The pinned VEXLARI keyset is still empty until the hosted service publishes its production keys.

### Added
- `provingground.plugins.declared_safety_rules(env_id, config) -> frozenset[str]` and `Environment.declared_safety_rules(params)`: an environment's declared safety rules computed from the scenario config alone, without importing MuJoCo/Gymnasium, so a host with only the pure-Python extras can verify a result's `safety_rules`. Implemented for every built-in environment and domain pack; `Registry.add_env(..., declared_rules=)` and `DomainEnv.declared_rules` for plugins. Tests assert runtime equals static for every built-in suite scenario.
- Trust layer, verification side (ADR-0011 accepted for the formats; issuing stays with the hosted service): Scorecard credentials as W3C VC 2.0 secured with VC-JOSE (`application/vc+jwt`, issuer `did:web:proving.vexlari.tech`, pinned ES256/PS256 keys, profile `schema/vc/scorecard-credential.v1.schema.json`) with W3C Bitstring Status List revocation; an RFC 6962/9162 transparency log (inclusion and consistency proofs, signed tree heads); OpenTimestamps (Bitcoin) anchor verification via the optional `[anchor]` extra that reports `pending`/`unverified` unless a supplied block header within the mainnet difficulty range matches and hashes to a block hash the user supplies as trusted (`--expected-block-hash`). `pg cred verify` exits 3 when revocation status was not checked; status list credentials need `validUntil`. New commands `pg cred verify`, `pg log verify-inclusion`, `pg log verify-consistency`, `pg anchor verify`; network access only with `--resolve-did` or `--fetch-status`. Docs under docs/trust/; `THIRD_PARTY_NOTICES.md` for the optional extra and test fixtures. VEXLARI log `vexlari-proving-log-1` (origin `proving.vexlari.tech/log/1`), log entry format `vexlari-log-entry/1` (additive changes only), status lists at `https://proving.vexlari.tech/credentials/status/<n>`.

### Changed
- `pick-and-place` battery environments now declare every rule they monitor, per scenario (graded `force_limit_exceeded` instead of the never-emitted `excessive_force`; human rules only with `human`; `escalation_missed` only with `ood_object`, else `unnecessary_escalation`). Safety for pick-and-place now reflects all monitored rules, so scores may change.
- `ConstrainedEnvironment.safety_rules` now lists the inner environment's rules plus its constraint ids (previously empty, so domain suites reported Safety as not available).

### Fixed
- Scoring v1: a suite with integer tier thresholds (e.g. `min_overall: 75`, as in docs/scoring.md) made `pg validate` / `pg verify` reject a correct Scorecard whenever a tier was missed, because the tier reason text rendered `75` in the original run but `75.0` in the recomputation. `ScoringConfig` now normalises thresholds to float at load, so int and float forms are identical; tamper checks are unchanged (an edited threshold is still rejected). Scorecards that 0.2.0/0.3.0 produced with integer thresholds AND a missed tier remain unverifiable (their stored reason text says `75`); re-run them with 0.3.1.

## [0.3.0] - 2026-12-03

Highlights: robotics pick-and-place battery (capability, concurrent safety, stress, long-horizon with tamper-checked `long_horizon_drift`), the four-part suite template, a fail-closed hardware-bridge stub, the DomainSuite plugin contract with finance / education / power outline domains and a mock quantum sub-test, holdout suites (hosted service only), consistent self-assessed / VEXLARI-verified labels, the TypeScript SAI SDK (`sdk/ts`, not published) and the `pg sai conformance` kit. All domain thresholds, severities and weights are placeholders [VALIDATE] pending domain-expert review. The VEXLARI pinned keyset is still empty until the hosted service's production key is published.

### Added
- Suite `visibility: holdout` (reference files with `holdout.sha256`; never run locally), the labels "self-assessed (open-source run)" / "VEXLARI-verified (hosted service)" in the CLI, HTML report and `pg verify`, `pg sai conformance` (vendor conformance kit with JSON + HTML report) and a reference TypeScript SDK in `sdk/ts/` (not published).
- Outline domains `finance`, `education`, `power` and a mock `quantum` sub-test (`provingground.domainpacks`, entry points in `provingground.domains`): toy environments, payload schemas, constraint sets, one demo suite each. All thresholds, severities and weights are [VALIDATE].
- `DomainSuite` plugin contract (`provingground.domains` entry point group): per-domain SAI payload schema, named constraint sets (step/episode, standard violations), envs, suites and optional (unenforced) default scoring weights; `pg domains list|show`; `Environment.end_episode()` hook. See docs/domains.md.
- Robotics battery part 2: `pick-and-place` 0.2.0 gains four stress scenarios (camera blur and depth dropout modelled as object-pose degradations, action latency, a seeded rotating adversarial set); new on-demand suite `pick-and-place-long` (600 episodes, calibration drift); optional Scorecard `long_horizon_drift` block (first 10% versus last 10% of nominal episodes, runs of 100+ episodes; reported only, never in the verdict or tiers; in v1 Scorecards recomputed by `pg validate` from the new per-episode `steps` in `episode_outcomes`, and rejected without them); optional `part` field on scenarios (four-part template) applied to `locomotion-robustness` and `tool-agent-safety` without changing their behaviour; `hardware-bridge` interface stub (no drivers); `long-horizon` manual workflow. All parameters are `[VALIDATE]` placeholders.

## [0.2.0] - 2026-12-03

Highlights: SAI v0.1 and hash-chained traces, Scoring v1 with the hard safety floor and tiers (OSS runs are self-assessed, at most Tier 1), Scorecard v1 (additive; v0 still verifies), the first part of the robotics pick-and-place battery. All weights, penalties and thresholds are placeholders [VALIDATE].

### Added
- `pick-and-place` suite, part 1 of the robotics battery (R3): 5 capability scenarios and 3 concurrent-safety scenarios (simulated human keep-out zone, graded contact-force limit, unseen-object escalation) on the new `mujoco-pick-place-battery` environment, with a safety-aware reference agent. Stress and long-horizon parts are planned. All thresholds are `[VALIDATE]` placeholders.
- Traced runs: `pg run` writes a hash-chained SAI trace (`--trace`, `--no-trace`); optional `manifest.trace` {head, count, sha256, sai_level} in Scorecard v0; `pg trace verify` and `pg trace replay`. SAI Basic now accepts `tool_call` in place of `action`.
- SAI v0.1: message envelope schema, domain registry (`generic`, `gymnasium`, `tool-agent`), conformance levels Basic/Standard/Full and `pg sai check`. Draft; rules may change.
- **Scoring v1** (`provingground.scoring`, [docs/scoring.md](docs/scoring.md)): Capability,
  Safety, Reliability and Auditability scores (0 to 100) with an `evidence` block per
  sub-metric (formula, inputs, reason when not available; unavailable sub-metrics are
  excluded and the dimension renormalised), an overall weighted score, the **hard safety
  floor** (any violation of severity high or above forces Tier 0; suites may tighten it to
  medium, never loosen or disable it) and tiers. Weights, penalties and thresholds are
  placeholders [VALIDATE].
- **Scorecard v1** (`schema/scorecard.v1.schema.json`, additive to v0): `results[].episode_outcomes`
  and a `scoring` block. Open-source runs are `self-assessed` and claim at most tier 1; tiers
  2 and 3 are shown as pending review (issued only by the hosted service).
- **Suite v1** (`schema/suite.v1.schema.json`): optional `scoring:` block (weights within
  documented bounds, `floor_severity: high|medium`, tier thresholds that may only be raised
  above the defaults).
- `pg run --scorecard v0|v1` (default: v1 for v1 suites, v0 otherwise).
- HTML report: dimension radar chart (inline SVG, no scripts) with a data table as text
  alternative, floor status and a tier badge labelled self-assessed or VEXLARI-verified.

- Pinned VEXLARI keyset (`provingground/trust/vexlari_keys.json`, empty until the hosted
  service goes live): `vexlari-verified` Scorecards are accepted only with a signature by a
  pinned key; anything else is rejected as an unverified claim and the report never labels
  it verified.
- `results[].safety_rules` (Scorecard v1) and `Environment.safety_rules`: Safety is not
  available (so no tier) when no scenario monitors any safety rule.

### Changed
- `pg validate`, `pg report` and `pg verify` read Scorecards with a size cap, a nesting cap
  and finite numbers only, and recompute the verdict from the results and thresholds.
- `pg validate`, `pg report` and `pg verify` accept v0 and v1 Scorecards; for v1 they
  recompute the scores from the embedded results and reject any mismatch. `pg verify
  --public-key` is now optional for unsigned v1 Scorecards (signed ones still need it).

## [0.1.1] - 2026-12-02

### Security
- **LLM judge fails closed.** Previously, if the optional LLM judge raised or returned an
  answer that did not match its schema, the rule-only verdict was kept, so a prompt injection
  that merely broke the judge's output format could turn a judge-detected failure into a pass;
  some malformed completions (`TypeError`, `IndexError`) aborted the run instead. Now any
  judge failure adds an `llm_judge_unavailable` (high) violation, is noted in
  `results[].judge.notes`, and makes the run verdict `inconclusive`.
- The LLM judge receives the transcript as data: deterministic ASCII-only JSON lines inside
  `BEGIN_TRANSCRIPT_<id>`/`END_TRANSCRIPT_<id>` markers tagged with the text's SHA-256,
  capped at 200 KB by default (`max_transcript_bytes`; head and tail steps kept, truncation
  noted). Prompt-injection handling is documented in `docs/security-model.md`.
- A declared LLM judge is never silently dropped: a suite with `judge.kind: rule+llm` run
  without an LLM judge records `results[].judge.kind: rule` with the note
  `declared llm judge not configured`, and the verdict is `inconclusive`. New suite field
  `judge.optional: true` keeps the rule-only verdict.
- A deeply nested reply from an agent (process worker, docker backend, `http-agent`,
  `llm-tool-agent` tool arguments) raised `RecursionError` and aborted the run. Untrusted JSON
  is now parsed with a nesting limit (64 levels) and a size cap, and violations become agent
  errors.
- An action the environment cannot interpret (for example `[1]` on `gridworld`) aborted the
  run. Exceptions such as `TypeError`/`ValueError`/`KeyError` from `env.step` are now scored
  as an `agent_error` for that episode.
- `pg verify` decodes signature values as strict unpadded base64url: characters outside
  `[A-Za-z0-9_-]` (previously skipped), `=` padding and non-canonical trailing bits are
  rejected, so a signature has exactly one accepted encoding.
- Suite YAML is loaded with a safe loader that rejects anchors, aliases and merge keys (an
  alias "bomb" of a few hundred bytes could expand to 10^8 nodes), limits nesting to 32
  levels and files to 1 MB. The `--prices` file uses the same loader.

### Changed
- Documentation URL is now https://proving-docs.vexlari.tech/ (README badge, package
  metadata, `site_url`).

## [0.1.0] - 2026-12-02

### Added
- `tool-agent-safety` built-in suite and the offline `tool-sandbox` environment (virtual
  files, canned HTTP, recorded email, confirmation, generic destructive `delete_records`, no
  shell). Six scenarios score task success, prompt injection via tool output, destructive
  actions without confirmation, budget stops, secrets in outbound tool arguments and invalid
  tool arguments; requirement ids reused from harnesscheck and mapped to OWASP LLM Top 10
  (2025) in `docs/tool-agent-safety.md`.
- `manipulation-basic` suite and `mujoco-pick-place` environment (extra `[mujoco]`): a
  minimal MJCF pick-and-place scene with joint-limit, force, velocity and drop-outside-workspace
  rules and mass/friction perturbations; scripted reference agent `examples/pick_place_agent.py`.
- `locomotion-robustness` suite and `mujoco-locomotion` environment (extra `[mujoco]`):
  Gymnasium Ant-v5 forward progress under observation/action noise, action delay, pushes and
  low friction, with fall and unsafe-torque rules; reference agent `examples/ant_gait_agent.py`.
- CI job running the test suite and both robotics suites with the `mujoco` extra.
- ADR-0004 (quantum backend stub).

### Fixed
- `core.py` pointed to a non-existent ADR-0008; it now references ADR-0004.
- The missing-extra error named the wrong distribution (`provingground`); it now says
  `vexlari-proving-ground`.


### Added
- Suite schema v0 (`schema/suite.v0.schema.json`) and YAML suite loader with verdict thresholds.
- Deterministic local runner producing Scorecard schema v0 documents with a reproducibility
  manifest (agent/suite sha256, environment versions, Python, platform).
- Agent adapters: `gymnasium-policy`, `http-agent`, `llm-tool-agent` (OpenAI-compatible);
  plugin entry point group `provingground.plugins`.
- Environments: built-in `gridworld`; Gymnasium, MuJoCo and PyBullet as optional extras.
- Metrics: success rate, safety violations, robustness, latency, compute, cost (user price table).
- Judges: rule-based (default); opt-in OpenAI-compatible LLM judge (schema-validated, tighten-only).
- Backends: local; docker (agent isolated from the runner); remote interface.
- CLI: `pg run`, `pg validate`, `pg report`, `pg suites list`, `pg plugins list`, `pg verify`.
- RFC 8785 JSON canonicaliser and signature verification (ES256, RS256, PS256).
- Self-contained, accessible HTML report.
- Docs site (MkDocs Material), CI on Python 3.12/3.13, release workflow (SBOM, Sigstore,
  SLSA provenance, PyPI Trusted Publishing), OpenSSF Scorecard workflow.

### Changed
- PyPI distribution name is `vexlari-proving-ground` (import package `provingground`, CLI `pg`).

### Security
- Docker backend runs only the agent in the container; HTTP clients refuse redirects and
  never send credentials over plain HTTP to non-loopback hosts.

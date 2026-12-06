# ADR-0026: Alternative open reference robot candidates

- Status: Proposed
- Date: 2026-12-05

## Context
[ADR-0025](0025-reference-robot-candidate-microduck.md) found that the first candidate reference robot cannot be used in our
Apache-2.0 repository or the commercial hosted service, because its collision meshes are
CC BY-NC-SA 4.0. Only a mock reference policy ships. The founder approved evaluating other
openly licensed biped or humanoid robots that come with a trained locomotion policy. The rule
is unchanged: open or openly licensed models only, verified.

What was checked on 5 Dec 2026:
- Repositories were cloned read-only into a separate directory outside this repository.
- No third-party code was run, and no weights were loaded or deserialised.
- Weight files were hashed with `sha256sum`, and their archive member names were listed with
  `zipfile` without extracting them. Nothing was added to this repository.
- Licences were read from the `LICENSE`/`LICENCE` files at the pinned commits, and from the
  README licence sections where these add terms.

[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) at
`526cc497b73413ecd990200b926be9357c6e6b26` (2026-12-03) gives each model its own `LICENSE`,
and these differ. The policies themselves come from separate projects.

"MuJoCo 4.1" below means the MuJoCo version our CI resolves today. `pyproject.toml` on main
does not pin MuJoCo; it only requires `gymnasium[mujoco]>=1.0`. CI installs from `uv.lock`
(`uv sync`), which locks `mujoco` 4.1.0 and `gymnasium` 1.4.0 as of 5 Dec 2026. A lock
update, or a pip install without the lock, may resolve a different version.

### Candidate A: Booster T1 (Booster Robotics)

| Artefact | Pin | Licence |
|---|---|---|
| Menagerie model `booster_t1` (MJCF and meshes) | Menagerie `98a70c569c4c1b6da467a20012f766ee1f8dc521` (last change to the directory, 2026-11-02) | Apache-2.0 (`booster_t1/LICENSE`). The README says it is derived from `booster_gym`'s `T1_serial.urdf` |
| Training and deploy code, robot files `resources/T1/T1_locomotion.{urdf,xml}` and STL meshes | [BoosterRobotics/booster_gym](https://github.com/BoosterRobotics/booster_gym) `da396a06d6eed99e2de72d7749c48ee8748950f9` (2025-12-23) | Apache-2.0. The `LICENSE` is the Apache header with a filled-in copyright line, "Booster Robotics Technology Co., Ltd", which is why GitHub reports `NOASSERTION`. No separate mesh licence was found, so the repository licence is taken to cover the meshes **[verify]** |
| Weights `deploy/models/T1.pt` | same commit; sha256 `697cac61dbed2e76f25519c97ceb686f244d065dabf7d5d7ca386573143d215b` | Apache-2.0 (repository licence; no separate weights licence) **[verify]** |

Technical fit:
- **Policy shape:** `deploy/configs/T1.yaml` gives 47 observations and 12 actions (legs),
  with `decimation: 10` at `dt: 0.002` (50 Hz) and a gait clock (`gait_frequency`). This fits
  `ReferencePolicySpec` (`obs_len`, `action_len`, `control_hz`).
- **Weights format:** the archive member names show a TorchScript archive (`T1/code/...`,
  `data.pkl`), so running it needs `torch`. Loading a TorchScript or pickle file from a third
  party is code execution, so it must only happen in a sandbox (for example a one-time ONNX
  export there) **[verify]**.
- **Robot model:** the MuJoCo test in `booster_gym` uses `T1_locomotion.xml` (`envs/T1.yaml`),
  not the Menagerie `T1_serial`-based model. Which body the policy needs is **[verify]**.
- **MuJoCo version:** `booster_gym` does not pin MuJoCo. Whether the model loads on MuJoCo
  4.1 (the CI-resolved version, see Context) is **[verify]**.

### Candidate B: Unitree G1, 12-DoF legs (Unitree Robotics)

| Artefact | Pin | Licence |
|---|---|---|
| Menagerie model `unitree_g1` | Menagerie `98a70c569c4c1b6da467a20012f766ee1f8dc521` | BSD-3-Clause, "Copyright (c) 2016-2023 HangZhou YuShu TECHNOLOGY CO.,LTD." |
| Code, MJCF `resources/robots/g1_description/g1_12dof.xml` and meshes | [unitreerobotics/unitree_rl_gym](https://github.com/unitreerobotics/unitree_rl_gym) `276801e46c5d433564f24658bac64f254b7d2d4b` (2025-07-25) | BSD-3-Clause (repository `LICENSE`, `setup.py`). `legged_gym/LICENSE` is BSD-3-Clause (ETH Zurich, NVIDIA). No separate mesh licence was found **[verify]** |
| Weights `deploy/pre_train/g1/motion.pt` | same commit; sha256 `cf668f75b90d1abf73d2b87612a6e76bccc61ff7e083b63582d3f6aaa3c1759d` | BSD-3-Clause (repository licence) **[verify]** |

Technical fit:
- **Policy shape:** `deploy/deploy_mujoco/configs/g1.yaml` gives 47 observations and 12
  actions at 50 Hz (`simulation_dt` 0.002, `control_decimation` 10). The observation is
  angular velocity, gravity, command, joint positions and velocities, the last action and a
  gait phase.
- **Weights format:** the archive names a module `policy_lstm_1`, so it looks recurrent. The
  wrapper's `reset(seed)` would have to clear its hidden state. It is TorchScript and needs
  `torch`, with the same sandbox caveat as candidate A.
- **MuJoCo version:** `setup.py` pins `mujoco==3.2.3`. Compatibility with MuJoCo 4.1 (the
  CI-resolved version, see Context) is
  **[verify]**.
- **Licence:** BSD-3-Clause clause 3 forbids using Unitree's name to endorse or promote
  derived products.

### Candidate C: Berkeley Humanoid Lite, biped (UC Berkeley Hybrid Robotics)

| Artefact | Pin | Licence |
|---|---|---|
| Code | [HybridRobotics/Berkeley-Humanoid-Lite](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite) `984741a3623c93b0583ccfdc479f1f8b1c4d900e` (2026-03-10) | MIT (`LICENCE`). The README says "other assets" are CC BY-SA 4.0 |
| MJCF `data/robots/berkeley_humanoid/berkeley_humanoid_lite/mjcf/bhl_biped_scene.xml` and meshes | submodule [HybridRobotics/Berkeley-Humanoid-Lite-Assets](https://github.com/HybridRobotics/Berkeley-Humanoid-Lite-Assets) `fc90fedd008b1e56a22e3c5221548d6b24f49707` | CC BY-SA 4.0 (`LICENCE`) |
| Weights `checkpoints/policy_biped_50hz.onnx` | main repo, same commit; sha256 `f8f0ea631fcc539062f7afc68fe6e3827fbd4f0c21f965488b24282258967993` | Unclear: MIT if they count as code, CC BY-SA 4.0 if they count as "other assets" **[verify]** |

Technical fit:
- **Policy shape:** `configs/policy_biped_50hz.yaml` gives 45 observations, 12 actions,
  `policy_dt` 0.02 (50 Hz) and `action_scale` 0.25.
- **Weights format:** ONNX, which needs only `onnxruntime`. It is the safest format of the
  three: a graph, not pickled code.
- **MuJoCo version:** not pinned (`requirements.txt`). Compatibility with MuJoCo 4.1 (the
  CI-resolved version, see Context) is
  **[verify]**.
- **Licence:** CC BY-SA 4.0 allows commercial use but requires attribution and ShareAlike for
  adaptations. We could not relicense the assets into this Apache-2.0 package. Downloading
  them unmodified at runtime with attribution looks allowed for the hosted service
  **[verify]** (counsel).

### Also looked at, not shortlisted
- **ToddlerBot** (Menagerie `toddlerbot_2xc`, MIT; [hshi74/toddlerbot](https://github.com/hshi74/toddlerbot) MIT at `6258f95d23d86c02f01e6d3e6763a9986c2cf8ec`): no trained policy weights were found in the repository tree. Where its checkpoints are published, and under what licence, is **[verify]**.
- **MuJoCo Playground** ([google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground), Apache-2.0, `1cd954fb9d7b9f26ed730d110787b270ac39ddef`): it has training environments for Menagerie humanoids, but we found no published pretrained checkpoints **[verify]**. Training our own would need a GPU and is out of scope (ADR-0019).
- **Menagerie `berkeley_humanoid`** (BSD-3-Clause): this is a different robot from Berkeley Humanoid Lite, and no policy for it was found **[verify]**.
- **Unitree H1 / H1-2**: weights exist in `unitree_rl_gym`, under the same terms as candidate B. G1 is the shortlisted Unitree option.

## Comparison

| | A: Booster T1 | B: Unitree G1 (12-DoF) | C: Berkeley Humanoid Lite |
|---|---|---|---|
| Model and mesh licence | Apache-2.0 (Menagerie and `booster_gym`) | BSD-3-Clause | CC BY-SA 4.0 |
| Weights licence | Apache-2.0 (repository) [verify] | BSD-3-Clause (repository) [verify] | MIT or CC BY-SA 4.0 [verify] |
| Vendoring in our Apache-2.0 repo | allowed with licence and attribution (and any NOTICE; `booster_gym` has none) | allowed with notice | assets: no (ShareAlike); runtime download only |
| Hosted commercial use | allowed [verify] | allowed [verify] | allowed with attribution [verify] |
| Observations / actions / rate | 47 / 12 / 50 Hz | 47 / 12 / 50 Hz | 45 / 12 / 50 Hz |
| Fits `ReferencePolicySpec` | yes | yes (recurrent, so state is cleared in `reset`) | yes |
| Weights format | TorchScript | TorchScript (LSTM) | ONNX |
| Runtime dependencies | `mujoco`, `torch` (or a sandboxed ONNX export [verify]) | `mujoco`, `torch` (or a sandboxed ONNX export [verify]) | `mujoco`, `onnxruntime` |
| Upstream MuJoCo pin | none | 3.2.3 | none |
| MuJoCo 4.1 (CI-resolved, see Context) | [verify] | [verify] | [verify] |
| Main open question | which MJCF the policy was trained on | the `torch` dependency, and the endorsement clause | the weights licence, and ShareAlike assets |

None of the policies was run, so whether any of them walks in our MuJoCo build is unknown
**[verify]**. Runtime on CPU in CI is also not measured **[TBD]**.

## Decision (proposed)
1. **Recommend candidate A (Booster T1) for a spike.** It is the only shortlisted option where
   the model, the meshes and the weights are under the repository's Apache-2.0 licence, the
   same licence as this repository (there is no separate mesh or weights licence)
   **[verify]**. Before any code, the spike must:
   - confirm which MJCF the policy was trained on;
   - load that MJCF on MuJoCo 4.1 (the CI-resolved version);
   - export the TorchScript policy to ONNX inside a sandbox, so neither CI nor users load
     pickled code;
   - check trademark wording.
2. **Candidate C is the fallback** if A fails the spike. Its ONNX weights are the easiest to
   run safely, but it needs counsel on the weights licence and a runtime-download-only path for
   the CC BY-SA assets.
3. **Candidate B is third.** Its licence is fine, but it is recurrent, depends on `torch`,
   pins an older MuJoCo, and carries a no-endorsement clause.
4. Whichever is chosen follows ADR-0025 decision 4:
   - an optional extra;
   - a pinned URL plus sha256, failing closed;
   - no vendoring unless the licence allows it, and then with notices;
   - a neutral name in code;
   - CI that passes without the extra.

   Until then the mock stays.
5. No assets or dependencies are added by this ADR.

## Alternatives considered
- **Wait for Pollen Robotics** to provide an open collision model (the ADR-0025 outreach):
  this can run in parallel. It is not a reason to block.
- **Train our own policy on a permissive model:** needs a GPU and funding; deferred (ADR-0019).
- **Several references at once:** more coverage, but more licence and maintenance work. Start
  with one.

## Consequences
- The founder chooses whether to start a spike on A [TBD]. Counsel questions are marked
  [verify].
- Upstream repositories can change, so the pins and hashes above must be re-checked when work
  starts.
- Mentioning a vendor's robot does not imply endorsement. Code and docs use neutral names.

## Amendment 1 (5 Dec 2026): candidate A spike, partial findings

The founder approved a spike on candidate A on 5 Dec 2026. Its rules:
- third-party code and weights are loaded only inside `docker run --rm --network none`,
  running as a non-root user with only the pinned, sha256-verified files mounted read-only;
- no weights, meshes or new runtime dependencies go into the repository;
- no adapter code yet.

Pins used: booster_gym `da396a06d6eed99e2de72d7749c48ee8748950f9` and Menagerie
`526cc497b73413ecd990200b926be9357c6e6b26`. The sha256 of each file read:

| File | sha256 |
|---|---|
| `deploy/models/T1.pt` | `697cac61dbed2e76f25519c97ceb686f244d065dabf7d5d7ca386573143d215b` |
| `resources/T1/T1_locomotion.xml` | `ac435ff179b1393294d41ee5dbc3d1161a6b9032e0a53fe2f4d693402dd4db36` |
| `envs/T1.yaml` | `9588982f4f8b460b151240e0012d0001b6e0024b132050f44acad2dd312bf60a` |
| `deploy/configs/T1.yaml` | `08382a8ac111c0a1f9ca26fa0801675ebb0c642ad03c027431f9c632558b6b41` |
| Menagerie `booster_t1/t1.xml` | `10fb8b71033e485504c6a5006c3dbab4657a162554e4c0579b762037dd8f6c37` |

### Status of each step

| Step | Status |
|---|---|
| 1. Which robot model the policy was trained on | done, from reading configs and XML as text |
| 2. Load on MuJoCo 4.1.0 | done, for the MJCF data files only |
| 3. Export `T1.pt` to ONNX in the sandbox | **blocked**: no container runtime on the build VM (see below) |
| 4. Closed-loop sanity check (does it stand and walk) | **blocked** on step 3 |
| 5. Draft of how it plugs into `ReferencePolicySpec` / `ReferencePolicyAgent` | done, as text below |

**Why steps 3 and 4 are blocked:**
- The build VM has no `docker` and no other container tool (`podman`, `bwrap`, `nsjail` and
  `firejail` are absent).
- Unprivileged user namespaces are denied (`unshare --user` fails with "Operation not
  permitted").
- So **no TorchScript or pickle file was loaded and nothing was exported**. The ONNX sha256 and
  opset, and whether the policy stands or walks, are **[TBD]**.
- Unblocking needs one of these, a founder or ops decision **[TBD]**:
  - Docker installed on a build host;
  - a separate disposable host;
  - a CI job that runs the container.

### Step 1: which robot model the policy was trained on
- Training runs in Isaac Gym on `resources/T1/T1_locomotion.urdf` (`envs/T1.yaml`
  `asset.file`). The repository's MuJoCo sim-to-sim check uses `resources/T1/T1_locomotion.xml`
  (`asset.mujoco_file`, `play_mujoco.py`). So the matching MuJoCo body is
  **`T1_locomotion.xml`, not the Menagerie model**. Isaac Gym is needed only for training, not
  for inference, and is not used or redistributed here.
- Differences, read from the XML and from the models compiled by MuJoCo 4.1.0:

| | `T1_locomotion.xml` (booster_gym) | Menagerie `booster_t1/t1.xml` |
|---|---|---|
| Joints | free joint + 12 leg hinges (`nq` 19, `nv` 18) | free joint + 23 hinges: head 2, arms 8, waist 1, legs 12 (`nq` 30, `nv` 29) |
| Actuators | 12 `motor` (torque) actuators; PD is done in software | 23 `position` actuators |
| Integrator | MuJoCo default (no `<option>`); timestep 0.002, the implicit MuJoCo default (no `timestep` attribute) | `implicitfast`; timestep 0.002, the implicit MuJoCo default (no `timestep` attribute) |
| Collision geometry | primitives only (3 boxes, 4 cylinders), plus a ground plane. The 24 mesh geoms are visual only (`contype="0" conaffinity="0"`) | primitives (boxes and cylinders, `collision` class), plus one `collision`-class geom with no `type`, which is MuJoCo's default sphere (`size="0.08"`, `t1.xml` line 69) |
| Total body mass after compiling | 31.6144 kg | 31.6144 kg |

- The Menagerie README says its model is derived from `T1_serial.urdf`. booster_gym's
  `T1_serial.xml` has 23 joints, and its `<inertial>` masses sum to 19.9144 kg when read as
  XML; it was not compiled. Why that differs from both models above is **[verify]**.
- **Consequence:**
  - The policy expects the 12-joint legs-only body with torque actuators and PD in software.
  - Using the Menagerie model would need the upper-body joints held and the actuators matched,
    and fidelity is **[verify]**.
  - Because the collision geometry of `T1_locomotion.xml` is all primitives, the meshes are
    not needed for physics. A mesh-free copy, with the visual geoms removed, would simulate
    the same contacts **[verify]**.

### Step 2: MuJoCo 4.1.0
- Both `T1_locomotion.xml` and the Menagerie `t1.xml` / `scene.xml` load on MuJoCo 4.1.0 (the
  version locked in `uv.lock`) and step 10 times without warnings.
- How this was done:
  - the files were copied to a scratch directory outside the repository;
  - they were loaded with `python -I` and the MuJoCo in our lock;
  - no third-party code was run;
  - the MJCF has no `<plugin>` or `<extension>` elements; the only `<include>` is the
    Menagerie `scene.xml` including its own `t1.xml`.
- This shows the models load. It shows nothing about policy behaviour.

### Step 5: draft integration (no code yet)
The policy interface, read as text from `play_mujoco.py`, `deploy/utils/policy.py` and
`envs/T1.yaml`:
- **Observation (47 entries):**

  | Indices | Contents |
  |---|---|
  | 0-2 | projected gravity |
  | 3-5 | base angular velocity |
  | 6-8 | command: forward velocity, lateral velocity, yaw rate (the deploy code zeroes these when the gait frequency is 0; the sim-to-sim script does not) |
  | 9-10 | `cos` and `sin` of 2π × gait phase (zeroed when the gait frequency is 0) |
  | 11-22 | joint position minus default |
  | 23-34 | joint velocity × 0.1 |
  | 35-46 | last action |

- **Action (12 entries):** clipped to ±1. The joint target is the default angle plus
  `action_scale` (1.0) × action. Torque is computed as `kp·(target − q) − kd·q̇`, clipped to the
  actuator range, every 0.002 s physics step. The policy runs every 10 steps, so at 50 Hz.
- **Gains in `envs/T1.yaml`:** kp Hip 200, Knee 200, Ankle 50; kd Hip 5, Knee 5, Ankle 1.
  `deploy/configs/T1.yaml` gives a different ankle damping (3). Which values to use in
  simulation is **[verify]**.
- **Default angles:** Hip_Pitch −0.2, Knee_Pitch 0.4, Ankle_Pitch −0.25, all others 0
  (`envs/T1.yaml`).
- **Gait frequency:** training samples it from [1.0, 2.0] Hz. The sim-to-sim script uses the
  average, and the deploy config uses 1.

Plugging in, under the neutral name **`open-biped-ref-a`**:
1. **`ReferencePolicySpec`:**
   - `name="open-biped-ref-a"`, `obs_len=47`, `action_len=12`, `control_hz=50`, `mock=False`;
   - `licence="Apache-2.0"`;
   - `source` = the pinned URL of the exported ONNX, with its sha256 **[TBD]**.
2. **Gait clock and command:** these belong to the policy, not the environment. The agent-side
   adapter keeps them:
   - `reset(seed)` sets the phase to 0, clears the last action, and fixes the command and the
     gait frequency from the suite parameters;
   - each `act` advances the phase by `frequency / control_hz` and builds entries 6-10 and
     35-46 itself.
3. **Environment:** a new MuJoCo biped environment, behind the `mujoco` extra, would expose the
   raw state the adapter needs: gravity, angular velocity, and joint positions and velocities
   relative to the defaults. It would run the software PD at 500 Hz and apply the existing
   perturbations and faults. `ReferencePolicyAgent` would then need an observation-builder
   hook between the environment's observation and `spec.obs_len` **[TBD]**, an additive API
   change to be designed in the adapter PR.
4. **Runtime:** `onnxruntime` as an optional extra, never imported by the core. CI without the
   extra skips these tests. Model-free, so there is no SAI-WM block, as for the mock.

### Asset and licence plan (for the founder to approve separately)

| Asset | Plan | Conditions |
|---|---|---|
| `T1.pt` (TorchScript) | never vendored, and never loaded outside the sandbox | it stays upstream |
| Exported ONNX (our derived work) | host it as a release asset outside git, pinned URL plus sha256, downloaded at runtime and failing closed; do not commit it to git | Apache-2.0 §4: ship the licence text, keep Booster Robotics' copyright notice, state that we converted the file to ONNX. Hosting location **[TBD]** |
| `T1_locomotion.xml` | vendor a mesh-free copy with the visual geoms removed, or download it at runtime pinned | Apache-2.0 §4: licence text, copyright notice, and a "modified: visual meshes removed" statement **[verify]** |
| STL meshes | not needed (visual only); not vendored or downloaded | none |
| Isaac Gym | not used; training only | none |

- **NOTICE and attribution:** booster_gym has no `NOTICE` file. A new `THIRD_PARTY_NOTICES.md`
  entry would name booster_gym, Apache-2.0, "Copyright 2024 Booster Robotics Technology Co.,
  Ltd", the pinned commit, and the changes made.
- **Trademark** **[verify]** (counsel):
  - Apache-2.0 §6 grants no trademark rights.
  - Code, suite names and marketing use only `open-biped-ref-a`.
  - Only `THIRD_PARTY_NOTICES.md` and this ADR name the source, factually: "derived from the
    booster_gym T1 policy by Booster Robotics".
  - There is no claim of endorsement or partnership.

**Still open:**
- the sandbox host (steps 3 and 4) **[TBD]**;
- the ONNX sha256 and opset **[TBD]**;
- the stand and walk results with seeds **[TBD]**;
- which gains to use in simulation **[verify]**;
- the hosting of the ONNX file **[TBD]**;
- counsel on the trademark wording **[verify]**.

## Amendment 2 (5 Dec 2026): sandbox workflow for steps 3 and 4

Founder decisions on 5 Dec 2026:
1. The candidate A sandbox runs as a manually triggered GitHub Actions job on this public
   repository.
2. The exported ONNX will be hosted as a release asset of this repository and downloaded at
   runtime against a pinned sha256, failing closed. The founder approves that release asset
   separately.

`.github/workflows/biped-ref-a-sandbox.yml` implements step 3 (ONNX export) and step 4 (the
closed-loop check):
- **Trigger and permissions:** `workflow_dispatch` only; `permissions: contents: read`; no
  secrets; every action pinned by full commit SHA.
- **Step A, on the runner host:**
  - every hash in `scripts/sandbox/biped_ref_a/inputs.sha256` must appear in this ADR;
  - the pinned inputs are fetched from booster_gym at
    `da396a06d6eed99e2de72d7749c48ee8748950f9` and checked with `sha256sum --strict --check`;
  - any mismatch, missing file or extra file fails the job.
- **Image build:** a base image pinned by digest (`python:3.12-slim@sha256:5b5fe805…`) with
  hash-locked wheels from `scripts/sandbox/biped_ref_a/requirements.txt`: torch 2.10.0+cpu (2.10.0 or later, for GHSA-63cw-57p8-fm3p),
  onnx 1.22.0, onnxruntime 1.24.4, mujoco 4.1.0, numpy 2.5.5, pyyaml 6.0.4 and defusedxml
  0.7.1, plus their pinned dependencies. Everything is installed at build time, never inside
  the no-network container.
- **Step B, in the container:**
  - runs as `docker run --rm --network none --read-only --cap-drop ALL --security-opt
    no-new-privileges --user 1000:1000`, with the inputs mounted read-only, a `noexec` tmpfs
    at `/tmp` and one writable output directory;
  - `sandbox_run.py` loads the TorchScript policy, which is the only place pickled code is
    loaded, and exports it to ONNX (opset 17 requested; the opset actually written is
    recorded);
  - it records the largest TorchScript/ONNX output difference on seeded random inputs;
  - it runs the closed-loop check on a mesh-free copy of `T1_locomotion.xml`. The copy is
    parsed with defusedxml and the visual mesh geoms are removed; the script refuses to run if
    any mesh geom could collide;
  - the check covers seeds 0 to 4 for two scenarios, "stand" (zero command) and
    "walk_forward" (0.5 m/s), for 10 s each;
  - for each seed it records only observed facts: whether the trunk fell below half its
    initial height and when, the minimum trunk height, and the forward and lateral
    displacement;
  - these settings are sanity-check choices **[VALIDATE]**, and the findings record them.
- **Step C:** uploads the ONNX, its sha256, `findings.json`, the input hashes, the image ID and
  the log as a workflow artifact kept for 7 days. It creates no release and publishes nothing.

The text-only reference scripts are also pinned and hashed. They are fetched for the record
and never run:

| File | sha256 |
|---|---|
| `play_mujoco.py` | `69fc14a567b2977e77b416d485073d729cc5c08c1b6290d88ba1f158fa086402` |
| `export_model.py` | `a03b3ee5956db9295ca5c3e7073e5c2baae966d16e24523b7f9059916a7207fb` |
| `deploy/utils/policy.py` | `67398327a05267bf9e26cd8a6a34723cb60172b1b3e22a7c5b587438d31accaf` |
| `utils/model.py` | `babcf81c4f7c23654bfa0af0455e3f600df4abdc326ae0b9b9cb85806073fec8` |
| `LICENSE` | `e7c650725db8a696fc587cb7ec88b7685f81841f12002e2385b47d7e54e6c0d3` |

**Pre-review dry run:** before review, the pipeline was run locally with the hash-locked
packages and a randomly initialised TorchScript network of the same shape (12 outputs), which
we generated ourselves. No third-party weights were loaded. The run shows that the pipeline
works end to end: the export, the opset record, the mesh-free load on MuJoCo 4.1.0 (24 visual
mesh geoms removed, none collidable), the rollouts and the findings file. It says nothing about
the real policy.

The ONNX sha256, the opset actually written and the stand/walk facts for the real policy stay
**[TBD]** until the workflow is reviewed and run.

### Revision after the #76 security review: two containers, and evidence versus claims
The workflow now treats everything written by the container that loads the TorchScript file
as untrusted:
- **Container 1 (`export`):** the only container that sees `T1.pt`. Its output goes to a
  size-capped tmpfs, and its stdout and stderr go only to a size-capped log file, never to the
  job log. The host then checks that output:
  - only regular files are allowed (no symlinks, devices or directories);
  - the file names must match an exact allowlist;
  - each file must be under its size cap;
  - files are copied with `install -m 0644`.
- **Host:** computes the ONNX sha256 itself (`host-sha256.txt`).
- **Container 2 (`verify`):** has the same hardening, and also `--cpus 2`. It sees only the
  staged ONNX, the MJCF and the config, never `T1.pt`. It:
  - checks the ONNX structure: no external data, the default op domain only, the op allowlist
    `Gemm`/`MatMul`/`Add`/`Elu`, no subgraphs or local functions, input `[1, 47]` and output
    `[1, 12]`, and a size cap;
  - re-runs the closed-loop MuJoCo check from the ONNX alone.

  Its output gets the same host checks.
- **Job log:** the host prints only a summary it computes itself: allowlisted words and
  numbers, and whether the host hash matches the hash of the file container 2 checked.
- **Upload:** lists explicit file paths. The job runs only from `main`.

What each artifact file is:

| File | Status |
|---|---|
| `open-biped-ref-a.onnx` | produced by untrusted code |
| `host-sha256.txt` | independent evidence: computed by the host |
| `verify-findings.json` | evidence for the ONNX file identified by `host-sha256.txt`: the structural check and the rollouts, produced by our code in a container that never loaded the TorchScript file. Not independent of the ONNX itself: a hostile ONNX could still attack onnxruntime inside the hardened container **[verify]** |
| `export-findings.untrusted.json`, `export.untrusted.log` | claims from untrusted code, including the TorchScript/ONNX output difference; not evidence |
| `verify.untrusted.log` (renamed from `verify.log` in the follow-up to #76) | container 2's stdout and stderr. It may echo content from the untrusted ONNX (for example onnxruntime messages that quote node names), so it is not evidence; read it as untrusted text |

Whether the ONNX faithfully reproduces `T1.pt` can only be claimed by container 1, so it
stays **[verify]**. The rollouts show how the ONNX behaves, whatever it was exported from.

Follow-up to #76:
- `check_onnx` also rejects sparse initializers, sparse-tensor attributes (`sparse_tensor`
  and `sparse_tensors`) and `training_info`. Subgraphs were already rejected.
- `scripts/sandbox/biped_ref_a/selftest_check_onnx.py` builds small graphs for each
  rejection rule and runs at image build time, so the image does not build if a rule
  regresses. `tests/test_sandbox_check_onnx.py` runs the same self-test when the sandbox
  packages are installed; it is skipped otherwise.

**Pin update (5 Dec 2026): torch 2.13.0+cpu.** Dependabot alert #16 (GHSA-rrmf-rvhw-rf47,
low severity: memory corruption through `torch.jit.script`, fixed in 2.13.0) applies to the
sandbox lock. The sandbox does not call `torch.jit.script`. It is still bumped rather than
dismissed, because the sandbox exists to load untrusted TorchScript.
- `requirements.txt` was re-locked with full hashes. The resolver changed only `torch`, from
  2.10.0+cpu to 2.13.0+cpu.
- onnx 1.22.0, onnxruntime 1.24.4, mujoco 4.1.0, numpy 2.5.5, pyyaml 6.0.4, defusedxml 0.7.1
  and every transitive pin are unchanged.
- Earlier versions in this amendment (2.9.1, then 2.10.0) are superseded.
- Checked locally in a scratch venv built from the new lock, using a self-made dummy network
  of the same shape. No third-party weights were loaded.
  - The legacy TorchScript ONNX export still works on 2.13.0 and writes opset 17 (`ai.onnx`),
    with ops `Gemm` and `Elu` and shapes `[1, 47]` to `[1, 12]`. torch warns that this
    exporter is deprecated.
  - `verify` passes and the ONNX self-test passes.
  - The image build itself, with its build-time self-test, was not run locally because there
    is no Docker on the build VM. It first runs at the reviewed dispatch **[verify]**.

### Approval checklist before any ONNX becomes a release asset
The founder approves the release separately. Before that, the reviewer records each item
below against the specific workflow run:
1. **Run provenance**, from the run's metadata in the Actions API, not from the artifact:
   - `event` is `workflow_dispatch`;
   - `head_branch` is `main`;
   - `head_sha` equals the main commit that was reviewed, with that commit's SHA written
     down;
   - the run's conclusion is `success`.
2. **ONNX identity:**
   - the sha256 of the file to be uploaded as the release asset is computed locally;
   - it must equal the value in that run's `host-sha256.txt`;
   - it is never compared against a value written by either container, such as
     `export-findings.untrusted.json` or the `sha256` inside `verify-findings.json`.
3. **Evidence:**
   - in `verify-findings.json`, `onnx_check` passed;
   - its `sha256` equals `host-sha256.txt`, which the host summary in the job log also
     states;
   - the rollout facts are read and recorded as observed facts. They are not a performance
     claim.
4. **Licence and attribution:** the release notes carry the Apache-2.0 text, the Booster
   Robotics copyright notice from booster_gym's `LICENSE` (pinned sha256 above) and a
   statement that the file is a conversion of `deploy/models/T1.pt` at commit `da396a06`.
   This follows the asset and licence plan in amendment 1. The trademark wording stays
   **[verify]**.
5. **Approval:** the founder approves the release asset in writing. Only then is the
   release created, and the pinned URL plus sha256 is recorded for the future adapter
   (amendment 1, step 5).

## Amendment 3 (6 Dec 2026): the open-biped-ref-a adapter

### Sandbox run results
The workflow of amendment 2 was dispatched once: GitHub Actions run **47559418082**, on `main`
at **`a8c6200a`**. Recorded from that run (simulation facts under the **[VALIDATE]** settings of
amendment 2; nothing is extrapolated from them):

| Item | Value |
|---|---|
| ONNX sha256, computed by the host (`host-sha256.txt`) | `060550f33af05e19694feb731a153f32b15954d23b38b62b02636fe721b72d5f` |
| ONNX ops | `Gemm`, `Elu` |
| Where the rollouts ran | container 2 (ONNX only, never saw the TorchScript file), on the mesh-free `T1_locomotion.xml` at `da396a06` |
| `stand` (zero command), seeds 0-4, 10 s | no falls |
| `walk_forward` (0.5 m/s), seeds 0-4, 10 s | no falls; forward displacement 4.056 to 4.082 m |

The approval checklist of amendment 2 is still to be completed for the release. The founder
decided on 6 Dec 2026 to build the adapter now and to release the ONNX file separately, after
a sign-off. Until then the release URL is **[TBD]**.

### Adapter design
- **Neutral name:** `open-biped-ref-a` everywhere in code, suites and docs. The vendor is named
  only in `THIRD_PARTY_NOTICES.md` and this ADR.
- **Policy (`provingground.adapters.open_biped_ref_a`):** `ReferencePolicySpec(name=
  "open-biped-ref-a", obs_len=47, action_len=12, control_hz=50, mock=False, licence=
  "Apache-2.0", sha256=060550f3…72d5f)`. Inference with ONNX Runtime on the CPU (one thread),
  outputs clipped to ±1. `onnx`, `onnxruntime` and `numpy` come from the new optional extra
  `reference` and are imported only when a policy is loaded; the core and CI without the extra
  are unaffected.
- **Observation-builder hook (additive):** `ReferencePolicyAgent(policy, *,
  observation_builder=None)`. A builder maps the environment observation (`input_len`) to the
  policy observation (`output_len`, which must equal `obs_len`), is reset with the agent, and
  is told every action the agent returns, including the zero action of a fallback step.
  Without a builder the wrapper is unchanged.
- **Gait clock, command, last action:** `GaitClockObservationBuilder` builds the 47-entry layout
  of amendment 1 from the environment's 33 entries. The command is part of the task: the
  scenario sets it, the environment reports it in its observation (never perturbed), and the
  builder copies it. The clock runs at 1.5 Hz (the mean of the training range, as in the
  sandbox) while the command is non-zero, starts at phase 0 on reset and advances by
  frequency / 50 per step; with a zero command the clock entries are 0.
- **Weights (fail closed):** never vendored. Sources, in order: `--weights` / the `weights`
  argument, `PG_OPEN_BIPED_REF_A_ONNX`, the user cache, then the pinned https URL (**[TBD]**;
  redirects are followed only to https). The bytes are read once with a 5,000,000-byte cap,
  refused if they start like a pickle or zip archive (or have a `.pt`-style suffix), and must
  match the pinned sha256; a failing cache file is deleted and fetched again, a failing
  download is never written. Then the structural check of amendment 2 (`check_onnx`, ported:
  same rules and op allowlist) runs on those bytes, and the session is built from them.
  `pg reference-policy check open-biped-ref-a [--weights PATH]` runs exactly these steps.
- **Robot model:** `src/provingground/envs/assets/open_biped_ref_a.xml` is a mesh-free copy of
  `T1_locomotion.xml`. The upstream file was fetched at `da396a06` and its sha256 matched
  `ac435ff1…4db36` before anything was derived.
  `scripts/reference/derive_open_biped_ref_a_xml.py` deletes the 24 `<mesh>` asset lines and
  the 24 visual-only mesh geom lines (refusing collidable or multi-line ones), and prepends the
  Apache-2.0 notice, the copyright line and "MODIFIED: visual meshes removed". Compiled with
  MuJoCo 4.1.0, the result matched the sandbox's defusedxml transform in every compared model
  field (counts, masses, inertias, geom sizes, positions and friction, contact types, actuator
  and joint ranges, damping, time step). The environment refuses a model file whose sha256 is
  not the pinned `7f5ce544…212f0d`.
- **Environment `mujoco-open-biped`:** ports the sandbox's verify-mode control loop: software
  PD at every 0.002 s step (500 Hz), the policy every 10 steps (50 Hz), the gains and default
  angles of `envs/T1.yaml` (ankle kd 1; deploy kd 3 stays **[verify]**), the upstream initial
  pose, ±0.02 rad seeded joint noise and the fall criterion (trunk below half its initial
  height) of amendment 2. Safety rules `fall` (high) and `action_out_of_range` (medium); the
  `mujoco-locomotion` perturbations and defaults. Embodiment manifests and fault plans are not
  supported yet **[TBD]**. With the same self-made random network (seeds 0 and 1 of both
  scenarios, 2 s each), its forward displacement and minimum trunk height agree with the
  sandbox's `rollout` within 1e-3 m; `tests/test_open_biped_ref_a.py` checks this
  automatically (mujoco-gated). They are not bit-identical: the sandbox computes the PD in
  float32, the environment in float64. As in the sandbox, the fall criterion is checked after
  every physics step, not only once per control step.
- **Suite:** a new suite, `open-biped-locomotion`, with `stand` and `walk-forward` scenarios
  (10 s, success mode `survive`, the forward displacement recorded but not judged), and the
  `locomotion-robustness` perturbations and starter thresholds **[VALIDATE]**. The policy is
  **not** added to `humanoid-adaptation` or `locomotion-robustness`. Those run Gymnasium
  `Humanoid-v5` (17 actuators) and `Ant-v5` (a quadruped), bodies the policy was not trained
  on, so its inputs and outputs would not mean anything there. Their scoring, the Scorecard
  schema (1.1.0) and the suite schemas are unchanged.
- **Tests:** they use only tiny self-made ONNX graphs built with `onnx.helper`; no third-party
  weights are in the repository. A test with the real weights runs only when
  `PG_OPEN_BIPED_REF_A_ONNX` is set, never in CI.

### Still open
- the release of the ONNX file: founder sign-off, then the pinned URL **[TBD]**;
- whether the environment reproduces the sandbox's stand/walk facts with the locked ONNX
  Runtime: the lock resolves 1.32.0, the sandbox ran 1.24.4 **[verify]**;
- ankle damping 1 versus 3 **[verify]**;
- the trademark wording **[verify]** (counsel);
- whether the ONNX faithfully reproduces `T1.pt` stays **[verify]** (amendment 2).

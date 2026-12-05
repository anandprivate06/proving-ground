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

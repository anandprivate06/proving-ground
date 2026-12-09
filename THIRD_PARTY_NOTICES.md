# Third-party notices

Proving Ground by Axtrue is licensed under Apache-2.0 (see `LICENSE`). The core package does not
depend on any of the components below unless stated.

## Runtime dependency `defusedxml`
Used by the URDF/MJCF importer (`provingground.embodiment.importers`) to parse untrusted XML
safely. Installed from PyPI, not bundled. Licence: Python Software Foundation License 2.0
(PSF-2.0, permissive). Source: https://github.com/tiran/defusedxml

## Optional extra `[anchor]` (not installed by default)
`pip install 'axtrue-proving-ground[anchor]'` installs these separately distributed
libraries. They are not bundled in this package; they are imported only by `pg anchor` and
`provingground.trust.anchor`, and each keeps its own licence:

| Package | Licence | Source |
|---|---|---|
| `opentimestamps` | LGPL-3.0-or-later | https://github.com/opentimestamps/python-opentimestamps |
| `python-bitcoinlib` (dependency of `opentimestamps`) | LGPL-3.0-or-later | https://github.com/petertodd/python-bitcoinlib |
| `pycryptodomex` (dependency of `opentimestamps`) | BSD and public domain (see the package) | https://github.com/Legrandin/pycryptodome |

The LGPL-3.0 text is at https://www.gnu.org/licenses/lgpl-3.0.txt (it supplements the GPL-3.0,
https://www.gnu.org/licenses/gpl-3.0.txt). You may replace these libraries with modified
versions; the harness uses only their public Python API.

## Optional extra `gate` (not installed by default)
| Package | Licence | Source |
|---|---|---|
| `google-re2` (RE2 Python bindings) | BSD-3-Clause | https://github.com/google/re2 |

Used by the reference policy gate to match policy regexes in linear time (no catastrophic
backtracking). The harness uses only its public `re2` Python API.

## Optional extra `reference` (not installed by default)
`pip install 'axtrue-proving-ground[reference]'` installs these separately distributed
libraries, used only to run real reference policies (`provingground.adapters.open_biped_ref_a`,
imported lazily; the core never imports them). They are not bundled:

| Package | Licence | Source |
|---|---|---|
| `onnx` | Apache-2.0 | https://github.com/onnx/onnx |
| `onnxruntime` | MIT | https://github.com/microsoft/onnxruntime |
| `protobuf` (dependency) | BSD-3-Clause | https://github.com/protocolbuffers/protobuf |
| `flatbuffers` (dependency) | Apache-2.0 | https://github.com/google/flatbuffers |
| `ml-dtypes` (dependency) | Apache-2.0 | https://github.com/jax-ml/ml_dtypes |
| `numpy` (dependency) | BSD-3-Clause | https://github.com/numpy/numpy |

## booster_gym (Booster Robotics): robot model and reference policy weights
Source: https://github.com/BoosterRobotics/booster_gym at commit
`da396a06d6eed99e2de72d7749c48ee8748950f9`. Licence: Apache-2.0
(https://www.apache.org/licenses/LICENSE-2.0; the repository has no `NOTICE` file). Copyright
notice, from its `LICENSE` (sha256
`e7c650725db8a696fc587cb7ec88b7685f81841f12002e2385b47d7e54e6c0d3`):

> Copyright [2024] [Booster Robotics Technology Co., Ltd ("Booster Robotics")]

What we use, and what we changed (Apache-2.0 section 4):

- **Robot model, vendored, modified:**
  `src/provingground/envs/assets/open_biped_ref_a.xml` is derived from
  `resources/T1/T1_locomotion.xml` (sha256
  `ac435ff179b1393294d41ee5dbc3d1161a6b9032e0a53fe2f4d693402dd4db36`). **Modified: visual
  meshes removed** (the `<mesh>` assets and the visual-only mesh geoms were deleted) and a
  licence and modification header was added; nothing else changed. The STL meshes are not
  included or downloaded. `scripts/reference/derive_open_biped_ref_a_xml.py` reproduces the
  file from the pinned upstream file.
- **Policy weights, not vendored, converted:** `open-biped-ref-a.onnx` (sha256
  `060550f33af05e19694feb731a153f32b15954d23b38b62b02636fe721b72d5f`) is **converted to ONNX**
  from `deploy/models/T1.pt` (sha256
  `697cac61dbed2e76f25519c97ceb686f244d065dabf7d5d7ca386573143d215b`) by the sandbox workflow
  of ADR-0026 (GitHub Actions run 47559418082). It is not in this repository or the wheel; it
  is fetched at runtime from a pinned release URL, which is **[TBD]** until the founder
  approves the release, and checked against the sha256 above. Any release of it carries the
  Apache-2.0 text, the copyright notice above and this conversion statement.
- The training code, Isaac Gym and the TorchScript file are not used, run or redistributed by
  this package.

In code, suites and docs the policy and robot use the neutral name `open-biped-ref-a`. Naming
the source here is factual attribution; it does not imply endorsement by, or partnership with,
Booster Robotics. Apache-2.0 section 6 grants no trademark rights; the trademark wording is
**[verify]** (counsel).

## Test fixtures (in `tests/fixtures/trust/`, not in the wheel)
- `hello-world.txt` and `hello-world.txt.ots`: example file and OpenTimestamps proof from
  opentimestamps-client (https://github.com/opentimestamps/opentimestamps-client,
  `examples/`), LGPL-3.0-or-later, used unmodified as test data. Licence text:
  https://www.gnu.org/licenses/lgpl-3.0.txt
- `merkle_vectors.json`: inclusion and consistency test probes from transparency-dev/merkle
  (https://github.com/transparency-dev/merkle, `testdata/`), Apache-2.0, Copyright Google LLC.
- `block-358391.hex`: a Bitcoin block header (public chain data).

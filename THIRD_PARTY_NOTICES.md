# Third-party notices

Proving Ground by Axtrue is licensed under Apache-2.0 (see `LICENSE`). The core package does not
depend on any of the components below unless stated.

## Runtime dependency `defusedxml`
Used by the URDF/MJCF importer (`provingground.embodiment.importers`) to parse untrusted XML
safely. Installed from PyPI, not bundled. Licence: Python Software Foundation License 2.0
(PSF-2.0, permissive). Source: https://github.com/tiran/defusedxml

## Optional extra `[anchor]` (not installed by default)
`pip install 'vexlari-proving-ground[anchor]'` installs these separately distributed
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

## Test fixtures (in `tests/fixtures/trust/`, not in the wheel)
- `hello-world.txt` and `hello-world.txt.ots`: example file and OpenTimestamps proof from
  opentimestamps-client (https://github.com/opentimestamps/opentimestamps-client,
  `examples/`), LGPL-3.0-or-later, used unmodified as test data. Licence text:
  https://www.gnu.org/licenses/lgpl-3.0.txt
- `merkle_vectors.json`: inclusion and consistency test probes from transparency-dev/merkle
  (https://github.com/transparency-dev/merkle, `testdata/`), Apache-2.0, Copyright Google LLC.
- `block-358391.hex`: a Bitcoin block header (public chain data).

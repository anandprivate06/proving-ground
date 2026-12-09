# Releasing

Releases run from `.github/workflows/release.yml` when a tag `vX.Y.Z` is pushed:

1. **build**: checks the tag matches `provingground.__version__`, builds sdist + wheel with
   `uv build`, generates a CycloneDX SBOM of the installed wheel's environment.
2. **provenance**: SLSA v1 build provenance as a GitHub artifact attestation
   (`actions/attest-build-provenance`). The attestation subjects are the sha256 sums computed in
   the build job. GitHub stores the attestation, and its Sigstore bundle is attached to the
   release as `provenance-vX.Y.Z.sigstore.json`. Releases up to and including `v0.4.2` used
   `slsa-framework/slsa-github-generator` instead (archived upstream on 2026-12-02) and carry a
   `multiple.intoto.jsonl` file.
3. **sign**: keyless Sigstore signatures (`cosign sign-blob`, GitHub OIDC) as bundles.
4. **publish-testpypi** (environment `testpypi`), then **publish-pypi** (environment
   `pypi`) via PyPI Trusted Publishing (`pypa/gh-action-pypi-publish`, no API tokens).
5. **github-release**: attaches dist files, SBOM, signature bundles and provenance.

Published so far: `v0.1.0`, `v0.1.1`, `v0.2.0`, `v0.3.0`, `v0.3.1`, `v0.4.0`, `v0.4.1` and `v0.4.2` (latest, 5 Dec 2026),
released through PyPI Trusted Publishing. *(Earlier text listed only v0.1.0 and v0.1.1; superseded 7 Dec 2026.)*

Distribution name: `vexlari-proving-ground` (the import package is `provingground`, the CLI
`pg`).

## Release checklist
1. Update `CHANGELOG.md` (move `[Unreleased]` entries under the new version and date).
2. Bump `__version__` in `src/provingground/__init__.py` and `version` in `pyproject.toml`. The
   workflow fails if the tag does not equal `v` + `__version__`.
3. Merge to `main` through a pull request with CI green (tests, lint, type check, docs build,
   security scans).
4. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`. No API tokens are used.
5. Approve the `pypi` environment deployment if a required reviewer is configured. The
   workflow publishes to TestPyPI first, then PyPI.
6. Check the GitHub release has the sdist, wheel, `sbom.cdx.json` (CycloneDX), the
   `*.cosign.bundle` Sigstore bundles and the provenance bundle `provenance-vX.Y.Z.sigstore.json`
   (releases up to `v0.4.2`: the SLSA `*.intoto.jsonl` provenance).
7. Run the verification commands below against the published wheel.
8. Install from PyPI in a clean virtualenv and run `pg run gridworld-demo`.

## One-time setup (maintainer)
Done for this project; kept for reference if the project is ever re-registered.

On both https://test.pypi.org and https://pypi.org, add a pending Trusted Publisher:

| Field | Value |
|---|---|
| PyPI project name | `vexlari-proving-ground` |
| Owner | `anandprivate06` |
| Repository | `proving-ground` |
| Workflow | `release.yml` |
| Environment | `testpypi` (TestPyPI) / `pypi` (PyPI) |

Create the GitHub environments `testpypi` and `pypi` (Settings > Environments); adding a
required reviewer on `pypi` is recommended.

## Verifying a release
The Sigstore signature (every release):
```bash
cosign verify-blob --bundle vexlari_proving_ground-X.Y.Z-py3-none-any.whl.cosign.bundle \
  --certificate-identity-regexp 'https://github.com/anandprivate06/proving-ground/.github/workflows/release.yml@refs/tags/v.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  vexlari_proving_ground-X.Y.Z-py3-none-any.whl
```

Provenance for releases after `v0.4.2` (GitHub artifact attestations, needs the GitHub CLI):
```bash
gh attestation verify vexlari_proving_ground-X.Y.Z-py3-none-any.whl \
  --repo anandprivate06/proving-ground \
  --signer-workflow anandprivate06/proving-ground/.github/workflows/release.yml \
  --source-ref refs/tags/vX.Y.Z \
  --deny-self-hosted-runners
```
To verify without fetching from the GitHub API, add `--bundle provenance-vX.Y.Z.sigstore.json`
(the release asset) to the same command, keeping `--deny-self-hosted-runners`. The same command works on the sdist.

Provenance for releases up to and including `v0.4.2` (SLSA generator, `slsa-verifier`):
```bash
slsa-verifier verify-artifact --provenance-path multiple.intoto.jsonl \
  --source-uri github.com/anandprivate06/proving-ground --source-tag vX.Y.Z \
  vexlari_proving_ground-X.Y.Z-py3-none-any.whl
```

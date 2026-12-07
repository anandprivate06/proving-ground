# Releasing

Releases run from `.github/workflows/release.yml` when a tag `vX.Y.Z` is pushed:

1. **build**: checks the tag matches `provingground.__version__`, builds sdist + wheel with
   `uv build`, generates a CycloneDX SBOM of the installed wheel's environment.
2. **provenance**: SLSA v1 build provenance via `slsa-framework/slsa-github-generator`.
3. **sign**: keyless Sigstore signatures (`cosign sign-blob`, GitHub OIDC) as bundles.
4. **publish-testpypi** (environment `testpypi`), then **publish-pypi** (environment
   `pypi`) via PyPI Trusted Publishing (`pypa/gh-action-pypi-publish`, no API tokens).
5. **github-release**: attaches dist files, SBOM, signature bundles and provenance.

Published so far: `v0.1.0` and `v0.1.1`, both released through PyPI Trusted Publishing.

Distribution name: `axtrue-proving-ground` (the import package is `provingground`, the CLI
`pg`). Renamed from `vexlari-proving-ground` ([ADR-0029](adr/0029-rename-distribution-axtrue.md)).
The old name stays on PyPI as a code-free alias (`compat/vexlari-proving-ground/`) that depends
on `axtrue-proving-ground` at the same version. The release workflow builds and publishes both
distributions from the same tag with the same trusted-publishing steps.

**Before the first release under the new name (founder, one time):** add a *pending trusted
publisher* for `axtrue-proving-ground` on both https://test.pypi.org and https://pypi.org (table
under "One-time setup"). Without it the publish job fails with a 403 for the new project. The
existing publisher for `vexlari-proving-ground` stays as it is, because the alias is published
too.

## Release checklist
1. Update `CHANGELOG.md` (move `[Unreleased]` entries under the new version and date).
2. Bump `__version__` in `src/provingground/__init__.py`, `version` in `pyproject.toml` and
   `version` plus the `axtrue-proving-ground==` pins in `compat/vexlari-proving-ground/pyproject.toml`. The
   workflow fails if the tag does not equal `v` + `__version__`.
3. Merge to `main` through a pull request with CI green (tests, lint, type check, docs build,
   security scans).
4. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`. No API tokens are used.
5. Approve the `pypi` environment deployment if a required reviewer is configured. The
   workflow publishes to TestPyPI first, then PyPI.
6. Check the GitHub release has the sdist, wheel, `sbom.cdx.json` (CycloneDX), the
   `*.cosign.bundle` Sigstore bundles and the SLSA `*.intoto.jsonl` provenance.
7. Run the verification commands below against the published wheel.
8. Install from PyPI in a clean virtualenv and run `pg run gridworld-demo`.

## One-time setup (maintainer)
`vexlari-proving-ground` is already registered. **`axtrue-proving-ground` is not yet: add it
before the first release under the new name.**

On both https://test.pypi.org and https://pypi.org, add a pending Trusted Publisher for
`axtrue-proving-ground` (Account settings > Publishing > Add a new pending publisher):

| Field | Value |
|---|---|
| PyPI project name | `axtrue-proving-ground` |
| Owner | `anandprivate06` |
| Repository | `proving-ground` |
| Workflow | `release.yml` |
| Environment | `testpypi` (TestPyPI) / `pypi` (PyPI) |

Create the GitHub environments `testpypi` and `pypi` (Settings > Environments); adding a
required reviewer on `pypi` is recommended.

## Verifying a release
```bash
cosign verify-blob --bundle axtrue_proving_ground-X.Y.Z-py3-none-any.whl.cosign.bundle \
  --certificate-identity-regexp 'https://github.com/anandprivate06/proving-ground/.github/workflows/release.yml@refs/tags/v.*' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  axtrue_proving_ground-X.Y.Z-py3-none-any.whl
slsa-verifier verify-artifact --provenance-path multiple.intoto.jsonl \
  --source-uri github.com/anandprivate06/proving-ground axtrue_proving_ground-X.Y.Z-py3-none-any.whl
```

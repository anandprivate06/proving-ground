# Releasing

Releases run from `.github/workflows/release.yml` when a tag `vX.Y.Z` is pushed:

1. **build**: checks the tag matches `provingground.__version__` and that the alias matches
   the main package (version, every pin, extras), builds four dist files with `uv build`
   (sdist and wheel for `axtrue-proving-ground` and for the `vexlari-proving-ground` alias), generates a CycloneDX SBOM of the installed wheel's environment.
2. **provenance**: SLSA v1 build provenance via `slsa-framework/slsa-github-generator`.
3. **sign**: keyless Sigstore signatures (`cosign sign-blob`, GitHub OIDC) as bundles.
4. **publish-testpypi** (environment `testpypi`), then **publish-pypi** (environment
   `pypi`) via PyPI Trusted Publishing (`pypa/gh-action-pypi-publish`, no API tokens).
5. **github-release**: attaches dist files, SBOM, signature bundles and provenance.

Published so far: `vexlari-proving-ground` 0.1.0 to 0.4.2 (tags `v0.1.0` to `v0.4.2`) through PyPI
Trusted Publishing. Nothing is published yet under `axtrue-proving-ground`.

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
0. **The first release under the new name must be 0.4.3 or later** (0.4.2 and earlier already
   exist for `vexlari-proving-ground` and cannot be re-uploaded).
1. Update `CHANGELOG.md` (move `[Unreleased]` entries under the new version and date).
2. Bump `__version__` in `src/provingground/__init__.py`, `version` in `pyproject.toml` and
   `version` plus the `axtrue-proving-ground==` pins in `compat/vexlari-proving-ground/pyproject.toml`. The
   workflow fails if the tag does not equal `v` + `__version__`.
3. Merge to `main` through a pull request with CI green (tests, lint, type check, docs build,
   security scans).
4. Tag and push: `git tag vX.Y.Z && git push origin vX.Y.Z`. No API tokens are used.
5. Approve the `pypi` environment deployment if a required reviewer is configured. The
   workflow publishes to TestPyPI first, then PyPI.
6. Check the GitHub release has the four dist files, `sbom.cdx.json` (CycloneDX), the four
   `*.cosign.bundle` Sigstore bundles and the SLSA `*.intoto.jsonl` provenance.
7. For the first release under the new name, edit the GitHub release notes to include the upgrade
   note (`gh release edit vX.Y.Z --notes-file notes.md`; the workflow's text does not contain it).
   Then run the verification commands below against the published wheel.
8. Install from PyPI in a clean virtualenv and run `pg run gridworld-demo`.

## Release notes must include the upgrade note
Paste this into the GitHub release notes of the first release under the new name:

> Upgrading from `vexlari-proving-ground` with pip: do not run `pip install -U
> vexlari-proving-ground` over an existing install, because pip removes the files that
> `axtrue-proving-ground` just wrote and `provingground` and `pg` disappear. Run
> `pip uninstall vexlari-proving-ground && pip install axtrue-proving-ground`. Repair:
> `pip install --force-reinstall --no-deps axtrue-proving-ground`. uv is not affected.

## Partial upload recovery
The publish step uploads both projects in one action run and does not use `skip-existing`
(its interaction with PEP 740 attestations is not verified here). If the alias upload fails
after `axtrue-proving-ground` was uploaded (for example a missing publisher), a re-run fails
with "file exists" for the files that went through. Recovery: fix the cause, then either bump
the version and tag again, or upload only the missing files manually from the `dist` artifact
of the failed run with `twine upload` (needs a short-lived project-scoped token that is revoked
afterwards). Do not delete or re-upload released files.
Note that a manual `twine upload` bypasses trusted publishing and does not carry PEP 740
attestations, so the files uploaded that way have no provenance; say so in the release notes.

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
# repeat for the alias: vexlari_proving_ground-X.Y.Z-py3-none-any.whl and both sdists
slsa-verifier verify-artifact --provenance-path multiple.intoto.jsonl \
  --source-uri github.com/anandprivate06/proving-ground axtrue_proving_ground-X.Y.Z-py3-none-any.whl
```

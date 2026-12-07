# ADR-0029: Rename the PyPI distribution to axtrue-proving-ground

- Status: Accepted
- Date: 2026-12-07

## Context
The distribution was named `vexlari-proving-ground` ([ADR-0003](0003-phase2-core-runner-and-isolation.md),
item 7). The founder decided on 2026-12-07 to use the Axtrue brand for this project. The name
`axtrue-proving-ground` is free on PyPI.

## Decision
- The distribution name becomes `axtrue-proving-ground`. The import package `provingground`, the
  CLI `pg` and the version are unchanged; the next release bumps the version.
- `vexlari-proving-ground` stays as a code-free alias (`compat/vexlari-proving-ground/`) that
  depends on `axtrue-proving-ground` at the same version. Fresh installs of the old name and
  pins to old versions (`==0.4.2`) keep working. An in-place upgrade with pip does not (see
  Consequences). The release workflow builds and publishes both from one tag.
- The first release under the new name must be 0.4.3 or later: `vexlari-proving-ground` 0.1.0 to
  0.4.2 already exist on PyPI and TestPyPI.
- Install lines in the docs use the new name. Historical CHANGELOG entries and earlier ADRs are
  not rewritten.
- Unchanged on purpose: repository URLs, the transparency-log identifiers
  (`vexlari-proving-log-1`, `vexlari-sth/1`) and the bundled VEXLARI key file, because they are
  signed or published formats that verifiers depend on.

## Consequences
- **pip upgrade trap.** `pip install -U vexlari-proving-ground` over a real 0.4.2 installs
  `axtrue-proving-ground` first, then uninstalls the old package whose RECORD lists the same
  files, which deletes `provingground` and `pg`. Packaging metadata cannot prevent this.
  Recommended path: `pip uninstall vexlari-proving-ground && pip install axtrue-proving-ground`.
  Repair: `pip install --force-reinstall --no-deps axtrue-proving-ground`. uv is unaffected.
  The upgrade note goes in the README, CHANGELOG, `docs/releasing.md` and the release notes.
- Before the first release, a PyPI pending trusted publisher for `axtrue-proving-ground` is
  needed on pypi.org and test.pypi.org ([releasing](../releasing.md)).
- Reports now carry `tool.name = "axtrue-proving-ground"`.
- The alias must be released with every version while we support the old name.

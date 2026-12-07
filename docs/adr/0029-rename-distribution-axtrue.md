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
  depends on `axtrue-proving-ground` at the same version, so existing installs and pins keep
  working. The release workflow builds and publishes both from one tag.
- Install lines in the docs use the new name. Historical CHANGELOG entries and earlier ADRs are
  not rewritten.
- Unchanged on purpose: repository URLs, the transparency-log identifiers
  (`vexlari-proving-log-1`, `vexlari-sth/1`) and the bundled VEXLARI key file, because they are
  signed or published formats that verifiers depend on.

## Consequences
- Before the first release, a PyPI pending trusted publisher for `axtrue-proving-ground` is
  needed on pypi.org and test.pypi.org ([releasing](../releasing.md)).
- Reports now carry `tool.name = "axtrue-proving-ground"`.
- The alias must be released with every version while we support the old name.

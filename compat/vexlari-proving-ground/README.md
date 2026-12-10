# vexlari-proving-ground (renamed)

This package was renamed to **`axtrue-proving-ground`**. It contains no code: installing it
installs `axtrue-proving-ground` at the same version, so a fresh `pip install
vexlari-proving-ground` still works.

**Upgrading from `vexlari-proving-ground` with pip.** Do not run `pip install -U
vexlari-proving-ground` over an existing 0.4.2 or earlier install: pip installs
`axtrue-proving-ground` first and then removes the old package's files, which are the same
files, so `provingground` and `pg` disappear. Instead run:

```bash
pip uninstall vexlari-proving-ground && pip install axtrue-proving-ground
```

Installing `axtrue-proving-ground` next to an old `vexlari-proving-ground` and then uninstalling
the old one deletes the files in the same way.

If it already happened, repair with `pip install --force-reinstall --no-deps axtrue-proving-ground`.
uv is not affected. Fresh installs of `vexlari-proving-ground` and pins such as `==0.4.2` work.

Version 0.4.3 (10 Dec 2026) is published, and it is the first release of this alias that depends
on `axtrue-proving-ground`.

Please install the new name:

    pip install axtrue-proving-ground

The import package (`provingground`) and the CLI (`pg`) are unchanged. Source and issues:
https://github.com/anandprivate06/proving-ground

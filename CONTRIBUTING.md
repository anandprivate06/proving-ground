# Contributing

Thanks for helping. By participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md).

## Setup
```bash
git clone https://github.com/anandprivate06/proving-ground && cd proving-ground
uv sync --extra gate          # Python 3.12+, installs dev tools (+ RE2 for the gate tests)
uv run pre-commit install
```

## Checks (CI runs the same)
```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src               # strict
uv run pytest --cov-fail-under=85
uv run python scripts/check_no_private_imports.py
uv run python scripts/gen_schema_docs.py --check
uv run --group docs mkdocs build --strict
```

## Guidelines
- Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`, `ci:`).
- Add tests for every change; keep core coverage at or above 85%.
- Never invent numbers: no made-up benchmarks, prices or metrics. Unmeasured values are
  `null`; costs need a price source.
- Schema changes (`schema/*.json`) need an ADR in `docs/adr/` and a `schema_version` bump;
  regenerate `docs/reference/` with `scripts/gen_schema_docs.py`.
- Update `CHANGELOG.md` under "Unreleased".

## Developer Certificate of Origin (DCO)
Every commit must be signed off, certifying the
[Developer Certificate of Origin 1.1](https://developercertificate.org/):

```bash
git commit -s -m "feat: add warehouse env"
# adds: Signed-off-by: Your Name <you@example.com>
```

Use your real name and an email you control. Contributions are licensed under Apache-2.0.

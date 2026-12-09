# Security policy

## Reporting a vulnerability
Please email **hello@vexlari.tech** with "SECURITY" in the subject, or use GitHub's private
vulnerability reporting (Security > Report a vulnerability). Do not open a public issue,
discussion or pull request for a vulnerability.

Include the affected version, a description, reproduction steps and the impact you expect.
We will acknowledge your report, keep you informed, and credit you (if you wish) when a fix
is released. Please give us a reasonable time to fix the issue before public disclosure.

## Supported versions
Only the latest release receives security fixes while the project is pre-1.0.

## Scope
The threat model is described in [docs/security-model.md](docs/security-model.md). Of
particular interest: escapes from the docker backend sandbox, ways for agent code to alter a
Scorecard produced by the docker backend, credential leaks in the HTTP/LLM adapters,
signature-verification bypasses, prompt injection that loosens an LLM-judge verdict, and HTML
injection in reports.

Note: the local backend runs agent code in-process by design; that is not a vulnerability.

## How this repository is checked
Every pull request, every push to `main` and a weekly run go through:

| Check | Workflow | Blocks on |
|---|---|---|
| CodeQL (`python` and `actions`, `security-extended` queries) | `security-codeql.yml` | alerts in code scanning |
| Semgrep (`p/python`, `p/security-audit`, `p/secrets`) | `security-sast.yml` | ERROR-severity results |
| Bandit | `security-sast.yml` | HIGH-severity results |
| pip-audit over the locked dependency set (all extras and groups) | `security-sast.yml` | any known vulnerability |
| gitleaks (the PR's commits; full history on `main` and weekly) | `security-sast.yml` | any secret |
| Dependency review (pull requests) | `security-sast.yml` | HIGH or CRITICAL advisories in new dependencies |
| OpenSSF Scorecard | `scorecard.yml` | reported, not blocking |

Releases are built in CI with a CycloneDX SBOM, Sigstore keyless signatures and SLSA
provenance, and published through PyPI Trusted Publishing; [docs/releasing.md](docs/releasing.md)
explains how to verify one. Provenance is a GitHub artifact attestation (`gh attestation verify`)
for releases after v0.4.2, and SLSA-generator provenance (`slsa-verifier`) up to v0.4.2.

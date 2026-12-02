# Security policy

## Reporting a vulnerability
Please email **hello@vexlari.tech** with "SECURITY" in the subject, or use GitHub's private
vulnerability reporting (Security > Report a vulnerability). Do not open a public issue.

Include the affected version, a description, reproduction steps and the impact you expect.
We will acknowledge your report, keep you informed, and credit you (if you wish) when a fix
is released. Please give us a reasonable time to fix the issue before public disclosure.

## Supported versions
Only the latest release receives security fixes while the project is pre-1.0.

## Scope
The threat model is described in [docs/security-model.md](docs/security-model.md). Of
particular interest: escapes from the docker backend sandbox, ways for agent code to alter a
Scorecard produced by the docker backend, credential leaks in the HTTP/LLM adapters,
signature-verification bypasses, and HTML injection in reports.

Note: the local backend runs agent code in-process by design; that is not a vulnerability.

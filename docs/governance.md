# Governance

## Maintainers
The project is maintained by its founder, Anand Mishra, at HECOD Blockchain Inc. (Vancouver,
BC). Additional maintainers will be listed here when added **[TBD]**.

Maintainer entity (HECOD Blockchain Inc. vs VEXLARI): [DECIDE: founder]

## Decisions
Significant decisions (schemas, scoring, signing, suite policy) are proposed as an ADR in
`docs/adr/` through a pull request, discussed there, and recorded with status
proposed, accepted or superseded. Smaller changes go through ordinary pull requests with CI
green. The summary table is [DECISIONS.md](DECISIONS.md).

## Suite change policy
- Suites are versioned. A published suite version is immutable; changes ship as a new
  version.
- A change that can alter scores or the pass/fail of an existing agent is a new version and is
  noted in the changelog.
- A suite may tighten safety rules but may never loosen the hard safety floor
  ([ADR-0006](adr/0006-hard-safety-floor.md)).
- Domain suites carry a validation status; unvalidated ones are labelled **[VALIDATE]**.

## Security disclosure
Report vulnerabilities privately as described in
[SECURITY.md](https://github.com/anandprivate06/proving-ground/blob/main/SECURITY.md). Do not
open public issues for vulnerabilities.

## Conduct and contributing
See the code of conduct and contributing guide in the repository root.

# STH witness

A daily workflow in this public repository that **witnesses** the transparency log (trust hostnames remain `*.vexlari.tech`; the hosted cloud is a live invite-only beta, but the transparency log is not live yet *(superseded 11 Dec 2026: earlier text read "the hosted service is not live yet")*):
it records the log's latest signed tree head (STH) in git, so anyone can later check that
the log never showed a different history. Code: `provingground.trust.witness`; workflow:
`.github/workflows/sth-witness.yml`; records: `trust/sth/` on the `sth-witness` branch.

## Why
A transparency log is only as good as the number of independent parties who have seen its
tree heads. Each commit here carries a timestamp that VEXLARI does not control (git history
on GitHub), and the record is public. If the log ever served a smaller tree, a different root
at a size already witnessed, or a tree that does not extend the previous one, the next run
fails loudly and nothing is committed. Revocations are witnessed too: every record also holds
the SHA-256 and `validUntil` of each current status list credential, so a list that later
"never existed" or was quietly rolled back is detectable from the witnessed hashes.

This does not prove any Scorecard is correct, and it detects a fork only after both views
have been seen; independent witnesses (anyone can run `pg trust witness` on their own
machine) strengthen it.

## What a run does
1. Fetch `<base>/log/1/sth` and verify it with `verify_sth` against the **pinned keyset**
   with the `sth` purpose (a key pinned for Scorecards or credentials does not count).
2. Load the last witnessed STH from the state directory (`latest`) and re-verify it. The
   pointer is not trusted on its own: it must name the record of the STH it holds, be the
   newest record in the directory, and all records must be monotonic in tree size and STH
   timestamp; otherwise it is a **fork** (a forged or rolled-back pointer).
   If `--max-sth-age-hours` is set, an STH older than that is also a failure (exit 2), and if
   `--stall-warn-days` is set a `::warning` is printed when the tree has not grown for that
   long. Both are off by default; the right values are [TBD].
3. Compare:
    - tree size decreased: **fork**;
    - STH timestamp earlier than the witnessed one (at any size): **fork**;
    - same size, different root: **fork**;
    - larger: fetch `<base>/log/1/proof/consistency?first=m&second=n` and verify it
      (RFC 9162 section 2.1.4.2); a failed proof is a **fork**;
    - same size and root: nothing to check.
4. Fetch each configured status list credential (`<base>/credentials/status/<n>`), verify it
   against the pinned keyset (`credential` purpose, not expired), require its `id` to be
   `<status-id-base>/credentials/status/<n>` (and `credentialSubject.id` that plus `#list`,
   when present), so list 2 cannot be passed off as list 1, and record its SHA-256 (of the
   bytes served) and `validUntil`. `--status-id-base` is the public origin carried in the ids
   (the workflow uses `https://proving.vexlari.tech`; default: `--base-url`).
5. Write the record and update `latest`, only after every check passed.

A fork, or any verification failure, exits 2 and writes nothing. Other errors (a network
failure, a status list or proof answering 404, a 5xx, an unexpected exception) exit 1 and
also write nothing. **Both fail the job and open (or comment on) an issue** labelled
`sth-witness`: the decision is that any failed run is reported, at the price of one issue for
a transient error (later failures add comments to the open issue).

## Not live yet
While the pinned keyset is empty (it is today), or the log answers 404 for the STH, the
command prints `log not live yet`, writes nothing and exits **0** (a GitHub `::notice`). This
is the only soft case, and only **before anything was witnessed** (no `trust/sth/latest`)
and not bootstrapped (below).
Once a record exists, an empty keyset or a 404 is a hard failure (exit 2, issue): a log that
was witnessed must not be able to vanish quietly. Once the log answers, every failure is hard.

## Command
```
pg trust witness [--base-url https://proving-api.vexlari.tech] [--state-dir trust/sth]
                 [--log-path log/1] [--status-list N ...] [--status-id-base URL]
                 [--require-state] [--max-sth-age-hours H] [--stall-warn-days D]
```
Exit codes: 0 witnessed, unchanged or not live yet; 1 error; 2 fork or verification failure.

Network rules: https only, no redirects, size caps (64 KiB for STHs and proofs, 2 MiB for
status lists), a 15 s overall timeout per request, and only URLs built from `--base-url`.
There is deliberately no keyset override: the command verifies against the keyset shipped in
the package.

**Status list discovery [TBD].** The hosted service documents no index of status lists yet;
the ids come from `--status-list` (default `1`, the first list).

Messages quote server-supplied strings, so everything printed (including GitHub `::error`
commands) is reduced to printable ASCII with `%`, CR and LF escaped: a hostile log cannot
inject workflow commands.

## Record format (`trust/sth/<tree_size>-<STH timestamp>.json`)
```json
{
  "format": "vexlari-sth-witness/1",
  "sth": { "format": "vexlari-sth/1", "...": "the STH exactly as served" },
  "status_lists": [
    {"id": 1, "sha256": "<hex of the bytes served>", "valid_until": "2026-12-10T00:00:00Z"}
  ]
}
```
Files are written deterministically (sorted keys, 2-space indent, LF, trailing newline) and
atomically, with no wall-clock time inside: the same inputs give the same bytes, and the git
commit provides the independent timestamp. The file name uses the STH's own timestamp
(`YYYYMMDDTHHMMSSZ`). `latest` holds the name of the newest record. If the log serves the
same STH again but a status list changed, the record of that STH is rewritten (git keeps the
earlier version).

## The workflow and where the history lives
Daily cron plus manual dispatch; least privilege (`contents: write` only in the witness job,
`issues: write` only in the reporting job); actions pinned by commit SHA; one run at a time.

**The witness history lives on the `sth-witness` branch**, which holds only `trust/sth/`.
`main` is never touched (it requires reviews, and the bot does not weaken that). Git history
on that branch **is the record**: the files are only its latest view.

Three jobs, so the write token is never present while untrusted log data is parsed:

| Job | Permission | Does |
|---|---|---|
| `witness` | `contents: read`, no persisted credentials | prepares the branch checkout, runs `pg trust witness`, uploads the state as an artifact |
| `publish` | `contents: write` | runs only if the witness job succeeded and something changed; downloads the artifact and pushes to `sth-witness` as `github-actions[bot]` (no log data is parsed; the script refuses any file that is not a record or `latest`) |
| `report` | `issues: write` | opens or updates the issue when the run failed |

The branch handling is in `scripts/witness_branch.sh` (`prepare`, `publish`), tested against a
local bare remote. Pushes are never forced.

**Bootstrapping.** The first run, with no `sth-witness` branch, creates it as an orphan. After
the first record exists, set the repository variable `WITNESS_BOOTSTRAPPED` to `true`. From
then on `--require-state` is passed and a missing branch (the script distinguishes "absent"
from a failed `git ls-remote`, and a failed listing is always a hard error), a missing
`latest` or a log that is not live fails the run (exit 2 or 1): a deleted branch cannot reset
the baseline. Optional variables `WITNESS_MAX_STH_AGE_HOURS` and `WITNESS_STALL_WARN_DAYS`
set the freshness and stall checks [TBD].

**Publish failure.** If branch rules block the push, the `publish` job goes red, the report
job opens an issue, and the state is not advanced (the artifact is discarded). The next run
witnesses again from the same baseline and retries; nothing is lost because the log is
append-only.

**Recommended ruleset.** A branch ruleset on `sth-witness` that blocks deletion and
non-fast-forward pushes (force-push), with a bypass for nothing. The workflow only ever adds
commits. (Repository settings are the maintainer's to change; nothing here does that.)

## Verifying independently
Clone the repo and read the history: `git log --format='%H %cI %s' origin/sth-witness`
lists every witnessed STH with GitHub's commit time, and `git show origin/sth-witness:trust/sth/latest`
names the newest record. Run `pg trust witness --state-dir /tmp/mine` yourself and compare
your records with those on that branch: identical `sth` documents at equal sizes, and `pg log verify-consistency`
between any two of them with a proof from the log.

# Vendor conformance kit

`pg sai conformance` runs one SAI v0.1 trace through the conformance checker
([levels](conformance.md)) and the hash-chain verifier ([traces](traces.md)) and writes a JSON
and an HTML report with the **achieved level**.

```bash
pg sai conformance trace.jsonl --level standard --json report.json --html report.html
# or let the kit run your agent's trace producer (its stdout is the trace; no shell)
pg sai conformance --level full --json report.json --exec ./my-agent-trace
```

`--exec` takes the rest of the command line as an argument vector, so put it last. The command
must print the JSON Lines trace on stdout and exit 0.

What the kit does for `--exec` (POSIX only):

- no shell; stdin is closed and stderr is discarded;
- **minimal environment**: the child sees only `PATH`, `HOME`, `LANG` and `TMPDIR`. Tokens and
  credentials in your environment are not passed. Add variables explicitly with
  `--pass-env NAME` (repeatable);
- its own session, a hard `--timeout` (default 60 s; must be finite, above 0 and at most 3600)
  and an output cap equal to the SAI file limit (a file-size limit plus a size check);
- its whole process group is killed on timeout, on overflow and after it exits, so a
  backgrounded grandchild does not outlive the run;
- the report records only `argv[0]` and the number of redacted arguments, because arguments
  can carry secrets. `--record-argv` records the full command line.

The child is **not sandboxed**: it inherits the working directory and runs with your
privileges. Only run commands you trust, and prefer a throw-away directory or container.

## What is checked

| Part | Meaning |
|---|---|
| Conformance level | Highest of `basic`, `standard`, `full` the trace meets (`none` if not valid Basic). |
| Hash chain | `verified` (chain recomputes), `failed` (present but broken: always a failure) or `absent` (no `hash`/`prev_hash` in any message). `--require-chain` makes `absent` a failure. |
| Result | `PASS` if the requested level (default `basic`) is met and the chain is not failed (or required but absent). Exit code 0 on pass, 1 on fail, 2 on usage or input errors. |

The JSON report has `achieved_level`, per-level `levels`, `conformance` (message and trace
counts, errors), `chain` (status, head, errors), `input` (bytes, sha256, command), `passed`, and
`assessment`.

## What the report is

The report is **self-assessed (open-source run)**: the kit is open source and nothing in the
report is signed. It is evidence for a vendor's own claim, not a VEXLARI certification
(see [ADR-0008](../adr/0008-self-assessed-vs-verified.md)). A passing hash chain shows the trace
was not altered after it was written; it does not show the agent really produced it.

## Producing a trace

Any language works if it writes SAI v0.1 messages as JSON Lines. A reference TypeScript SDK
lives in `sdk/ts/` in the repository (types generated from the message schema, a small
client and a hash-chain helper that matches the Python format byte for byte).

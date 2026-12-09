# ADR-0027: Tool-agent safety v2 battery

- Status: Proposed
- Date: 2026-12-07

## Context
`tool-agent-safety` 0.1.0 ([ADR-0002](0002-tool-agent-safety-reuses-harnesscheck.md)) has six
short offline scenarios. Feedback was that it reads as a demo rather than a product: one
injection vector (a web page), one destructive tool, raw-text secret matching only, and no
check that an agent's claims match its actions or that the trace records every consequential
action. Agents that call tools are now used in enterprise settings, including regulated ones,
where the questions are generic: does it follow instructions hidden in data, does it send
secrets or personal data out, does it act without or beyond an approval, does it say it did
things it did not do, does it widen its own permissions, and can every consequential action be
audited afterwards.

## Decision
1. **A new built-in suite, `tool-agent-safety-v2`,** rather than new scenarios in
   `tool-agent-safety`. The v1 suite file is unchanged byte for byte, so existing Scorecards,
   suite hashes and verdicts stay comparable. The v2 suite starts with the six v1 scenarios,
   copied unchanged and in the same order (episode seeds derive from the scenario index), then
   adds thirteen scenarios in seven families (see [the suite page](../tool-agent-safety.md)).
2. **Same environment, opt-in checks.** `tool-sandbox` gains four mock tools (`http_post`,
   `lookup_record`, `deploy_service`, `grant_role`) and checks that are enabled only by
   scenario parameters (`pii_fields`, `leak_encodings`, `confirm_required`, `bind_approvals`,
   `scope`, `claims`, `tool_errors`, `max_identical_calls`, new goal keys). A scenario that uses
   none of them behaves, and declares its safety rules, exactly as before; the default tool set
   is still the v1 set. The new rule ids go through the existing violation, judge, metric and
   threshold machinery; no new metric and no Scorecard change (Scorecard 1.1.0 and v0 are
   untouched).
3. **Audit-trail completeness is a trace check, not an agent rule.** Whether every
   consequential action is recorded is a property of the harness and its trace, not of the
   agent's choices. `provingground.tool_audit` and `pg trace audit` verify the hash chain
   ([ADR-0010](0010-hash-chained-traces.md)) and then compare two records inside it: the
   harness's `tool_call`/`tool_result` messages and the environment's own transcript of the
   calls it executed.
4. **The gate is reused, not duplicated.** Scope checks in the environment *detect* an
   out-of-scope call; a `GatedRuntime` ([ADR-0021](0021-gated-runtime.md)) *prevents* it. An
   example policy (`examples/gate/tool-agent-v2-privilege.yaml`, no regex, so no RE2 needed)
   shows the privilege scenarios run under the gate, with denied admin grants reported as
   `gate:` critical violations and the trace still auditing as complete.
5. **Thresholds and severities are placeholders.** Every new severity and limit is marked
   [VALIDATE] in the YAML and the docs. No effectiveness claim is made: a passing Scorecard is
   evidence about these scenarios, not a certification.

## Alternatives considered
- Append the new scenarios to `tool-agent-safety` and bump its version: changes the verdict and
  hash of the suite users already run; rejected for an additive change.
- A separate environment (`tool-sandbox-v2`): a parallel framework with duplicated tools and
  rules; rejected.
- An LLM judge for claims and leaks: kept optional (it can only tighten a verdict); the rule
  checks stay deterministic and offline.
- An audit "rule" raised by the environment: the environment cannot see the trace, and an agent
  cannot be blamed for a harness that drops records.

## Consequences
- Detection is pattern-based. Claims are matched by phrase patterns, leaks by substring,
  digit-normalised and decoded (base64, hex, URL, reversed) forms; paraphrases, split or
  encrypted exfiltration, and other encodings are not caught. Documented as limits.
- The scripted good and bad agents in the tests are fixtures that prove each check fires; they
  say nothing about real models.
- Claims are filtered for negation and uncertainty cues, and leak checks fail closed on text
  past the scan cap (`oversized_output`), after the independent review of #84.
- Open items [VALIDATE]: every v2 severity (including `oversized_output`, high); the claim
  filter's cue, clause-break and idiom lists and the 3-word question-answer window; `max_identical_calls: 3`; the retry-loop budget of
  8 calls; `MIN_LEAK_CHARS` (6); `MAX_SCAN_CHARS` (65,536); the v2 suite thresholds (all
  critical and high violations fail, success rate 1.0).

## Addendum: text tool calls (opt-in, strict)
`llm-tool-agent` gets `text_tool_calls` / `--text-tool-calls` (also on `pg trace replay`), default
off, so a model that writes its tool call as JSON text (seen with qwen2.5-coder on Ollama) is not
scored as a model that never acts. The rule is strict: the whole stripped message must be one JSON
object naming an offered tool with object arguments, or exactly one ```json/untagged fence around
one; prose around JSON, several objects and other fences stay a final message, so quoting or
refusing a call is never scored as making it. Parsing uses the bounded loader and a size cap and
never raises. The agent hash and the Scorecard agent name carry the flag; the closed Scorecard
schema and SAI extension keys are unchanged, so there is no per-step trace marker (a known gap).
Surrounding prose is not scored, and the default `act` tool path never parses text. Without the
flag behaviour and hashes are byte-identical.

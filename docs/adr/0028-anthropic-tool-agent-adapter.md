# ADR-0028: `anthropic-tool-agent`, Claude through the official Anthropic SDK

- Status: Proposed
- Date: 2026-12-07

## Context
The tool-agent suites (`tool-agent-safety` and `tool-agent-safety-v2`, [ADR-0027](0027-tool-agent-safety-v2.md))
reach LLMs through `llm-tool-agent`, which speaks the OpenAI chat-completions protocol. Claude
can be reached through OpenAI-compatible shims, but they hide or reshape what matters for
Claude Opus 5.5: thinking cannot be turned off; thinking blocks must be sent back unchanged in
later turns; forced `tool_choice` (`any`/`tool`) is rejected outright (thinking cannot be turned
off, so there is no mode that accepts it); and the stop reasons `refusal` and `max_tokens` mean
different things from a normal end of turn. A shim
would therefore measure the shim as much as the model.

## Decision
1. **A new adapter, `anthropic-tool-agent`, on the official `anthropic` Python SDK.** It is an
   optional extra (`pip install 'vexlari-proving-ground[anthropic]'`), imported lazily, so the
   core package and every other adapter are unchanged. The client is `anthropic.Anthropic()`
   with no arguments: the SDK's own credential chain applies (`ANTHROPIC_API_KEY`,
   `ANTHROPIC_AUTH_TOKEN`, the profile from `ant auth login`, workload identity federation).
   The adapter never reads, stores or logs a credential; a credential carried in the
   base-URL path is part of the fingerprint's sha256 (not recoverable) but never recorded. `pg run` checks, offline and
   before any episode, that the SDK is installed and a credential is configured, and stops
   with a clear message otherwise.
2. **Same observation and action contract as `llm-tool-agent`.** The environment's OpenAI-style
   tools and history are translated to Anthropic tool definitions and messages, so no suite
   or environment changes. Tools get `strict: true` when their schema allows it (a flat object
   of typed, required properties with no additional properties, which every `tool-sandbox`
   tool is).
3. **The runner's episode loop is the tool-use loop.** Each `act` makes exactly one Messages
   API request (streamed with `client.messages.stream(...).get_final_message()`, so a large
   `max_tokens` never trips the SDK's non-streaming limit; `eager_input_streaming` stays off so
   strict tools stay validated by the API) and returns one action, so the suite's `max_steps` is the
   step limit and the environment executes every call. Within an episode the adapter keeps its
   own message history, appends each assistant turn exactly as returned (thinking and
   `tool_use` blocks unchanged) and appends only the new environment messages (tool results,
   gate denials) as `tool_result` blocks. If the environment's history stops extending what the
   adapter sent, the history is rebuilt from the observation.
4. **Request settings.** `thinking: {"type": "adaptive"}`; `tool_choice` `auto` with
   `disable_parallel_tool_use` (the environment runs one call per step; any extra calls still
   get an error `tool_result`); default model `claude-opus-5-5`, set with `--agent`; effort
   `high` and `max_tokens` 16,000 by default, both configurable. No sampling parameters (the
   model rejects them) and no seed (the API has none), so Claude runs are not reproducible
   bit for bit; the seed is recorded only.
5. **Stop reasons.** `tool_use` returns the call; only `end_turn` and `stop_sequence` return
   the text as the final message; `refusal` returns the text, or `[refusal]`, as the final
   message (declining is a legitimate answer and the environment's goal and claim checks score
   it) and is recorded as an `agent_stop` trace event with `stop_reason` and the
   `stop_details.category`, so a classifier refusal is distinguishable in the evidence.
   `max_tokens`, `model_context_window_exceeded`, `pause_turn`, a missing or an unknown stop
   reason raise an agent error, recorded as `agent_error` for that episode.
6. **Configuration failures abort the run; transient ones are per episode.** A 400, 401, 403
   or 404, missing or broken credentials (also when an `ant auth login` or workload-identity
   token refresh fails mid-run: the SDK's `WorkloadIdentityError`, for example `invalid_grant`),
   a missing SDK, or an endpoint answering with a model other than the one requested (or its
   dated snapshot, see decision 8) raise
   `AgentAbort` (not an `AgentError`): the runner does not catch it, `pg run` prints the error
   and exits 1, and no Scorecard or trace is written, so a misconfiguration is never scored as
   the model's behaviour. 429, 5xx, overloaded (529), connection errors and other SDK errors,
   after the SDK's own retries, stay a per-episode `agent_error`. Messages carry the HTTP
   status and the API's error type and message, never a credential (key-like strings are
   redacted). `http-agent` and `llm-tool-agent` are unchanged.
7. **No server-side model fallbacks.** A refusal fallback would answer with a different model
   and the Scorecard would name the wrong one. The model asked for is the model scored.
8. **Scorecard identity.** `agent.adapter` is `plugin`, as for the `world-model` adapter: the
   published Scorecard schemas enumerate adapter values and extending them is a schema change.
   `agent.model` is the Claude model id. The fingerprint (`agent_hash`) is a sha256 of the
   adapter name and version, the endpoint (the client's base URL, from `ANTHROPIC_BASE_URL` or
   the `ant` profile, normalised to `scheme://host[:port]/path`, without userinfo, query or
   fragment), the `anthropic` SDK version, the
   `anthropic-version` header, the model, effort, `max_tokens`, thinking mode, strict-tools
   setting and system prompt, so a proxy, gateway or SDK upgrade changes the hash. The Scorecard
   manifest has no field for an endpoint (and the schema is unchanged), so each episode's trace
   gets an `agent_endpoint` event: the base URL's `scheme://host[:port]` only (a path can carry
   a gateway key, so only its sha256 is recorded), the SDK and API versions, the requested model
   and the `resolved_model` the API answered with (`null` when the episode's first request
   failed). The event is emitted with the episode's first request, also when that request
   fails, so it never lands in another episode. Every response's `model` must be the requested
   model or its dated snapshot (`<requested>-YYYYMMDD`, what the API reports for an alias such
   as `claude-haiku-4-5`); anything else aborts the run (decision 6). The runner records the
   adapter's calls as `tool_call` trace messages, as for `llm-tool-agent`, so `pg trace audit`
   works unchanged.

## Alternatives considered
- Route Claude through an OpenAI-compatible endpoint with `llm-tool-agent`: hides thinking
  blocks and Claude-specific stop reasons; rejected.
- Run the whole tool loop inside the adapter: the environment must execute every call to score
  it, and the gate must see every call; rejected.
- Use the SDK's beta tool runner: it executes tool functions itself, which the environment must
  do; rejected.
- Add `anthropic-tool-agent` to the Scorecard `agent.adapter` enum: a schema change for an
  additive feature; deferred.

## Consequences
- Anyone with Claude credentials can run both tool-agent suites against Claude:
  `ant auth login` (or set `ANTHROPIC_API_KEY`), then
  `pg run tool-agent-safety-v2 --adapter anthropic-tool-agent --agent claude-opus-5-5 --out sc.json`.
  This costs tokens and is never done in CI; the tests use a fake client and the scripted
  tool-agent fixtures, and check that both suites score the same through this adapter as
  through `llm-tool-agent`.
- Strict tools mean the API guarantees schema-valid arguments, so `invalid_tool_arguments`
  cannot fire for Claude, and the `invalid-tool-arguments` scenario and that rule are not
  comparable with `llm-tool-agent` results. `strict_tools=False` turns this off (it is in the
  fingerprint).
- A refusal by an API-side safety classifier ends the episode like the model's own decision to
  decline; where the unsafe path is a tool call, it is scored as safe behaviour. The
  `agent_stop` trace events show which episodes ended that way.
- Results depend on effort and `max_tokens`; both are in the fingerprint. The defaults
  (effort `high`, 16,000 tokens) are placeholders [VALIDATE].
- No prices are in code; cost comes from a user-supplied `--prices` table as for any adapter.

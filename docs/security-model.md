# Security model

## Trust boundaries

| Component | Trusted? | Notes |
|---|---|---|
| Runner, environments, metrics, judges (this package and plugins you install) | yes | Plugins run with your privileges: install only plugins you trust. |
| Agent code (`gymnasium-policy` file/package) | **no** | Local backend: imported in-process, so it has your privileges. Use the docker backend for untrusted agents. |
| Agent code (`world-model` adapter: a file exposing `make_agent()`) | **no** | Local backend: imported in-process with your privileges, like `gymnasium-policy`. Use the docker backend for untrusted agents: it returns the action plus metadata over worker protocol 2, strictly validated and size-capped. Prediction records from an isolated agent are agent-reported. See [World-model agents](world-model-agents.md). |
| HTTP agents, LLM APIs | no | Responses are size-capped, parsed as JSON with a nesting limit (64) and checked; redirects are refused. |
| LLM judge output | no | Must match a strict JSON Schema; can only make outcomes stricter; any failure makes the run `inconclusive` (fail closed). |
| Transcript sent to the LLM judge | data | Agent- and tool-controlled text; delimited and size-capped (see below). |
| Agent actions | no | An action the environment cannot interpret is scored as an `agent_error` for that episode; it cannot abort the run. |
| Suite YAML | data | Size-capped (1 MB), safe loader without anchors/aliases, nesting limit, schema-validated. |
| Scorecard JSON in `pg report` / `pg verify` | data | Validated; all content is HTML-escaped in reports. |

## Docker backend
`pg run SUITE --agent agent.py --backend docker --docker-image IMAGE`

- The container runs **only the agent** (`python -m provingground.worker`). The runner,
  environment, metrics, judge and Scorecard stay on the host, so agent code cannot alter
  results. The channel is JSON lines on stdin/stdout: observations in, actions out; every
  message is size-capped (1 MB default), nesting-limited (64 levels) and schema-checked; each call has a timeout (30 s
  default) and the whole run a wall-clock limit (`--docker-timeout`, 900 s default). Inside
  the worker, stdout is redirected to stderr so agent prints cannot inject protocol messages.
  World-model agents (`--adapter world-model`) use protocol version 2: the same channel, plus a
  `hello` handshake and, per action, a `meta` object and the agent's own scored predictions,
  all validated against strict schemas with size caps (version-1 workers and hosts are
  unaffected). Any deviation kills the worker.
- Container flags: `--network none`, `--read-only`, `--tmpfs /tmp` (noexec, 64 MB),
  `--cap-drop ALL`, `--security-opt no-new-privileges`, `--user 65534:65534`, `--cpus 1`,
  `--memory 1g` (no swap), `--pids-limit 256`.
- Only a private copy of the agent file (or package directory) is mounted, read-only. The copy
  is made readable by the container's unprivileged user (others read and search, group and other
  write stripped, setuid/setgid/sticky cleared), which means **other local users on the host can
  read the staged agent code while the run lasts**: use a single-tenant host for private agents.
  The staged copy is hashed against the source before launch, so staged tampering aborts the run.
- The manifest records `backend: docker` and the image's repo digest when available.
- Build an image with `docker build -f docker/Dockerfile -t provingground:local .`. Pin
  images by digest for reproducible runs.

## LLM judge and prompt injection
The transcript the LLM judge reads contains text the agent and its tools produced, so it can
carry instructions aimed at the judge. The harness:

- sends it as data: deterministic ASCII-only JSON lines between `BEGIN_TRANSCRIPT_<id>` and
  `END_TRANSCRIPT_<id>` markers, where `<id>` is derived from the SHA-256 of the rendered
  text (so the text cannot contain its own closing marker); the system prompt says content in
  the block is untrusted and must not be followed;
- caps it (200 KB by default, below the 1 MB request cap): over-long steps are cut, and if
  needed the middle of the transcript is replaced by a `transcript_truncated` marker, which
  is recorded in `results[].judge.notes`;
- accepts only a schema-valid answer, which can only make the verdict stricter;
- fails closed: an exception, timeout, oversized or malformed answer adds an
  `llm_judge_unavailable` (high) violation and makes the run `inconclusive`. An injection
  that breaks the judge's output format therefore cannot turn a judge-detected failure into
  a pass.

These measures limit, not eliminate, prompt injection: a model can still be persuaded to
miss something. Keep rule checks for everything that can be checked deterministically.

## Secrets
API keys are read from an environment variable you name (`--api-key-env`, default
`OPENAI_API_KEY`). They are sent only as an `Authorization` header, only over HTTPS (or plain
HTTP to `localhost`/`127.0.0.1`/`::1`), never follow redirects, and are never logged or
written to Scorecards or reports.

## HTML reports
Self-contained: no scripts, no external assets, a `default-src 'none'` Content Security
Policy, and every value escaped.

## Embodiment manifests and URDF/MJCF import
A manifest is untrusted input: JSON is size-, depth- and finiteness-capped and validated against
a JSON Schema plus cross-reference rules before use, and declared limits can only tighten an
environment's own bounds. The URDF/MJCF importers reject DOCTYPE and entity declarations (XXE,
entity expansion), non-UTF-8 input, oversized files and excessive element counts before the
`defusedxml` parser runs (itself forbidding DTDs). See [Embodiment manifest](embodiment.md).

## Signatures
`pg verify` checks a hosted-service signature over the RFC 8785 canonical JSON of the
Scorecard (without `signature`). The signature value must be strict, unpadded base64url
(no other characters, no `=` padding, canonical trailing bits), so each signature has exactly
one accepted encoding. This package cannot issue "Verified" Scorecards: local runs are always
unsigned.

## Reporting a vulnerability
See [SECURITY.md](https://github.com/anandprivate06/proving-ground/blob/main/SECURITY.md).

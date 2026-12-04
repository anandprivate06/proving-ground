# @vexlari/proving-ground-sai (reference SDK, TypeScript)

Emit [SAI v0.1](../../docs/sai/index.md) messages from a TypeScript/JavaScript agent, with the
hash chain of `pg trace verify`. Reference code: **not published to npm**.

```ts
import { SaiClient, fileSink } from "./src/index.js";

const sai = new SaiClient({ agentId: "my-agent", agentVersion: "1", suite: "demo" }, "my-env", fileSink("trace.jsonl"));
sai.observation({ observation: [0, 1] });
const id = sai.toolCall("search", { q: "x" });
sai.toolResult(id, { ok: true }, { metrics: { latency_ms: 12 } });
sai.action({ message: "done" }, { domain: "tool-agent", metrics: { tokens: 5 } });
```

Then check it: `pg sai conformance trace.jsonl --level full --html report.html`.

- Types: `src/generated/message.ts` is generated from `schemas/sai/v0.1/message.schema.json`
  and `src/generated/message-v0.2.ts` from `schemas/sai/v0.2/message.schema.json`
  (`npm run gen:types`; CI runs `npm run check:types`).
- SAI v0.2 ([world-model extension](../../docs/sai/world-model-extension.md)): pass
  `worldModel` / `escalationFlag` on `action` and `tool_call` messages; such messages are
  written as `"sai_version": "0.2"` (or set `saiVersion: "0.2"` for the whole trace).
  `shiftContext` is harness-only and is refused on agent messages (`PlacementError`). The v0.2
  fixture `test/fixtures/ts-trace-v02.jsonl` is verified by the Python tests and meets SAI-WM.
- Hash chain: `src/chain.ts` uses the `canonicalize` package, pinned to 2.1.0 (RFC 8785). Fixtures written by the
  Python reference are verified byte for byte in `test/`; the trace the SDK writes
  (`test/fixtures/ts-trace.jsonl`) is verified by the Python tests.
- The SDK rejects values that cannot be canonicalised (NaN, lone surrogates, `undefined`,
  non-plain objects such as `Date`, `Map` or class instances, nesting over 32) instead of rewriting them as the Python recorder does. Integers of 2^53 or
  more should be sent as strings.
- Scripts: `npm run typecheck`, `npm run build`, `npm test`.

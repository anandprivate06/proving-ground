// Compile-only check (`npm run typecheck`): code written against the v0.1 SDK keeps compiling
// unchanged. Not a vitest file; it is never executed.
import { SaiClient, TraceWriter } from "../src/index.js";
import type { AppendOptions, SAIV01Message } from "../src/index.js";

export function v01Usage(): SAIV01Message[] {
  const client = new SaiClient({ agentId: "legacy" }, "env-1");
  const m: SAIV01Message = client.action({ action: 1 }, { metrics: { latency_ms: 1 } });
  const o: SAIV01Message = client.observation({ observation: [0] });
  const writer = new TraceWriter({ agentId: "legacy", traceId: "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa" });
  const opts: AppendOptions = { domain: "generic" };
  const e: SAIV01Message = writer.append("event", "env-1", { event: "x" }, opts);
  const all: SAIV01Message[] = writer.messages;
  return [m, o, e, ...all, ...client.trace.messages];
}

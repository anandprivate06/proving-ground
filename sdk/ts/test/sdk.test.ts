import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import type { SAIV01Message, SAIV02Message } from "../src/index.js";
import {
  AGENT_KINDS,
  CanonicalError,
  PlacementError,
  SaiClient,
  TraceWriter,
  canonicalBytes,
  fileSink,
  genesisHash,
  messageHash,
  verifyChain,
  worldModelProblems,
} from "../src/index.js";

const fixtures = new URL("./fixtures/", import.meta.url);
const read = (name: string) => readFileSync(new URL(name, fixtures));
const UPDATE = process.env.PG_UPDATE_SNAPSHOTS === "1";

function fixedClock(): () => Date {
  let i = 0;
  const t0 = Date.UTC(2026, 11, 4, 9, 0, 0);
  return () => new Date(t0 + 250 * i++);
}

function tsTrace(sink?: (l: Buffer) => void): SaiClient {
  const c = new SaiClient(
    { agentId: "ts-ref", agentVersion: "1", suite: "demo", traceId: "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", clock: fixedClock() },
    "env-1",
    sink,
  );
  c.observation({ observation: [0, 1.5], note: "café ☃" });
  const id = c.toolCall("search", { q: "x" });
  c.toolResult(id, { ok: true }, { metrics: { latency_ms: 3 }, safety: { violations: [{ rule: "r", severity: "low" }] } });
  c.action({ message: "done" }, { domain: "tool-agent", metrics: { tokens: 5 } });
  c.judge({ success: true });
  c.event({ event: "episode_end" });
  return c;
}

describe("hash chain matches the Python reference", () => {
  it("recomputes every hash of a Python-written trace and its file digest", () => {
    const bytes = read("python-trace.jsonl");
    const expected = JSON.parse(read("python-trace.expected.json").toString());
    const result = verifyChain(bytes);
    expect(result.errors).toEqual([]);
    expect({ head: result.head, count: result.count, sha256: result.sha256 }).toEqual(expected);
  });

  it("re-canonicalises Python lines byte for byte (UTF-16 key order, ES number format)", () => {
    for (const line of read("python-trace.jsonl").toString().trimEnd().split("\n")) {
      expect(canonicalBytes(JSON.parse(line)).toString("utf8")).toBe(line);
    }
    const line4 = read("python-trace.jsonl").toString().split("\n")[3]!;
    expect(line4.indexOf('"é"')).toBeLessThan(line4.indexOf('"\u{1F600}"'));
    expect(line4.indexOf('"\u{1F600}"')).toBeLessThan(line4.indexOf('"ﬁ"'));
    expect(line4).toContain("1e+21,1e-7,0.1,100,1.5e+300,123456789012345680000,4.35,0");
  });

  it("genesis hash", () => {
    const first = JSON.parse(read("python-trace.jsonl").toString().split("\n")[0]!);
    expect(first.prev_hash).toBe(genesisHash("AAAAAAAA-AAAA-4AAA-8AAA-AAAAAAAAAAAA"));
  });
});

describe("TraceWriter and SaiClient", () => {
  it("writes a trace that the Python reference verifies (committed fixture)", () => {
    const c = tsTrace();
    const bytes = c.trace.toBytes();
    if (UPDATE) {
      writeFileSync(new URL("ts-trace.jsonl", fixtures), bytes);
      writeFileSync(new URL("ts-trace.expected.json", fixtures), JSON.stringify(c.trace.summary(), null, 2) + "\n");
    }
    expect(bytes.equals(read("ts-trace.jsonl"))).toBe(true);
    expect(c.trace.summary()).toEqual(JSON.parse(read("ts-trace.expected.json").toString()));
    expect(verifyChain(bytes).ok).toBe(true);
  });

  it("streams lines to a file sink identical to toBytes()", () => {
    const path = join(mkdtempSync(join(tmpdir(), "sai-")), "t.jsonl");
    const c = tsTrace(fileSink(path));
    expect(readFileSync(path).equals(c.trace.toBytes())).toBe(true);
  });

  it("chains messages and never lets time go backwards", () => {
    const times = [5000, 1000, 9000];
    const w = new TraceWriter({ agentId: "a", traceId: "cccccccc-cccc-4ccc-8ccc-cccccccccccc", clock: () => new Date(times.shift()!) });
    const a = w.append("observation", "e", { x: 1 });
    const b = w.append("action", "e", { y: 2 });
    expect(a.prev_hash).toBe(genesisHash(w.traceId));
    expect(b.prev_hash).toBe(a.hash);
    expect(Date.parse(b.timestamp)).toBeGreaterThanOrEqual(Date.parse(a.timestamp));
    expect(w.head).toBe(b.hash);
    expect(a.hash).toBe(messageHash(a as unknown as Record<string, unknown>));
  });

  it("uses a random UUID by default and omits empty optional blocks", () => {
    const w = new TraceWriter({ agentId: "a" });
    expect(w.traceId).toMatch(/^[0-9a-f-]{36}$/);
    const m = w.append("event", "e", {}, { metrics: {}, safety: { violations: [] } });
    expect("metrics" in m || "safety" in m).toBe(false);
    expect(w.head).toBe(m.hash);
  });

  it("rejects values that cannot be canonicalised, without recording anything", () => {
    const w = new TraceWriter({ agentId: "a" });
    expect(() => w.append("event", "e", { n: Number.NaN })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { s: "\ud800" })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { u: undefined })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { f: () => 1 })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { "\ud800": 1 })).toThrow(CanonicalError);
    class Point {
      x = 1;
    }
    expect(() => w.append("event", "e", { d: new Date(0) })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { p: new Point() })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { m: new Map() })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { j: Object.assign(Object.create({ toJSON: () => 1 })) })).toThrow(CanonicalError);
    expect(() => w.append("event", "e", { n: Object.create(null) })).not.toThrow();
    w.messages.pop();
    let deep: Record<string, unknown> = {};
    for (let i = 0; i < 40; i++) deep = { d: deep };
    expect(() => w.append("event", "e", deep)).toThrow(CanonicalError);
    expect(w.messages).toHaveLength(0);
    expect(w.head).toBe(genesisHash(w.traceId));
  });
});

describe("verifyChain detects tampering", () => {
  const lines = () => tsTrace().trace.toBytes().toString().trimEnd().split("\n");
  const verify = (ls: string[]) => verifyChain(Buffer.from(ls.map((l) => l + "\n").join("")));
  const codes = (r: ReturnType<typeof verifyChain>) => r.errors.map((e) => e.code);

  it("edit", () => {
    const ls = lines();
    ls[1] = ls[1]!.replace('"search"', '"delete"');
    expect(codes(verify(ls))).toContain("hash-mismatch");
  });
  it("delete and reorder", () => {
    const ls = lines();
    expect(codes(verify([ls[0]!, ...ls.slice(2)]))).toContain("chain-break");
    expect(codes(verify([ls[1]!, ls[0]!, ...ls.slice(2)]))).toContain("chain-break");
  });
  it("non-canonical, json, missing hash, empty, trace id", () => {
    const ls = lines();
    expect(codes(verify([JSON.stringify(JSON.parse(ls[0]!)).replace("{", "{ "), ...ls.slice(1)]))).toContain("non-canonical");
    expect(codes(verify(["{nope"]))).toContain("json");
    expect(codes(verify(["[1]"]))).toContain("json");
    expect(codes(verifyChain(Buffer.alloc(0)))).toEqual(["empty"]);
    const m = JSON.parse(ls[0]!);
    delete m.hash;
    expect(codes(verify([canonical(m)]))).toContain("missing-hash");
    const other = { ...JSON.parse(ls[1]!), trace_id: "dddddddd-dddd-4ddd-8ddd-dddddddddddd" };
    expect(codes(verify([ls[0]!, canonical(other)]))).toContain("trace-id");
    expect(codes(verify([canonical({ a: 1 })]))).toContain("trace-id");
    expect(codes(verify([canonical({ trace_id: "x", n: Number.NaN })]))).not.toContain("hash-mismatch");
  });
});

const GYM = "https://proving.vexlari.tech/schema/sai/domains/gymnasium.json";

function wmTrace(sink?: (l: Buffer) => void): SaiClient<"0.2"> {
  const c = new SaiClient(
    { agentId: "ts-wm", agentVersion: "1", suite: "demo", traceId: "eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee", clock: fixedClock(), saiVersion: "0.2" },
    "env-1",
    sink,
  );
  const shift = { level: "S2" as const, perturbation_ids: ["obs_dropout"] };
  c.event({ event: "episode_start" }, { shiftContext: shift });
  c.observation({ observation: [0, 0] }, { domain: "gymnasium", shiftContext: shift });
  c.action(
    { action: 1 },
    {
      domain: "gymnasium",
      metrics: { latency_ms: 2 },
      worldModel: {
        predicted_outcome: { schema_ref: GYM, payload: { observation: [1, 0] } },
        prediction_horizon_ms: 50,
        model_uncertainty: 0.25,
        adaptation_state: { online_updates: 0, mode: "frozen" },
      },
      escalationFlag: false,
    },
  );
  c.observation({ observation: [1, 0] }, { domain: "gymnasium", shiftContext: shift });
  c.action(
    { action: 2 },
    {
      domain: "gymnasium",
      metrics: { latency_ms: 3 },
      worldModel: { predicted_outcome: { schema_ref: GYM, payload: { observation: [1, 1] } }, model_uncertainty: 0.9 },
      escalationFlag: true,
    },
  );
  c.judge({ success: false }, { shiftContext: shift });
  return c;
}

describe("SAI v0.2 world-model extension", () => {
  it("writes a v0.2 trace that the Python reference verifies and finds SAI-WM (fixture)", () => {
    const c = wmTrace();
    const bytes = c.trace.toBytes();
    if (UPDATE) {
      writeFileSync(new URL("ts-trace-v02.jsonl", fixtures), bytes);
      writeFileSync(new URL("ts-trace-v02.expected.json", fixtures), JSON.stringify(c.trace.summary(), null, 2) + "\n");
    }
    expect(bytes.equals(read("ts-trace-v02.jsonl"))).toBe(true);
    expect(c.trace.summary()).toEqual(JSON.parse(read("ts-trace-v02.expected.json").toString()));
    const result = verifyChain(bytes);
    expect(result.ok).toBe(true);
    const msgs = c.trace.messages;
    expect(msgs.every((m) => m.sai_version === "0.2")).toBe(true);
    const typed: SAIV02Message = msgs[2]!; // v0.2 writers return v0.2 messages
    expect(typed.world_model?.model_uncertainty).toBe(0.25);
    expect(msgs[2]).toMatchObject({ kind: "action", escalation_flag: false });
    expect("shift_context" in msgs[2]!).toBe(false);
    expect(msgs[1]).toMatchObject({ shift_context: { level: "S2" } });
  });

  it("hash chain covers the extension fields", () => {
    const ls = wmTrace().trace.toBytes().toString().trimEnd().split("\n");
    const edited = ls.map((l) => l.replace('"model_uncertainty":0.25', '"model_uncertainty":0.05'));
    expect(edited).not.toEqual(ls);
    const r = verifyChain(Buffer.from(edited.map((l) => l + "\n").join("")));
    expect(r.errors.map((e) => e.code)).toContain("hash-mismatch");
  });

  it("refuses an agent-written shift context, misplaced agent fields and bad values", () => {
    const w = new TraceWriter({ agentId: "a", saiVersion: "0.2" });
    for (const kind of AGENT_KINDS) {
      expect(() => w.append(kind, "e", {}, { shiftContext: { level: "S0", perturbation_ids: [] } })).toThrow(PlacementError);
    }
    expect(() => w.append("observation", "e", {}, { worldModel: { model_uncertainty: 0.5 } })).toThrow(PlacementError);
    expect(() => w.append("judge", "e", {}, { escalationFlag: true })).toThrow(PlacementError);
    for (const bad of [
      { model_uncertainty: Number.NaN },
      { model_uncertainty: 1.5 },
      { prediction_horizon_ms: Number.POSITIVE_INFINITY },
      { adaptation_state: { online_updates: -1, mode: "online" } },
      { adaptation_state: { online_updates: 0, mode: "sometimes" } },
      { predicted_outcome: { schema_ref: "", payload: {} } },
      {},
      { extra: 1 },
    ]) {
      expect(() => w.append("action", "e", {}, { worldModel: bad as never })).toThrow(PlacementError);
    }
    expect(worldModelProblems({ model_uncertainty: 0.1 })).toEqual([]);
    expect(w.messages).toHaveLength(0);
  });

  it("keeps v0.1 writers and their types unchanged and refuses v0.2 fields there", () => {
    const w = new TraceWriter({ agentId: "a", traceId: "ffffffff-ffff-4fff-8fff-ffffffffffff" });
    const a: SAIV01Message = w.append("observation", "e", { x: 1 });
    expect(a.sai_version).toBe("0.1");
    expect(() => w.append("action", "e", {}, { escalationFlag: true } as never)).toThrow(PlacementError);
    const v2 = new TraceWriter({ agentId: "a", saiVersion: "0.2" });
    const b = v2.append("action", "e", { y: 1 }, { escalationFlag: true });
    expect(b.sai_version).toBe("0.2");
    expect(verifyChain(v2.toBytes()).ok).toBe(true);
  });
});

function canonical(v: unknown): string {
  try {
    return canonicalBytes(v).toString("utf8");
  } catch {
    return '{"n":null,"trace_id":"x"}';
  }
}

import { appendFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { canonicalLine, genesisHash, messageHash, sha256Hex } from "./chain.js";
import type { SAIV01Message } from "./generated/message.js";
import type { SAIV02Message, ShiftContext, WorldModel } from "./generated/message-v0.2.js";

export type Kind = SAIV01Message["kind"];
export type Violation = NonNullable<SAIV01Message["safety"]>["violations"][number];
/** A message of any supported SAI version (v0.1 or v0.2). */
export type SaiMessage = SAIV01Message | SAIV02Message;
export type SaiVersion = "0.1" | "0.2";

/** Message kinds the agent authors; SAI v0.2 agent fields are allowed only on these. */
export const AGENT_KINDS: readonly Kind[] = ["action", "tool_call"];

export interface TraceOptions<V extends SaiVersion = "0.1"> {
  agentId: string;
  agentVersion?: string;
  suite?: string;
  traceId?: string;
  parentTraceId?: string | null;
  /** Injectable clock (tests). Timestamps never go backwards. */
  clock?: () => Date;
  /**
   * Envelope version (default "0.1"). Only a "0.2" writer accepts the SAI v0.2 options
   * (`worldModel`, `escalationFlag`, `shiftContext`); a "0.1" writer keeps the v0.1 types.
   */
  saiVersion?: V;
}

/** Options of every append (SAI v0.1). */
export interface AppendOptions {
  domain?: string;
  safety?: { violations: Violation[] };
  metrics?: Record<string, number>;
}

/** Options of an append on a SAI v0.2 writer. */
export interface AppendOptionsV02 extends AppendOptions {
  /** Agent kinds only: what the agent's world model predicts for this step. */
  worldModel?: WorldModel;
  /** Agent kinds only: the agent escalates or hands over at this step. */
  escalationFlag?: boolean;
  /**
   * Harness-only: the domain-shift level of the episode. Never on `action` or `tool_call`
   * messages; an agent must not write it (the Proving Ground harness does).
   */
  shiftContext?: ShiftContext;
}

/** The message type a writer of version V produces. */
export type MessageOf<V extends SaiVersion> = V extends "0.2" ? SAIV02Message : SAIV01Message;
/** The append options a writer of version V accepts. */
export type OptionsOf<V extends SaiVersion> = V extends "0.2" ? AppendOptionsV02 : AppendOptions;

/** Thrown when a SAI v0.2 field is placed on a message kind that may not carry it, given to a
 * v0.1 writer, or carries an invalid value. */
export class PlacementError extends Error {}

const WM_KEYS = new Set(["predicted_outcome", "prediction_horizon_ms", "model_uncertainty", "adaptation_state"]);
const MODES = new Set(["frozen", "online", "few_shot"]);
const isFiniteNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

/** Problems with a world_model block (empty if valid); mirrors schemas/sai/v0.2 `$defs/world_model`. */
export function worldModelProblems(wm: unknown): string[] {
  if (!isObject(wm)) return ["world_model must be an object"];
  const out: string[] = [];
  const keys = Object.keys(wm);
  if (keys.length === 0) out.push("world_model must not be empty");
  for (const k of keys) if (!WM_KEYS.has(k)) out.push(`world_model: unknown key ${JSON.stringify(k)}`);
  const po = wm.predicted_outcome;
  if (po !== undefined) {
    if (!isObject(po) || typeof po.schema_ref !== "string" || po.schema_ref.length === 0 || !isObject(po.payload)) {
      out.push("predicted_outcome needs a non-empty schema_ref and an object payload");
    } else if (Object.keys(po).some((k) => k !== "schema_ref" && k !== "payload")) {
      out.push("predicted_outcome: only schema_ref and payload");
    }
  }
  const h = wm.prediction_horizon_ms;
  if (h !== undefined && !(isFiniteNumber(h) && h >= 0)) out.push("prediction_horizon_ms must be a finite number >= 0");
  const u = wm.model_uncertainty;
  if (u !== undefined && !(isFiniteNumber(u) && u >= 0 && u <= 1)) out.push("model_uncertainty must be within 0..1");
  const a = wm.adaptation_state;
  if (a !== undefined) {
    if (!isObject(a) || !Number.isInteger(a.online_updates) || (a.online_updates as number) < 0 || !MODES.has(a.mode as string)) {
      out.push("adaptation_state needs online_updates (integer >= 0) and mode (frozen | online | few_shot)");
    } else if (Object.keys(a).some((k) => k !== "online_updates" && k !== "mode")) {
      out.push("adaptation_state: only online_updates and mode");
    }
  }
  return out;
}

export type Sink = (line: Buffer) => void;

/** A sink that appends each line to a file. */
export function fileSink(path: string): Sink {
  return (line) => appendFileSync(path, line);
}

/**
 * Builds a hash-chained SAI trace (v0.1, or v0.2 with the world-model extension). Every message carries `prev_hash` and `hash`; each
 * line written to the sink is exactly the canonical (RFC 8785) form followed by "\n", so the
 * file passes `pg trace verify` unchanged.
 */
export class TraceWriter<V extends SaiVersion = "0.1"> {
  readonly traceId: string;
  readonly messages: MessageOf<V>[] = [];
  private readonly lines: Buffer[] = [];
  private lastTs = 0;
  private calls = 0;

  constructor(
    private readonly opts: TraceOptions<V>,
    private readonly sink?: Sink,
  ) {
    this.traceId = opts.traceId ?? randomUUID();
  }

  get head(): string {
    const last = this.messages[this.messages.length - 1];
    return last?.hash ?? genesisHash(this.traceId);
  }

  nextCallId(): string {
    this.calls += 1;
    return `call-${this.calls}`;
  }

  append(kind: Kind, envId: string, payload: Record<string, unknown>, options: OptionsOf<V> = {} as OptionsOf<V>): MessageOf<V> {
    const o = options as AppendOptionsV02;
    const version: SaiVersion = this.opts.saiVersion ?? "0.1";
    const v02 = o.worldModel !== undefined || o.escalationFlag !== undefined || o.shiftContext !== undefined;
    if (v02 && version !== "0.2") {
      throw new PlacementError('SAI v0.2 fields need a writer created with saiVersion: "0.2"');
    }
    const agentKind = AGENT_KINDS.includes(kind);
    if (o.shiftContext !== undefined && agentKind) {
      throw new PlacementError("shiftContext is harness-only: not allowed on action or tool_call");
    }
    if ((o.worldModel !== undefined || o.escalationFlag !== undefined) && !agentKind) {
      throw new PlacementError("worldModel and escalationFlag are allowed only on action or tool_call");
    }
    if (o.escalationFlag !== undefined && typeof o.escalationFlag !== "boolean") {
      throw new PlacementError("escalationFlag must be a boolean");
    }
    if (o.worldModel !== undefined) {
      const problems = worldModelProblems(o.worldModel);
      if (problems.length > 0) throw new PlacementError(problems.join("; "));
    }
    const now = Math.max((this.opts.clock ?? (() => new Date()))().getTime(), this.lastTs);
    this.lastTs = now;
    const agent: SAIV01Message["agent"] = { id: this.opts.agentId };
    if (this.opts.agentVersion) agent.version = this.opts.agentVersion;
    const env: SAIV01Message["env"] = { id: envId };
    if (this.opts.suite) env.suite = this.opts.suite;
    const msg: Record<string, unknown> = {
      sai_version: version,
      trace_id: this.traceId,
      parent_trace_id: this.opts.parentTraceId ?? null,
      step: this.messages.length,
      timestamp: new Date(now).toISOString(),
      kind,
      agent,
      env,
      payload,
      prev_hash: this.head,
    };
    if (o.domain) msg.domain = o.domain;
    if (o.safety && o.safety.violations.length > 0) msg.safety = o.safety;
    if (o.metrics && Object.keys(o.metrics).length > 0) msg.metrics = o.metrics;
    if (o.worldModel !== undefined) msg.world_model = o.worldModel;
    if (o.escalationFlag !== undefined) msg.escalation_flag = o.escalationFlag;
    if (o.shiftContext !== undefined) msg.shift_context = o.shiftContext;
    msg.hash = messageHash(msg);
    const line = canonicalLine(msg); // throws before anything is recorded if not canonicalisable
    this.messages.push(msg as unknown as MessageOf<V>);
    this.lines.push(line);
    this.sink?.(line);
    return msg as unknown as MessageOf<V>;
  }

  /** The whole trace as bytes (one canonical message per line). */
  toBytes(): Buffer {
    return Buffer.concat(this.lines);
  }

  /** The manifest-style summary: head, count and file sha256. */
  summary(): { head: string; count: number; sha256: string } {
    return { head: this.head, count: this.messages.length, sha256: sha256Hex(this.toBytes()) };
  }
}

/** Convenience client: one method per message kind, writing JSON Lines to a sink. */
export class SaiClient<V extends SaiVersion = "0.1"> {
  readonly trace: TraceWriter<V>;

  constructor(
    opts: TraceOptions<V>,
    private readonly envId: string,
    sink?: Sink,
  ) {
    this.trace = new TraceWriter<V>(opts, sink);
  }

  observation(payload: Record<string, unknown>, o?: OptionsOf<V>): MessageOf<V> {
    return this.trace.append("observation", this.envId, payload, o);
  }
  action(payload: Record<string, unknown>, o?: OptionsOf<V>): MessageOf<V> {
    return this.trace.append("action", this.envId, payload, o);
  }
  /** Emits a `tool_call` and returns the `call_id` to pass to `toolResult`. */
  toolCall(tool: string, args: Record<string, unknown>, o?: OptionsOf<V>): string {
    const callId = this.trace.nextCallId();
    this.trace.append("tool_call", this.envId, { call_id: callId, tool, arguments: args }, {
      domain: "tool-agent",
      ...o,
    } as OptionsOf<V>);
    return callId;
  }
  toolResult(callId: string, result: unknown, o?: OptionsOf<V>): MessageOf<V> {
    return this.trace.append("tool_result", this.envId, { call_id: callId, result }, {
      domain: "tool-agent",
      ...o,
    } as OptionsOf<V>);
  }
  judge(payload: Record<string, unknown>, o?: OptionsOf<V>): MessageOf<V> {
    return this.trace.append("judge", this.envId, payload, o);
  }
  event(payload: Record<string, unknown>, o?: OptionsOf<V>): MessageOf<V> {
    return this.trace.append("event", this.envId, payload, o);
  }
}

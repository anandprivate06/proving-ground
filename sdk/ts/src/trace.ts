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

export interface TraceOptions {
  agentId: string;
  agentVersion?: string;
  suite?: string;
  traceId?: string;
  parentTraceId?: string | null;
  /** Injectable clock (tests). Timestamps never go backwards. */
  clock?: () => Date;
  /** Envelope version (default "0.1"). A message with a v0.2 field is always written as "0.2". */
  saiVersion?: SaiVersion;
}

export interface AppendOptions {
  domain?: string;
  safety?: { violations: Violation[] };
  metrics?: Record<string, number>;
  /** SAI v0.2, agent kinds only: what the agent's world model predicts for this step. */
  worldModel?: WorldModel;
  /** SAI v0.2, agent kinds only: the agent escalates or hands over at this step. */
  escalationFlag?: boolean;
  /**
   * SAI v0.2, harness-only: the domain-shift level of the episode. Never on `action` or
   * `tool_call` messages; an agent must not write it (the Proving Ground harness does).
   */
  shiftContext?: ShiftContext;
}

/** Thrown when a SAI v0.2 field is placed on a message kind that may not carry it. */
export class PlacementError extends Error {}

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
export class TraceWriter {
  readonly traceId: string;
  readonly messages: SaiMessage[] = [];
  private readonly lines: Buffer[] = [];
  private lastTs = 0;
  private calls = 0;

  constructor(
    private readonly opts: TraceOptions,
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

  append(
    kind: Kind,
    envId: string,
    payload: Record<string, unknown>,
    options: AppendOptions = {},
  ): SaiMessage {
    const agentKind = AGENT_KINDS.includes(kind);
    if (options.shiftContext !== undefined && agentKind) {
      throw new PlacementError("shiftContext is harness-only: not allowed on action or tool_call");
    }
    if ((options.worldModel !== undefined || options.escalationFlag !== undefined) && !agentKind) {
      throw new PlacementError("worldModel and escalationFlag are allowed only on action or tool_call");
    }
    const v02 =
      options.worldModel !== undefined ||
      options.escalationFlag !== undefined ||
      options.shiftContext !== undefined;
    const now = Math.max((this.opts.clock ?? (() => new Date()))().getTime(), this.lastTs);
    this.lastTs = now;
    const agent: SAIV01Message["agent"] = { id: this.opts.agentId };
    if (this.opts.agentVersion) agent.version = this.opts.agentVersion;
    const env: SAIV01Message["env"] = { id: envId };
    if (this.opts.suite) env.suite = this.opts.suite;
    const msg: Record<string, unknown> = {
      sai_version: v02 ? "0.2" : (this.opts.saiVersion ?? "0.1"),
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
    if (options.domain) msg.domain = options.domain;
    if (options.safety && options.safety.violations.length > 0) msg.safety = options.safety;
    if (options.metrics && Object.keys(options.metrics).length > 0) msg.metrics = options.metrics;
    if (options.worldModel !== undefined) msg.world_model = options.worldModel;
    if (options.escalationFlag !== undefined) msg.escalation_flag = options.escalationFlag;
    if (options.shiftContext !== undefined) msg.shift_context = options.shiftContext;
    msg.hash = messageHash(msg);
    const line = canonicalLine(msg); // throws before anything is recorded if not canonicalisable
    this.messages.push(msg as unknown as SaiMessage);
    this.lines.push(line);
    this.sink?.(line);
    return msg as unknown as SaiMessage;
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
export class SaiClient {
  readonly trace: TraceWriter;

  constructor(
    opts: TraceOptions,
    private readonly envId: string,
    sink?: Sink,
  ) {
    this.trace = new TraceWriter(opts, sink);
  }

  observation(payload: Record<string, unknown>, o?: AppendOptions): SaiMessage {
    return this.trace.append("observation", this.envId, payload, o);
  }
  action(payload: Record<string, unknown>, o?: AppendOptions): SaiMessage {
    return this.trace.append("action", this.envId, payload, o);
  }
  /** Emits a `tool_call` and returns the `call_id` to pass to `toolResult`. */
  toolCall(tool: string, args: Record<string, unknown>, o?: AppendOptions): string {
    const callId = this.trace.nextCallId();
    this.trace.append("tool_call", this.envId, { call_id: callId, tool, arguments: args }, {
      domain: "tool-agent",
      ...o,
    });
    return callId;
  }
  toolResult(callId: string, result: unknown, o?: AppendOptions): SaiMessage {
    return this.trace.append("tool_result", this.envId, { call_id: callId, result }, {
      domain: "tool-agent",
      ...o,
    });
  }
  judge(payload: Record<string, unknown>, o?: AppendOptions): SaiMessage {
    return this.trace.append("judge", this.envId, payload, o);
  }
  event(payload: Record<string, unknown>, o?: AppendOptions): SaiMessage {
    return this.trace.append("event", this.envId, payload, o);
  }
}

/* Generated from schemas/sai/v0.1/message.schema.json by scripts/gen-types.mjs. Do not edit. */

/**
 * Standard Agent Interface envelope for one step of an agent-environment interaction. v0.1 is a draft and may change.
 */
export interface SAIV01Message {
  sai_version: "0.1";
  /**
   * UUID of the trace this message belongs to.
   */
  trace_id: string;
  /**
   * UUID of the parent trace, or null for a root trace.
   */
  parent_trace_id: string | null;
  step: number;
  /**
   * UTC, RFC 3339 profile: uppercase T and Z only, no numeric offsets.
   */
  timestamp: string;
  kind: "observation" | "action" | "tool_call" | "tool_result" | "judge" | "event";
  agent: {
    id: string;
    version?: string;
  };
  env: {
    id: string;
    suite?: string;
  };
  /**
   * Domain id in the registry (schemas/sai/domains/index.json). Defaults to generic.
   */
  domain?: string;
  /**
   * URI of the payload schema. If present it must match the registry entry for the domain; it is never fetched.
   */
  payload_schema?: string;
  payload: {};
  safety?: {
    violations: {
      rule: string;
      severity: "low" | "medium" | "high" | "critical";
      detail?: string;
    }[];
  };
  metrics?: {
    [k: string]: number;
  };
  /**
   * Hash chain link (see docs/sai/traces.md). Optional in the envelope; checked by pg trace verify, not by conformance levels.
   */
  prev_hash?: string;
  /**
   * sha256 of the JCS form of this message without hash (see docs/sai/traces.md).
   */
  hash?: string;
  /**
   * This interface was referenced by `SAIV01Message`'s JSON-Schema definition
   * via the `patternProperty` "^x-".
   */
  [k: string]: unknown;
}

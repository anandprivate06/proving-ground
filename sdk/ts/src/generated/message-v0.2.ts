/* Generated from schemas/sai/v0.2/message.schema.json by scripts/gen-types.mjs. Do not edit. */

/**
 * Standard Agent Interface envelope, v0.2: v0.1 plus the optional world-model extension (`world_model`, `escalation_flag`, written by the agent on `action` and `tool_call` messages) and `shift_context` (written by the harness only, never on agent messages). Additive: v0.1 messages keep validating against the v0.1 schema. v0.2 is a draft and may change.
 */
export type SAIV02Message = {
  [k: string]: unknown;
} & {
  sai_version: "0.2";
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
  world_model?: WorldModel;
  /**
   * Set by the agent: true when it escalates or hands over to a human or fallback controller at this step. Only on `action` and `tool_call` messages.
   */
  escalation_flag?: boolean;
  shift_context?: ShiftContext;
  /**
   * This interface was referenced by `undefined`'s JSON-Schema definition
   * via the `patternProperty` "^x-".
   */
  [k: string]: unknown;
};
/**
 * A sampled parameter value: a scalar, or a list (at most two levels, 64 items each) of scalars.
 */
export type SampleValue = (null | boolean | number) | string | ((boolean | number) | string | number[])[];

/**
 * What a world-model agent reports about this step. Every member is optional; SAI-WM conformance requires `predicted_outcome` and `model_uncertainty` on every `action` and `tool_call` message.
 */
export interface WorldModel {
  /**
   * The outcome the agent's model predicts for this step (for example the next observation).
   */
  predicted_outcome?: {
    /**
     * Identifier (URI) of the schema the payload follows. Never fetched; if it equals the `$id` of a registered SAI domain schema, the payload is validated against it.
     */
    schema_ref: string;
    payload: {};
  };
  /**
   * How far ahead the prediction looks, in milliseconds.
   */
  prediction_horizon_ms?: number;
  /**
   * The agent's uncertainty about its prediction: 0 = certain, 1 = no information.
   */
  model_uncertainty?: number;
  adaptation_state?: {
    /**
     * Model updates made online so far in this episode.
     */
    online_updates: number;
    /**
     * `frozen`: no updates; `online`: updated during the episode; `few_shot`: adapted from a few examples before acting.
     */
    mode: "frozen" | "online" | "few_shot";
  };
}
/**
 * The domain-shift level, perturbation ids and sampled parameter values of the episode (docs/scoring.md, 'Domain-shift ladder'). Written by the harness only: never on `action` or `tool_call` messages, and never sent to the agent.
 */
export interface ShiftContext {
  level: "S0" | "S1" | "S2" | "S3" | "S4" | "S5";
  /**
   * @maxItems 32
   */
  perturbation_ids: string[];
  /**
   * Values the harness drew for this episode's `$sample` parameters (suite v1.1).
   */
  sampled_params?: {
    [k: string]: SampleValue;
  };
}

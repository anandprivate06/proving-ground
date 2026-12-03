import { canonicalBytes, genesisHash, messageHash, sha256Hex } from "./chain.js";

export interface ChainError {
  line: number;
  code: string;
  message: string;
}

export interface ChainResult {
  ok: boolean;
  count: number;
  head: string | null;
  sha256: string;
  errors: ChainError[];
}

/**
 * Recompute the hash chain of a JSON Lines trace (same rules as `pg trace verify`: every line
 * must be the canonical form + "\n"; `prev_hash` links; `hash` matches the content). It does
 * not check SAI conformance levels; use `pg sai conformance` for that.
 */
export function verifyChain(bytes: Buffer): ChainResult {
  const errors: ChainError[] = [];
  const text = bytes.toString("utf8");
  const lines = text.length === 0 ? [] : text.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  let traceId: string | null = null;
  let expected: string | null = null;
  let last: string | null = null;
  let count = 0;
  lines.forEach((raw, i) => {
    const n = i + 1;
    let msg: unknown;
    try {
      msg = JSON.parse(raw);
    } catch {
      errors.push({ line: n, code: "json", message: "not valid JSON" });
      return;
    }
    if (msg === null || typeof msg !== "object" || Array.isArray(msg)) {
      errors.push({ line: n, code: "json", message: "message is not an object" });
      return;
    }
    count += 1;
    const m = msg as Record<string, unknown>;
    try {
      if (raw !== canonicalBytes(m).toString("utf8")) {
        errors.push({ line: n, code: "non-canonical", message: "line is not the canonical form" });
      }
    } catch {
      errors.push({ line: n, code: "unencodable", message: "message cannot be canonicalised" });
      expected = null;
      return;
    }
    if (typeof m.trace_id !== "string") {
      errors.push({ line: n, code: "trace-id", message: "missing trace_id" });
      return;
    }
    if (traceId === null) {
      traceId = m.trace_id;
      expected = genesisHash(traceId);
    } else if (m.trace_id.toLowerCase() !== traceId.toLowerCase()) {
      errors.push({ line: n, code: "trace-id", message: "trace_id differs within the file" });
    }
    if (typeof m.hash !== "string" || typeof m.prev_hash !== "string") {
      errors.push({ line: n, code: "missing-hash", message: "message lacks prev_hash or hash" });
      expected = null;
      return;
    }
    if (m.prev_hash !== expected) {
      errors.push({ line: n, code: "chain-break", message: "prev_hash does not match the previous message" });
    }
    if (m.hash !== messageHash(m)) {
      errors.push({ line: n, code: "hash-mismatch", message: "hash does not match message content" });
    }
    expected = last = m.hash;
  });
  if (count === 0) errors.push({ line: 0, code: "empty", message: "trace contains no messages" });
  const head = last ?? (traceId ? genesisHash(traceId) : null);
  return { ok: errors.length === 0, count, head, sha256: sha256Hex(bytes), errors };
}

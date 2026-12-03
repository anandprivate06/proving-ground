import { createHash } from "node:crypto";
import canonicalizeModule from "canonicalize";

// `canonicalize` is CommonJS (`module.exports = fn`); its typings declare an ES default export.
const canonicalize = canonicalizeModule as unknown as (input: unknown) => string | undefined;

/** Prefix of the genesis hash (matches `provingground.sai.trace.GENESIS_PREFIX`). */
export const GENESIS_PREFIX = "provingground-sai-trace-v0.1";
/** Nesting limit mirrored from the Python reference (`provingground.sai.trace`). Every JS
 * number is an IEEE-754 double, exactly what JCS serialises; Python records integers of 2**53 or
 * more as strings instead, so keep such values out of payloads or stringify them. */
export const MAX_DEPTH = 32;

export class CanonicalError extends Error {}

/** Reject values the Python reference would also refuse to canonicalise. */
export function assertCanonicalisable(value: unknown, depth = 0): void {
  if (depth > MAX_DEPTH) throw new CanonicalError("nesting too deep");
  if (value === null || typeof value === "boolean") return;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new CanonicalError("NaN and Infinity are not valid JSON");
    return;
  }
  if (typeof value === "string") {
    if (!value.isWellFormed()) throw new CanonicalError("string contains a lone surrogate");
    return;
  }
  if (Array.isArray(value)) {
    for (const item of value) assertCanonicalisable(item, depth + 1);
    return;
  }
  if (typeof value === "object") {
    const proto = Object.getPrototypeOf(value) as unknown;
    if (proto !== Object.prototype && proto !== null) {
      throw new CanonicalError("only plain objects, arrays and JSON primitives are allowed");
    }
    for (const [key, item] of Object.entries(value)) {
      if (!key.isWellFormed()) throw new CanonicalError("key contains a lone surrogate");
      if (item === undefined) throw new CanonicalError(`undefined value at key ${JSON.stringify(key)}`);
      assertCanonicalisable(item, depth + 1);
    }
    return;
  }
  throw new CanonicalError(`unsupported type ${typeof value}`);
}

/** RFC 8785 (JCS) canonical UTF-8 bytes, via the `canonicalize` package. */
export function canonicalBytes(value: unknown): Buffer {
  assertCanonicalisable(value);
  const text = canonicalize(value);
  if (text === undefined) throw new CanonicalError("value cannot be canonicalised");
  return Buffer.from(text, "utf8");
}

export function sha256Hex(data: string | Uint8Array): string {
  return createHash("sha256").update(data).digest("hex");
}

/** `sha256("provingground-sai-trace-v0.1\0" + lower-case trace_id)`. */
export function genesisHash(traceId: string): string {
  return sha256Hex(`${GENESIS_PREFIX}\0${traceId.toLowerCase()}`);
}

/** sha256 of the JCS form of the message without its `hash` member. */
export function messageHash(message: Record<string, unknown>): string {
  const body: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(message)) if (k !== "hash") body[k] = v;
  return sha256Hex(canonicalBytes(body));
}

/** One trace line: the canonical message followed by "\n". */
export function canonicalLine(message: Record<string, unknown>): Buffer {
  return Buffer.concat([canonicalBytes(message), Buffer.from("\n")]);
}

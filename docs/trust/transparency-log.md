# Transparency log

An append-only Merkle tree of issued results, in the style of Certificate Transparency
([RFC 6962](https://www.rfc-editor.org/rfc/rfc6962), updated by
[RFC 9162](https://www.rfc-editor.org/rfc/rfc9162)). Code: `provingground.trust.log`.

## Hashing
SHA-256 with domain separation (RFC 6962 section 2.1):

- empty tree: `SHA-256("")`
- leaf: `SHA-256(0x00 || leaf_input)`
- node: `SHA-256(0x01 || left || right)`

The prefixes stop a leaf from being presented as an interior node. The implementation is
checked against the RFC 6962 test leaves and roots and the inclusion and consistency test
vectors of the Apache-2.0 [transparency-dev/merkle](https://github.com/transparency-dev/merkle)
project, plus property tests (random tree sizes; every generated proof verifies, every
tampered one fails).

## Entries
A leaf input is the RFC 8785 canonical JSON of a log entry that carries **hashes only**:

```json
{"format": "vexlari-log-entry/1", "credential_sha256": "…"}
```

`format` is required; the remaining members are set by the hosted service when it starts
logging (open item). No Scorecard, trace or personal data goes into the log.

## Signed tree head (STH)

```json
{"format": "vexlari-sth/1", "log": "<log name>", "tree_size": 42,
 "root_hash": "<64 hex>", "timestamp": "2026-12-03T00:00:00Z",
 "signature": {"alg": "ES256", "key_id": "…", "value": "<base64url>"}}
```

The signature uses the Scorecard envelope: RFC 8785 canonical JSON of the document without
`signature`, signed with a pinned key. Unknown members are rejected.

## Proofs
JSON with the member names of RFC 9162 section 4:

```json
{"leaf_index": 5, "tree_size": 7, "inclusion_path": ["<64 hex>", "…"]}
{"tree_size_1": 4, "tree_size_2": 7, "consistency_path": ["<64 hex>", "…"]}
```

Verification follows RFC 9162 sections 2.1.3.2 (inclusion) and 2.1.4.2 (consistency).
Root hashes must be exactly 32 bytes and paths at most 128 hashes.

```
pg log verify-inclusion --sth sth.json --proof inclusion.json --entry entry.json
pg log verify-consistency --old-sth sth-old.json --new-sth sth-new.json --proof consistency.json
```

## What it proves, and the limits
- Inclusion: the entry is in the log at that tree head.
- Consistency: the newer tree contains the older one unchanged (append-only).
- A log operator could still show different tree heads to different people (a split view).
  That is detected only when people compare tree heads; the daily
  [anchoring](anchoring.md) fixes one root per day in a public place to make that easier.

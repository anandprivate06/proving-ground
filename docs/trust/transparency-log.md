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

## The VEXLARI log
- Name: `vexlari-proving-log-1` (the `log` member of its signed tree heads)
- Origin: `proving.vexlari.tech/log/1`

## Entries (`vexlari-log-entry/1`)
A leaf input is the RFC 8785 canonical JSON of a log entry. Entries carry hashes and
identifiers only; no Scorecard, trace or personal data goes into the log.

| Member | Type | Meaning |
|---|---|---|
| `format` | `"vexlari-log-entry/1"` | entry format |
| `credential_id` | string | the credential's `id` |
| `scorecard_sha256` | 64 hex | SHA-256 of the Scorecard's RFC 8785 canonical JSON (same as the credential's `scorecard.sha256`) |
| `agent_hash` | 64 hex | `manifest.agent_hash` |
| `suite` | object | `name`, `version`, `sha256` (`manifest.suite_hash`) |
| `tier` | integer 0 to 3 | `scoring.tier_claim` |
| `assessment` | string | `scoring.assessment` |
| `issued` | RFC 3339 UTC date-time (`…Z`) | when the credential was issued |
| `status_list_index` | base-10 string | the credential's `statusListIndex` |

```json
{"format": "vexlari-log-entry/1", "credential_id": "urn:uuid:…", "scorecard_sha256": "…",
 "agent_hash": "…", "suite": {"name": "…", "version": "…", "sha256": "…"}, "tier": 1,
 "assessment": "vexlari-verified", "issued": "2026-12-03T00:00:00Z",
 "status_list_index": "…"}
```

Version 1 changes are **additive only**: verifiers accept unknown members (they are hashed
with the rest), and no listed member changes meaning. `pg log verify-inclusion --entry`
checks the members above before hashing.

Per-agent certification history is the set of entries with the same `agent_hash`; the hosted
service serves it with inclusion proofs.

## Signed tree head (STH)

```json
{"format": "vexlari-sth/1", "log": "vexlari-proving-log-1",
 "origin": "proving.vexlari.tech/log/1", "tree_size": 42,
 "root_hash": "<64 hex>", "timestamp": "2026-12-03T00:00:00Z",
 "signature": {"alg": "ES256", "key_id": "…", "value": "<base64url>"}}
```

The signature uses the Scorecard envelope: RFC 8785 canonical JSON of the document without
`signature`, signed with a pinned key (ES256 or PS256) whose `purposes` are `["sth"]`
([keyset format](../scoring.md#pinned-keyset)); Scorecard and credential keys are not
accepted for tree heads, and the log key is not accepted for anything else. Unknown members are rejected. An STH
checked against the pinned keyset must name the VEXLARI log (`log` and `origin` above); with
`--public-key` any log name is accepted and the output says the key is not a VEXLARI key. A
tree of size 0 must carry the empty-tree root `SHA-256("")`, also in consistency checks.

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

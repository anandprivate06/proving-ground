# Trust layer

The trust layer lets anyone check a VEXLARI result **offline**, without trusting a screenshot,
a web page or our database. This release ships the **verification side and the formats**; the
hosted service will issue credentials, run the log and anchor it later. Until then the pinned
keyset (`provingground/trust/vexlari_keys.json`) is empty, so nothing verifies as VEXLARI.
*(Update 12 Dec 2026: 0.4.4 pins the production keys, so `vexlari-verified` Scorecards verify offline from 0.4.4; 0.4.4 is on PyPI (published 12 Dec 2026); 0.4.3 still ships an empty keyset, though self-assessed hosted Scorecards also verify on 0.4.3 with `pg verify --public-key`.)*

<!-- Superseded 12 Dec 2026: the update above was labelled "Update 11 Dec 2026" and read "0.4.3, the latest release on PyPI, still ships an empty keyset." -->
Design record: [ADR-0011](../adr/0011-trust-layer.md). Trust hostnames remain `*.vexlari.tech`; the hosted cloud is live as an invite-only beta and signs Scorecards with production keys, but the trust layer (transparency log, verifiable credentials, anchoring) is not live yet. *(Superseded 11 Dec 2026: earlier text read "the hosted service is not live yet".)*

The labels `VEXLARI-verified`, the key ids and the log names are kept for compatibility with signed formats and existing verifiers; they are names, not the current brand.

| Piece | What it proves | What it does not prove | Page |
|---|---|---|---|
| Hash-chained traces | the trace was not edited after its head was signed | that the agent behaved well | [traces](../sai/traces.md) |
| Scorecard credential (W3C VC 2.0, `vc+jwt`) | VEXLARI's key signed this statement about this exact Scorecard (by hash) | that the Scorecard's numbers are right beyond what `pg verify` recomputes | [credentials](credentials.md) |
| Status list (W3C Bitstring Status List) | whether VEXLARI has revoked or suspended a credential | anything when you did not check it | [credentials](credentials.md#revocation-status-list) |
| Transparency log (RFC 6962 Merkle tree) | an entry is in the log; a newer log state extends an older one (append-only) | that every verifier sees the same log, unless tree heads are compared or anchored | [transparency log](transparency-log.md) |
| Daily anchoring (OpenTimestamps, Bitcoin) | the log's root hash existed no later than a Bitcoin block's time | that any result is correct; only existence at a time | [anchoring](anchoring.md) |

Only hashes are ever anchored on-chain: no Scorecards, traces, agent data or personal data.
The anchoring is not a cryptocurrency feature; no tokens are involved.

## Network policy
Every verifier works offline by default. Two opt-in flags fetch over https with size and time
caps and no redirects: `pg cred verify --resolve-did` (the issuer's DID document) and
`pg cred verify --fetch-status` (the status list credential). `pg anchor verify` never fetches
anything: you supply the Bitcoin block header and a block hash from a source you trust.

## Self-assessed versus VEXLARI-verified
Unchanged ([ADR-0008](../adr/0008-self-assessed-vs-verified.md)): open-source runs are
self-assessed; only material signed by a pinned VEXLARI key is VEXLARI-verified. The log
commands accept `--public-key` so you can check your own log, and say so: "NOT a pinned
VEXLARI key".

## Commands

```
pg cred verify CRED [--scorecard SC] [--status-list FILE ... | --fetch-status] [--resolve-did] [--json]
pg log verify-inclusion --sth STH --proof PROOF (--leaf-hash HEX | --entry FILE) [--public-key PEM]
pg log verify-consistency --old-sth STH --new-sth STH --proof PROOF [--public-key PEM]
pg anchor verify PROOF.ots (--digest HEX | --sth STH) [--header HEX|FILE --expected-block-hash HASH ...] [--json]
pg trust witness [--base-url URL] [--state-dir trust/sth] [--status-list N ...]   (see [STH witness](witness.md))
```

Exit codes: 0 verified, 1 failed or error, 3 not fully verified: for `pg cred verify` the
credential is valid but its revocation status was not checked (no `--status-list` or
`--fetch-status`); for `pg anchor verify` the anchor is pending or not authenticated by a
trusted block hash.

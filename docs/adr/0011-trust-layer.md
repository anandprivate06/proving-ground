# ADR-0011: Trust layer: credentials, transparency log, timestamp anchoring

- Status: accepted (formats and verification, 2026-12-03); issuing and operating the log and
  anchoring are done by the hosted service later
- Date: 2026-12-03

## Context
Verifiers need to check results without trusting a screenshot or a database.

## Decision
Founder decision of 2026-12-03 settles the earlier **[VALIDATE]** points:

1. Issued results are expressed as W3C Verifiable Credentials 2.0 with issuer
   `did:web:proving.vexlari.tech`, secured with VC-JOSE (`application/vc+jwt`, compact JWS)
   using the keys of the pinned VEXLARI keyset (ES256/PS256). The credential references the
   Scorecard by SHA-256 of its RFC 8785 canonical JSON. Profile:
   `schema/vc/scorecard-credential.v1.schema.json`
   ([credentials](../trust/credentials.md)).
2. Revocation uses a W3C Bitstring Status List v1.0 (`BitstringStatusListEntry`, status list
   credential signed by the same issuer) at `https://proving.vexlari.tech/credentials/status/<n>`,
   starting with list 1.
3. Issued results are recorded in an append-only transparency log: RFC 6962 hashing, RFC 9162
   proof verification, signed tree heads `vexlari-sth/1` signed by a pinned key
   ([transparency log](../trust/transparency-log.md)). The VEXLARI log is
   `vexlari-proving-log-1` (origin `proving.vexlari.tech/log/1`); entries use
   `vexlari-log-entry/1` (hashes and identifiers only; additive changes only). Per-agent certification history is
   served from the log by the hosted service.
4. The STH root hash is anchored in Bitcoin with OpenTimestamps in **daily** batches. Only
   hashes go on-chain; no agent data, traces or personal data are ever published
   ([anchoring](../trust/anchoring.md)).
5. Verification is offline by default: did:web resolves to the pinned keyset unless
   `--resolve-did` is passed; status lists are fetched only with `--fetch-status`; anchor
   verification never fetches and reports `pending`/`unverified` unless a block header is
   supplied and matches.
6. Open-source runs stay self-assessed; only material signed by a pinned key is
   VEXLARI-verified ([ADR-0008](0008-self-assessed-vs-verified.md)).

## Alternatives considered
- Data Integrity proofs (`ecdsa-rdfc-2019`, `ecdsa-jcs-2019`): no PS256 suite, and RDF
  canonicalisation adds a JSON-LD processing dependency. VC-JOSE reuses the existing code.
- Implementing OpenTimestamps parsing ourselves: the maintained reference library exists; it
  is LGPL-3.0-or-later, so it is an optional extra (`[anchor]`) and never imported by default
  (attribution in `THIRD_PARTY_NOTICES.md`).

## Consequences
- Provides independent evidence of existence at a time, not of correctness.
- A split view of the log is detected only by comparing tree heads; daily anchoring makes one
  root per day public.
- The extra JSON-LD terms of the profile use the VC 2.0 issuer-dependent vocabulary until the
  context planned at `https://proving.vexlari.tech/credentials/v1` is published, before
  credentials are issued publicly.
- Not a cryptocurrency feature; no tokens are involved.

## Update, 4 Dec 2026
The daily Bitcoin anchoring in decision 4 is proposed to become optional and off by default; see [ADR-0022](0022-trust-layer-optional-anchoring.md) (Proposed). Nothing above is removed.

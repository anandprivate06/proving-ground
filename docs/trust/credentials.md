# Scorecard credentials

A Scorecard credential is a [W3C Verifiable Credential 2.0](https://www.w3.org/TR/vc-data-model-2.0/)
that states "VEXLARI issued Scorecard `sc_…` with this SHA-256, for this agent hash, suite and
tier". It references the Scorecard by hash; it never embeds results, traces or personal data.

- Schema: [`schema/vc/scorecard-credential.v1.schema.json`](../reference/scorecard-credential-v1.md)
- Issuer: `did:web:proving.vexlari.tech`
- Envelope: compact JWS, media type `application/vc+jwt`
- Keys: pinned VEXLARI keys (ES256 or PS256) whose `purposes` include `credential`
  ([keyset format](../scoring.md#pinned-keyset)); a log (`sth`) key is never accepted
- Code: `provingground.trust.vc`

## Why VC-JOSE (`vc+jwt`)
The W3C [VC-JOSE-COSE](https://www.w3.org/TR/vc-jose-cose/) recommendation secures a
credential by making the credential itself the JWS payload ("The unsecured verifiable
credential is the unencoded JWS payload", section 3.1.1). We chose it over a Data Integrity
proof because:

1. It reuses the existing ES256/PS256 verification code and the pinned keyset unchanged
   (PS256 has no Data Integrity cryptosuite; `ecdsa-jcs-2019` would cover ES256 only).
2. Verification needs no JSON-LD processing: the signature covers exact bytes.
3. JWS is supported by mainstream libraries in every language, so third parties can verify
   without our code.

## Format
Protected header:

```json
{"alg": "ES256", "typ": "vc+jwt", "kid": "did:web:proving.vexlari.tech#<key_id>"}
```

- `alg`: `ES256` or `PS256`, and it must equal the pinned key's algorithm.
- `typ`: must be `vc+jwt` (VC-JOSE-COSE says SHOULD; this profile requires it).
- `cty`: optional; if present, `vc`.
- `kid`: required, an absolute DID URL of the issuer (VC-JOSE-COSE section 4.1.1/4.2). The
  fragment is the pinned `key_id`.
- `crit` and `b64` are rejected.

Payload (illustrative values; `…` marks elided hashes):

```json
{
  "@context": ["https://www.w3.org/ns/credentials/v2"],
  "id": "urn:uuid:…",
  "type": ["VerifiableCredential", "ProvingGroundScorecardCredential"],
  "issuer": "did:web:proving.vexlari.tech",
  "validFrom": "2026-12-03T00:00:00Z",
  "credentialSubject": {
    "type": "ProvingGroundScorecard",
    "scorecard": {"id": "sc_…", "sha256": "…", "canonicalization": "RFC8785",
                  "createdAt": "…"},
    "agentHash": "…",
    "suite": {"name": "…", "version": "…", "hash": "…"},
    "tier": 1,
    "assessment": "vexlari-verified"
  },
  "credentialStatus": {
    "type": "BitstringStatusListEntry",
    "statusPurpose": "revocation",
    "statusListIndex": "…",
    "statusListCredential": "https://proving.vexlari.tech/credentials/status/1"
  }
}
```

`scorecard.sha256` is the SHA-256 of the RFC 8785 canonical JSON of the **whole** Scorecard as
issued, including its `signature` member. The other subject fields repeat
`manifest.agent_hash`, `suite.name`, `suite.version`, `manifest.suite_hash`,
`scoring.tier_claim` and `scoring.assessment` so a verifier can read them without the
Scorecard, and `--scorecard` checks they match.

The JWT claims `vc` and `vp` are forbidden (VC-JOSE-COSE section 3.1.3); `iss`, if present,
must equal `issuer`; `iat`, `exp` and `jti` are allowed; `nbf` (NOT RECOMMENDED by the spec)
is rejected by the profile.

The profile uses only the VC 2.0 base context. Its extra terms (`scorecard`, `agentHash`, …)
therefore fall under the base context's issuer-dependent vocabulary. A JSON-LD context for
them is planned at `https://proving.vexlari.tech/credentials/v1` and will be published before
credentials are issued publicly; adding it to `@context` is an additive change.

## Verification steps (`pg cred verify`)
1. Decode the compact JWS strictly (size cap, canonical base64url, no duplicate JSON members,
   nesting cap, finite numbers).
2. Resolve the key: by default the pinned keyset (`kid` fragment = `key_id`, and the key's
   `purposes` must include `credential`; otherwise it is treated as unknown), **no network**.
   With `--resolve-did`, fetch `https://proving.vexlari.tech/.well-known/did.json` (the
   did:web rule: domain + `/.well-known/did.json`), at most 64 KiB, 5 s, no redirects; the
   verification method must be a `JsonWebKey` with `publicKeyJwk`, controlled by the issuer
   and listed under `assertionMethod`. Output then says the key came from did:web, whose
   trust rests on DNS and TLS for that domain, not on the pinned release.
3. Check the signature.
4. Validate the payload against the profile schema; check the issuer, `validFrom`,
   `validUntil` and `exp` against the current time.
5. With `--scorecard`, recompute the hash and compare the key fields.
6. Check the status entries (below).

Exit codes: 0 valid and revocation status checked clear; 3 valid but revocation status
**not checked** (no status source given); 1 any failure, including a revoked or suspended
credential and, when `--status-list` or `--fetch-status` is given, any status entry that no
supplied or fetched list matches.

ES256 signatures are accepted with either value of `s` (high or low): JWS does not require
low-S, and nothing here uses signature bytes as an identifier (the log records
`credential_id` and the Scorecard hash), so signature malleability does not change what is
verified.

## Revocation (status list)
Each credential carries at least one `BitstringStatusListEntry` with
`statusPurpose: revocation` ([Bitstring Status List v1.0](https://www.w3.org/TR/vc-bitstring-status-list/)):
`statusListIndex` is a base-10 string, `statusListCredential` an https URL, optional
`statusSize` (default 1). VEXLARI status lists live at
`https://proving.vexlari.tech/credentials/status/<n>`, starting with list 1 (later lists are
`/2`, `/3`, …).

The status list credential is itself a `vc+jwt` from the same issuer, with type
`BitstringStatusListCredential` and `credentialSubject.type: BitstringStatusList`. The
verifier:

- verifies its signature and validity period like any credential; its `type` must include
  `VerifiableCredential` and `BitstringStatusListCredential`;
- requires `validUntil` and rejects an expired list (freshness);
- requires its `id` to equal the entry's `statusListCredential` (the spec allows but does
  not require this; we require it so a list for other credentials cannot be substituted);
- requires the entry's purpose among the list's `statusPurpose` values;
- decodes `encodedList`: multibase prefix `u`, base64url without padding, then GZIP, with a
  decompression cap;
- rejects lists with fewer than 131,072 entries (the spec's minimum) and out-of-range indexes;
- reads `statusSize` bits at `index × statusSize`, where index 0 is the left-most bit of the
  first byte.

A set bit for `revocation` or `suspension` fails verification (exit 1). Other purposes are
reported only. When `statusSize` is above 1 the entry must carry a `statusMessage` list of
2^statusSize items (spec requirement).

**Replay limit.** A status list is a signed snapshot. Someone holding an older list that is
still within its `validUntil` can present it to hide a later revocation; the verifier cannot
tell. The window is the list's validity period, so the issuer keeps it short (the period is
set by the hosted service, [TBD]); `--fetch-status` gets the current list.

Pass a downloaded list with `--status-list FILE` (repeatable), or let the verifier fetch it
with `--fetch-status` (https only, 2 MiB, 5 s, no redirects). Fetching tells the list host
that someone is checking some credential on that list; downloading the list yourself and
passing it with `--status-list` avoids even that.

## Implementation caps
Credential 64 KiB; status list credential 2 MiB; decompressed status list 16 MiB; DID
document 64 KiB; at most 8 status entries; `statusSize` 1 to 8. These are verifier safety
limits, not product numbers.

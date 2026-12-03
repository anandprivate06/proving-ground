"""Verify Scorecard credentials: W3C Verifiable Credentials 2.0 secured with VC-JOSE.

Envelope: a compact JWS (``application/vc+jwt``, W3C "Securing Verifiable Credentials using
JOSE and COSE", section 3.1.1) whose payload is the credential itself. Protected header::

    {"alg": "ES256", "typ": "vc+jwt", "kid": "did:web:proving.vexlari.tech#<key_id>"}

The signing keys are the ones already pinned in ``vexlari_keys.json`` (ES256 or PS256), so a
credential and a ``vexlari-verified`` Scorecard are backed by the same keys.

Offline by default: the issuer's ``did:web`` is resolved to the pinned keyset, never fetched.
``resolve_did=True`` instead fetches ``https://proving.vexlari.tech/.well-known/did.json``
(did:web method: domain + ``/.well-known/did.json``) with size and time caps; a key found that
way is reported as ``did:web`` (trust then rests on DNS and TLS for that domain), not pinned.

Revocation uses W3C Bitstring Status List v1.0: a ``BitstringStatusListEntry`` in
``credentialStatus`` points at a status list credential (itself a vc+jwt signed by the same
issuer) whose ``encodedList`` is multibase(base64url(GZIP(bitstring))).
"""

from __future__ import annotations

import gzip
import hashlib
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import jsonschema

from provingground.jcs import canonicalize
from provingground.schemas import load_json_schema
from provingground.trust import (
    ALGS,
    PURPOSE_CREDENTIAL,
    Keyset,
    PinnedKey,
    pinned_key,
    pinned_keys,
)
from provingground.trust._codec import parse_datetime_stamp, strict_json, utcnow

ISSUER_DID = "did:web:proving.vexlari.tech"
DID_DOCUMENT_URL = "https://proving.vexlari.tech/.well-known/did.json"
VC_CONTEXT = "https://www.w3.org/ns/credentials/v2"
JWS_TYP = "vc+jwt"
SCORECARD_CREDENTIAL_TYPE = "ProvingGroundScorecardCredential"
STATUS_LIST_CREDENTIAL_TYPE = "BitstringStatusListCredential"
STATUS_ENTRY_TYPE = "BitstringStatusListEntry"

# Implementation caps (not product numbers): bounded work on hostile input.
MAX_CREDENTIAL_BYTES = 64 * 1024
MAX_STATUS_LIST_CREDENTIAL_BYTES = 2 * 1024 * 1024
MAX_STATUS_LIST_BITS = 16 * 1024 * 1024 * 8  # 16 MiB decompressed
MAX_DID_DOCUMENT_BYTES = 64 * 1024
MAX_STATUS_ENTRIES = 8
MAX_STATUS_SIZE = 8
FETCH_TIMEOUT_S = 5.0
# Bitstring Status List v1.0 section 3.2 step 2: the minimum number of entries is 131,072.
MIN_STATUS_ENTRIES = 131_072

Fetcher = Callable[[str, int], bytes]


class CredentialError(ValueError):
    """The credential (or its status list) failed a check. Fails closed."""


class CredentialRevoked(CredentialError):
    """The status list marks the credential as revoked or suspended."""


@dataclass(frozen=True)
class Jws:
    header: dict[str, Any]
    payload: dict[str, Any]
    signing_input: bytes
    signature: bytes


@dataclass(frozen=True)
class IssuerKey:
    kid: str
    alg: str
    public_key_pem: bytes
    source: str  # "pinned" or "did:web"


@dataclass(frozen=True)
class StatusCheck:
    purpose: str
    index: int
    list_url: str
    status: int | None  # None: not checked

    @property
    def label(self) -> str:
        if self.status is None:
            return "not checked"
        return "clear" if self.status == 0 else f"set ({self.status})"


@dataclass
class CredentialResult:
    credential: dict[str, Any]
    key: IssuerKey
    scorecard_checked: bool = False
    status: list[StatusCheck] = field(default_factory=list)

    @property
    def status_checked(self) -> bool:
        return bool(self.status) and all(s.status is not None for s in self.status)

    def to_dict(self) -> dict[str, Any]:
        subject = self.credential.get("credentialSubject", {})
        return {
            "valid": True,
            "issuer": ISSUER_DID,
            "kid": self.key.kid,
            "key_source": self.key.source,
            "scorecard_id": subject.get("scorecard", {}).get("id"),
            "scorecard_checked": self.scorecard_checked,
            "status": [
                {
                    "purpose": s.purpose,
                    "index": s.index,
                    "list": s.list_url,
                    "result": s.label,
                }
                for s in self.status
            ],
        }


# --- JOSE -------------------------------------------------------------------------------


def parse_compact_jws(token: str | bytes, *, max_bytes: int = MAX_CREDENTIAL_BYTES) -> Jws:
    """Split and decode a compact JWS (RFC 7515 section 7.1); no signature check yet."""
    from provingground.verify import SignatureError, b64url_decode

    if len(token) > max_bytes:
        raise CredentialError(f"credential exceeds {max_bytes} bytes")
    if isinstance(token, bytes):
        try:
            token = token.decode("ascii")
        except UnicodeDecodeError:
            raise CredentialError("a compact JWS is ASCII") from None
    token = token.strip()
    parts = token.split(".")
    if len(parts) != 3:
        raise CredentialError("not a compact JWS (expected three dot-separated parts)")
    try:
        header_raw = b64url_decode(parts[0], "JWS header")
        payload_raw = b64url_decode(parts[1], "JWS payload")
        signature = b64url_decode(parts[2], "JWS signature")
        header = strict_json(header_raw, max_bytes=max_bytes, what="JWS header")
        payload = strict_json(payload_raw, max_bytes=max_bytes, what="JWS payload")
    except (SignatureError, ValueError) as exc:
        raise CredentialError(str(exc)) from None
    if not isinstance(header, dict) or not isinstance(payload, dict):
        raise CredentialError("JWS header and payload must be JSON objects")
    if header.get("alg") not in ALGS:
        raise CredentialError(f"JWS alg must be one of {', '.join(ALGS)}")
    if "crit" in header or "b64" in header:
        # RFC 7515 section 4.1.11: unknown critical extensions must be rejected; we know none.
        raise CredentialError("JWS header extensions (crit, b64) are not supported")
    if header.get("typ") != JWS_TYP:
        raise CredentialError(f"JWS typ must be {JWS_TYP!r}")
    if "cty" in header and header["cty"] != "vc":
        raise CredentialError("JWS cty, when present, must be 'vc'")
    return Jws(header, payload, f"{parts[0]}.{parts[1]}".encode("ascii"), signature)


def _pinned_key(kid: object, keyset: Keyset) -> IssuerKey:
    if not isinstance(kid, str) or not kid.startswith(ISSUER_DID + "#"):
        raise CredentialError(f"JWS kid must be a DID URL of {ISSUER_DID} (…#<key_id>)")
    key_id = kid[len(ISSUER_DID) + 1 :]
    pinned: PinnedKey | None = pinned_key(keyset, key_id, PURPOSE_CREDENTIAL)
    if pinned is None:
        raise CredentialError(
            f"kid {kid!r} is not a pinned VEXLARI key ({len(keyset)} pinned in this release)"
        )
    return IssuerKey(kid, pinned.alg, pinned.public_key_pem, "pinned")


def jwk_to_pem(jwk: Mapping[str, Any]) -> bytes:
    """Public EC P-256 or RSA JWK (RFC 7517/7518) to a PEM public key."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec, rsa

    from provingground.verify import SignatureError, b64url_decode

    if not isinstance(jwk, Mapping):
        raise CredentialError("publicKeyJwk must be an object")
    if any(k in jwk for k in ("d", "p", "q", "dp", "dq", "qi", "k")):
        raise CredentialError("publicKeyJwk contains private key material")
    try:
        if jwk.get("kty") == "EC" and jwk.get("crv") == "P-256":
            x = b64url_decode(str(jwk.get("x", "")), "JWK x")
            y = b64url_decode(str(jwk.get("y", "")), "JWK y")
            if len(x) != 32 or len(y) != 32:
                raise CredentialError("P-256 JWK coordinates must be 32 bytes")
            key: Any = ec.EllipticCurvePublicNumbers(
                int.from_bytes(x, "big"), int.from_bytes(y, "big"), ec.SECP256R1()
            ).public_key()
        elif jwk.get("kty") == "RSA":
            n = b64url_decode(str(jwk.get("n", "")), "JWK n")
            e = b64url_decode(str(jwk.get("e", "")), "JWK e")
            if len(n) < 256 or len(n) > 1024 or len(e) > 8:
                raise CredentialError("RSA JWK must be 2048 to 8192 bits")
            key = rsa.RSAPublicNumbers(
                int.from_bytes(e, "big"), int.from_bytes(n, "big")
            ).public_key()
        else:
            raise CredentialError("publicKeyJwk must be an EC P-256 or RSA key")
    except (SignatureError, ValueError) as exc:
        if isinstance(exc, CredentialError):
            raise
        raise CredentialError(f"invalid publicKeyJwk: {exc}") from None
    pem: bytes = key.public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return pem


def _ref_matches(ref: object, vm_id: str, doc_id: str) -> bool:
    target = ref.get("id") if isinstance(ref, Mapping) else ref
    if not isinstance(target, str):
        return False
    return target == vm_id or (target.startswith("#") and doc_id + target == vm_id)


def did_web_key(kid: object, alg: str, did_document: Any) -> IssuerKey:
    """Find ``kid`` in a fetched DID document (W3C DID Core / Controlled Identifiers 1.0).

    The verification method must be of type ``JsonWebKey`` with a ``publicKeyJwk`` (VC-JOSE
    section 4.2), be controlled by the issuer and be listed under ``assertionMethod``.
    """
    if not isinstance(kid, str) or not kid.startswith(ISSUER_DID + "#"):
        raise CredentialError(f"JWS kid must be a DID URL of {ISSUER_DID} (…#<key_id>)")
    if not isinstance(did_document, Mapping) or did_document.get("id") != ISSUER_DID:
        raise CredentialError(f"DID document id is not {ISSUER_DID}")
    methods = did_document.get("verificationMethod")
    if not isinstance(methods, list):
        raise CredentialError("DID document has no verificationMethod list")
    for vm in methods:
        if not isinstance(vm, Mapping) or not _ref_matches(vm.get("id"), kid, ISSUER_DID):
            continue
        if vm.get("type") != "JsonWebKey":
            raise CredentialError("verification method type must be JsonWebKey")
        if vm.get("controller") != ISSUER_DID:
            raise CredentialError("verification method is not controlled by the issuer")
        assertion = did_document.get("assertionMethod")
        if not isinstance(assertion, list) or not any(
            _ref_matches(ref, kid, ISSUER_DID) for ref in assertion
        ):
            raise CredentialError("verification method is not an assertionMethod")
        jwk = vm.get("publicKeyJwk")
        if isinstance(jwk, Mapping) and "alg" in jwk and jwk["alg"] != alg:
            raise CredentialError("JWK alg does not match the JWS alg")
        return IssuerKey(kid, alg, jwk_to_pem(jwk if isinstance(jwk, Mapping) else {}), "did:web")
    raise CredentialError(f"kid {kid!r} is not in the DID document")


def _default_fetch(url: str, max_bytes: int) -> bytes:
    from provingground._http import HTTPCallError, get_bytes

    try:
        return get_bytes(url, timeout=FETCH_TIMEOUT_S, max_bytes=max_bytes)
    except HTTPCallError as exc:
        raise CredentialError(str(exc)) from None


def _issuer_key(
    jws: Jws, keyset: Keyset | None, resolve_did: bool, fetch: Fetcher | None
) -> IssuerKey:
    kid, alg = jws.header.get("kid"), str(jws.header["alg"])
    if resolve_did:
        raw = (fetch or _default_fetch)(DID_DOCUMENT_URL, MAX_DID_DOCUMENT_BYTES)
        try:
            doc = strict_json(raw, max_bytes=MAX_DID_DOCUMENT_BYTES, what="DID document")
        except ValueError as exc:
            raise CredentialError(str(exc)) from None
        key = did_web_key(kid, alg, doc)
    else:
        key = _pinned_key(kid, pinned_keys() if keyset is None else keyset)
        if key.alg != alg:
            raise CredentialError(f"JWS alg {alg} does not match the pinned key's {key.alg}")
    return key


def _check_signature(jws: Jws, key: IssuerKey) -> None:
    from provingground.verify import SignatureError, verify_signature_bytes

    try:
        verify_signature_bytes(key.alg, jws.signature, jws.signing_input, key.public_key_pem)
    except (SignatureError, ValueError, TypeError) as exc:
        raise CredentialError(f"signature does not verify against {key.kid}: {exc}") from None


# --- credential checks ------------------------------------------------------------------


def _issuer_id(credential: Mapping[str, Any]) -> object:
    issuer = credential.get("issuer")
    return issuer.get("id") if isinstance(issuer, Mapping) else issuer


def _check_common(credential: Mapping[str, Any], now: datetime) -> None:
    """Rules shared by Scorecard and status list credentials (VC-JOSE 3.1.3, VC DM 4.9)."""
    if "vc" in credential or "vp" in credential:
        raise CredentialError("JWT claims vc and vp must not be present (VC-JOSE section 3.1.3)")
    if _issuer_id(credential) != ISSUER_DID:
        raise CredentialError(f"issuer must be {ISSUER_DID}")
    if "iss" in credential and credential["iss"] != ISSUER_DID:
        raise CredentialError("iss must match issuer")
    try:
        valid_from = parse_datetime_stamp(credential.get("validFrom"), "validFrom")
        valid_until = (
            parse_datetime_stamp(credential["validUntil"], "validUntil")
            if "validUntil" in credential
            else None
        )
    except ValueError as exc:
        raise CredentialError(str(exc)) from None
    if valid_from > now:
        raise CredentialError("credential is not valid yet (validFrom is in the future)")
    if valid_until is not None:
        if valid_until < valid_from:
            raise CredentialError("validUntil is earlier than validFrom")
        if valid_until <= now:
            raise CredentialError("credential has expired (validUntil has passed)")
    for claim in ("exp", "nbf", "iat"):
        value = credential.get(claim)
        if claim in credential and (isinstance(value, bool) or not isinstance(value, int)):
            raise CredentialError(f"{claim} must be an integer NumericDate")
    if "exp" in credential and credential["exp"] <= now.timestamp():
        raise CredentialError("JWT exp has passed")
    if "nbf" in credential and credential["nbf"] > now.timestamp():
        raise CredentialError("JWT nbf is in the future")


def scorecard_digest(scorecard: Mapping[str, Any]) -> str:
    """SHA-256 (hex) of the RFC 8785 canonical JSON of the whole Scorecard as issued."""
    return hashlib.sha256(canonicalize(dict(scorecard))).hexdigest()


def check_scorecard(credential: Mapping[str, Any], scorecard: Mapping[str, Any]) -> None:
    """The supplied Scorecard is the one the credential describes (hash and key fields)."""
    subject = credential["credentialSubject"]
    if scorecard_digest(scorecard) != subject["scorecard"]["sha256"]:
        raise CredentialError("Scorecard hash (sha256 of RFC 8785 JSON) does not match")
    manifest = scorecard.get("manifest", {})
    suite = scorecard.get("suite", {})
    scoring = scorecard.get("scoring", {})
    expected = {
        "scorecard.id": scorecard.get("scorecard_id"),
        "scorecard.createdAt": scorecard.get("created_at"),
        "agentHash": manifest.get("agent_hash"),
        "suite.name": suite.get("name"),
        "suite.version": suite.get("version"),
        "suite.hash": manifest.get("suite_hash"),
        "tier": scoring.get("tier_claim"),
        "assessment": scoring.get("assessment"),
    }
    actual = {
        "scorecard.id": subject["scorecard"]["id"],
        "scorecard.createdAt": subject["scorecard"]["createdAt"],
        "agentHash": subject["agentHash"],
        "suite.name": subject["suite"]["name"],
        "suite.version": subject["suite"]["version"],
        "suite.hash": subject["suite"]["hash"],
        "tier": subject["tier"],
        "assessment": subject["assessment"],
    }
    for name, value in expected.items():
        if actual[name] != value:
            raise CredentialError(f"credentialSubject.{name} does not match the Scorecard")


# --- Bitstring Status List v1.0 ---------------------------------------------------------


def decode_status_list(encoded: object, *, max_bits: int = MAX_STATUS_LIST_BITS) -> bytes:
    """multibase base64url (prefix ``u``, no padding) of a GZIP-compressed bitstring."""
    from provingground.verify import SignatureError, b64url_decode

    if not isinstance(encoded, str) or not encoded.startswith("u"):
        raise CredentialError("encodedList must be multibase base64url (prefix 'u')")
    try:
        compressed = b64url_decode(encoded[1:], "encodedList")
    except SignatureError as exc:
        raise CredentialError(str(exc)) from None
    if compressed[:2] != b"\x1f\x8b":
        raise CredentialError("encodedList is not GZIP data")
    limit = max_bits // 8
    try:
        inflater = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)  # gzip container only
        bits = inflater.decompress(compressed, limit + 1)
        if len(bits) > limit or inflater.unconsumed_tail:
            raise CredentialError(f"decompressed status list exceeds {limit} bytes")
        if not inflater.eof or inflater.unused_data:
            raise CredentialError("encodedList has truncated or trailing GZIP data")
    except zlib.error:
        raise CredentialError("encodedList is not valid GZIP data") from None
    return bits


def encode_status_list(bits: bytes) -> str:
    """Inverse of :func:`decode_status_list` (for tests and self-hosted issuers)."""
    from provingground.verify import b64url_encode

    return "u" + b64url_encode(gzip.compress(bits, mtime=0))


def read_status(bitstring: bytes, index: int, size: int) -> int:
    """Status value at ``index`` (size bits each, index 0 = left-most bit of the first byte)."""
    total_bits = len(bitstring) * 8
    if total_bits // size < MIN_STATUS_ENTRIES:
        raise CredentialError(
            f"status list has fewer than {MIN_STATUS_ENTRIES} entries (STATUS_LIST_LENGTH_ERROR)"
        )
    start = index * size
    if start + size > total_bits:
        raise CredentialError("statusListIndex is out of range (RANGE_ERROR)")
    value = 0
    for pos in range(start, start + size):
        bit = (bitstring[pos // 8] >> (7 - pos % 8)) & 1
        value = (value << 1) | bit
    return value


def _status_entries(credential: Mapping[str, Any]) -> list[dict[str, Any]]:
    status = credential.get("credentialStatus")
    entries = status if isinstance(status, list) else [status]
    out = [e for e in entries if isinstance(e, dict) and e.get("type") == STATUS_ENTRY_TYPE]
    if len(out) > MAX_STATUS_ENTRIES:
        raise CredentialError(f"more than {MAX_STATUS_ENTRIES} status entries")
    return out


def _entry_params(entry: Mapping[str, Any]) -> tuple[str, int, str, int]:
    purpose, index_text = entry.get("statusPurpose"), entry.get("statusListIndex")
    url, size = entry.get("statusListCredential"), entry.get("statusSize", 1)
    if not isinstance(purpose, str) or not isinstance(url, str):
        raise CredentialError("status entry needs statusPurpose and statusListCredential")
    if not isinstance(index_text, str) or not index_text.isascii() or not index_text.isdigit():
        raise CredentialError("statusListIndex must be a base-10 integer string")
    if len(index_text) > 12:
        raise CredentialError("statusListIndex is too large")
    if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= MAX_STATUS_SIZE:
        raise CredentialError(f"statusSize must be an integer from 1 to {MAX_STATUS_SIZE}")
    messages = entry.get("statusMessage")
    if size > 1 and (not isinstance(messages, list) or len(messages) != 2**size):
        # Bitstring Status List v1.0 section 2.1: statusMessage is required when statusSize > 1.
        raise CredentialError("statusSize > 1 needs a statusMessage list of 2^statusSize items")
    return purpose, int(index_text), url, size


def verify_status_list_credential(
    token: str | bytes,
    *,
    keyset: Keyset | None = None,
    resolve_did: bool = False,
    fetch: Fetcher | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Verify a status list credential (vc+jwt) and return its payload (step 4 of section 3.2)."""
    jws = parse_compact_jws(token, max_bytes=MAX_STATUS_LIST_CREDENTIAL_BYTES)
    key = _issuer_key(jws, keyset, resolve_did, fetch)
    _check_signature(jws, key)
    cred = jws.payload
    types = cred.get("type")
    if (
        not isinstance(types, list)
        or STATUS_LIST_CREDENTIAL_TYPE not in types
        or "VerifiableCredential" not in types
    ):
        raise CredentialError(
            "status list credential type must include VerifiableCredential and "
            f"{STATUS_LIST_CREDENTIAL_TYPE}"
        )
    context = cred.get("@context")
    if not isinstance(context, list) or not context or context[0] != VC_CONTEXT:
        raise CredentialError(f"@context must start with {VC_CONTEXT}")
    if "validUntil" not in cred:
        # Freshness: without an end of validity an old list could be replayed forever.
        raise CredentialError("status list credential must have validUntil (freshness)")
    _check_common(cred, now or utcnow())
    subject = cred.get("credentialSubject")
    if not isinstance(subject, dict) or subject.get("type") != "BitstringStatusList":
        raise CredentialError("status list credentialSubject.type must be BitstringStatusList")
    return cred


def check_status(
    credential: Mapping[str, Any],
    status_lists: Sequence[Mapping[str, Any]],
) -> list[StatusCheck]:
    """Look up every status entry in the matching (already verified) status list credential.

    A list matches an entry when its ``id`` equals the entry's ``statusListCredential`` (the
    binding is required so a valid list for other credentials cannot be substituted).
    Raises :class:`CredentialRevoked` for a set revocation or suspension bit.
    """
    by_id = {sl.get("id"): sl for sl in status_lists}
    results: list[StatusCheck] = []
    for entry in _status_entries(credential):
        purpose, index, url, size = _entry_params(entry)
        sl = by_id.get(url)
        if sl is None:
            results.append(StatusCheck(purpose, index, url, None))
            continue
        subject = sl["credentialSubject"]
        purposes = subject.get("statusPurpose")
        purposes = purposes if isinstance(purposes, list) else [purposes]
        if purpose not in purposes:
            raise CredentialError(
                f"status list does not serve purpose {purpose!r} (STATUS_VERIFICATION_ERROR)"
            )
        bits = decode_status_list(subject.get("encodedList"))
        value = read_status(bits, index, size)
        results.append(StatusCheck(purpose, index, url, value))
        if value != 0 and purpose in {"revocation", "suspension"}:
            word = "revoked" if purpose == "revocation" else "suspended"
            raise CredentialRevoked(f"credential is {word} (status list {url}, index {index})")
    return results


# --- entry point ------------------------------------------------------------------------


def verify_credential(
    token: str | bytes,
    *,
    keyset: Keyset | None = None,
    scorecard: Mapping[str, Any] | None = None,
    status_list_tokens: Sequence[str | bytes] = (),
    fetch_status: bool = False,
    resolve_did: bool = False,
    fetch: Fetcher | None = None,
    now: datetime | None = None,
) -> CredentialResult:
    """Verify a Scorecard credential (vc+jwt). Raises :class:`CredentialError` on failure.

    Order: decode, resolve the issuer key (pinned by default), check the signature, then the
    profile schema, issuer, validity period, the Scorecard binding (when supplied) and the
    status entries (when a status list is supplied or ``fetch_status`` is set).
    """
    now = now or utcnow()
    jws = parse_compact_jws(token)
    key = _issuer_key(jws, keyset, resolve_did, fetch)
    _check_signature(jws, key)
    credential = jws.payload
    schema = load_json_schema("vc/scorecard-credential.v1.schema.json")
    try:
        jsonschema.Draft202012Validator(schema).validate(credential)
    except jsonschema.ValidationError as exc:
        raise CredentialError(f"credential does not match the profile: {exc.message}") from None
    _check_common(credential, now)
    if not any(e.get("statusPurpose") == "revocation" for e in _status_entries(credential)):
        raise CredentialError("credentialStatus needs a BitstringStatusListEntry for revocation")
    result = CredentialResult(credential, key)
    if scorecard is not None:
        check_scorecard(credential, scorecard)
        result.scorecard_checked = True
    lists = [
        verify_status_list_credential(
            t, keyset=keyset, resolve_did=resolve_did, fetch=fetch, now=now
        )
        for t in status_list_tokens
    ]
    if fetch_status:
        known = {sl.get("id") for sl in lists}
        for entry in _status_entries(credential):
            url = _entry_params(entry)[2]
            if url in known:
                continue
            if not url.startswith("https://"):  # pragma: no cover - the profile requires https
                raise CredentialError("statusListCredential must be an https URL to fetch it")
            raw = (fetch or _default_fetch)(url, MAX_STATUS_LIST_CREDENTIAL_BYTES)
            lists.append(
                verify_status_list_credential(
                    raw, keyset=keyset, resolve_did=resolve_did, fetch=fetch, now=now
                )
            )
            known.add(url)
    result.status = check_status(credential, lists)
    if (status_list_tokens or fetch_status) and not result.status_checked:
        unchecked = next(s for s in result.status if s.status is None)
        raise CredentialError(
            f"no supplied status list matches {unchecked.list_url} (entry {unchecked.purpose}); "
            "a status source was given, so an unchecked entry fails"
        )
    return result

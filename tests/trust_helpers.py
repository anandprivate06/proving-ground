"""Test-only issuer: signs credentials, status lists and tree heads like the hosted service will.

Issuing is not part of the open-source package; this exists so the verifiers can be tested.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
from dataclasses import dataclass
from typing import Any

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, utils

from provingground.jcs import canonicalize
from provingground.trust import PinnedKey
from provingground.trust.vc import ISSUER_DID, encode_status_list, scorecard_digest

LIST_URL = "https://proving.vexlari.tech/credentials/status/1"


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@dataclass
class Signer:
    key_id: str
    alg: str
    private: Any

    @property
    def pem(self) -> bytes:
        return self.private.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    @property
    def pinned(self) -> PinnedKey:
        """Pinned like vexlari-prod-1: signs Scorecards and credentials."""
        return self.pinned_for("scorecard", "credential")

    def pinned_for(self, *purposes: str) -> PinnedKey:
        return PinnedKey(self.key_id, self.alg, self.pem, purposes=frozenset(purposes))

    @property
    def kid(self) -> str:
        return f"{ISSUER_DID}#{self.key_id}"

    def sign(self, data: bytes) -> bytes:
        if self.alg == "ES256":
            der = self.private.sign(data, ec.ECDSA(hashes.SHA256()))
            r, s = utils.decode_dss_signature(der)
            return r.to_bytes(32, "big") + s.to_bytes(32, "big")
        return self.private.sign(
            data,
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            hashes.SHA256(),
        )

    def jws(self, payload: Any, header: dict[str, Any] | None = None) -> str:
        h = {"alg": self.alg, "typ": "vc+jwt", "kid": self.kid}
        if header is not None:
            h = header
        signing_input = f"{b64(json.dumps(h).encode())}.{b64(json.dumps(payload).encode())}"
        return f"{signing_input}.{b64(self.sign(signing_input.encode()))}"

    def sign_doc(self, doc: dict[str, Any]) -> dict[str, Any]:
        out = {k: v for k, v in doc.items() if k != "signature"}
        out["signature"] = {
            "alg": self.alg,
            "key_id": self.key_id,
            "value": b64(self.sign(canonicalize(out))),
        }
        return out

    def jwk(self) -> dict[str, Any]:
        nums = self.private.public_key().public_numbers()
        if self.alg == "ES256":
            return {
                "kty": "EC",
                "crv": "P-256",
                "x": b64(nums.x.to_bytes(32, "big")),
                "y": b64(nums.y.to_bytes(32, "big")),
            }
        n = nums.n.to_bytes((nums.n.bit_length() + 7) // 8, "big")
        e = nums.e.to_bytes((nums.e.bit_length() + 7) // 8, "big")
        return {"kty": "RSA", "n": b64(n), "e": b64(e)}


_ES = ec.generate_private_key(ec.SECP256R1())
_RSA = rsa.generate_private_key(public_exponent=65537, key_size=2048)


def es_signer(key_id: str = "vexlari-test-1") -> Signer:
    return Signer(key_id, "ES256", _ES)


def ps_signer(key_id: str = "vexlari-test-ps") -> Signer:
    return Signer(key_id, "PS256", _RSA)


def other_signer() -> Signer:
    return Signer("vexlari-test-1", "ES256", ec.generate_private_key(ec.SECP256R1()))


def scorecard() -> dict[str, Any]:
    return {
        "schema_version": "1.0.0",
        "scorecard_id": "sc_" + "0" * 26,
        "created_at": "2026-12-01T00:00:00Z",
        "manifest": {"agent_hash": "a" * 64, "suite_hash": "b" * 64},
        "suite": {"name": "gridworld-demo", "version": "1.0.0"},
        "scoring": {"assessment": "vexlari-verified", "tier_claim": 2},
        "signature": {"alg": "ES256", "key_id": "vexlari-test-1", "value": "AA"},
    }


def credential(sc: dict[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
    sc = sc or scorecard()
    cred: dict[str, Any] = {
        "@context": ["https://www.w3.org/ns/credentials/v2"],
        "id": "urn:uuid:00000000-0000-4000-8000-000000000000",
        "type": ["VerifiableCredential", "ProvingGroundScorecardCredential"],
        "issuer": ISSUER_DID,
        "validFrom": "2026-12-01T00:00:00Z",
        "credentialSubject": {
            "type": "ProvingGroundScorecard",
            "scorecard": {
                "id": sc["scorecard_id"],
                "sha256": scorecard_digest(sc),
                "canonicalization": "RFC8785",
                "createdAt": sc["created_at"],
            },
            "agentHash": sc["manifest"]["agent_hash"],
            "suite": {
                "name": sc["suite"]["name"],
                "version": sc["suite"]["version"],
                "hash": sc["manifest"]["suite_hash"],
            },
            "tier": sc["scoring"]["tier_claim"],
            "assessment": sc["scoring"]["assessment"],
        },
        "credentialStatus": {
            "type": "BitstringStatusListEntry",
            "statusPurpose": "revocation",
            "statusListIndex": "94567",
            "statusListCredential": LIST_URL,
        },
    }
    cred.update(overrides)
    return copy.deepcopy(cred)


def status_list(
    set_indexes: tuple[int, ...] = (),
    *,
    purpose: Any = "revocation",
    size_bytes: int = 16 * 1024,
    url: str = LIST_URL,
    **overrides: Any,
) -> dict[str, Any]:
    bits = bytearray(size_bytes)
    for i in set_indexes:
        bits[i // 8] |= 0x80 >> (i % 8)
    doc: dict[str, Any] = {
        "@context": ["https://www.w3.org/ns/credentials/v2"],
        "id": url,
        "type": ["VerifiableCredential", "BitstringStatusListCredential"],
        "issuer": ISSUER_DID,
        "validFrom": "2026-12-01T00:00:00Z",
        "validUntil": "2026-12-10T00:00:00Z",
        "credentialSubject": {
            "id": url + "#list",
            "type": "BitstringStatusList",
            "statusPurpose": purpose,
            "encodedList": encode_status_list(bytes(bits)),
        },
    }
    doc.update(overrides)
    return doc


def sha(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def log_entry(i: int = 0, **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "format": "vexlari-log-entry/1",
        "credential_id": f"urn:uuid:00000000-0000-4000-8000-{i:012d}",
        "scorecard_sha256": f"{i:064x}",
        "agent_hash": "a" * 64,
        "suite": {"name": "gridworld-demo", "version": "1.0.0", "sha256": "b" * 64},
        "tier": 1,
        "assessment": "vexlari-verified",
        "issued": "2026-12-03T00:00:00Z",
        "status_list_index": str(i),
    }
    entry.update(overrides)
    return entry

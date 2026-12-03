"""OpenTimestamps (Bitcoin) anchoring of daily transparency-log batches: verification only.

Once a day the hosted service timestamps one hash: the ``root_hash`` of that day's signed tree
head (STH). Only that 32-byte hash leaves the service; no Scorecard, trace or personal data
is ever put on a blockchain. An OpenTimestamps proof (``.ots``) commits the digest, through a
chain of hash operations, to the Merkle root of a Bitcoin block header.

What a proof shows: that the digest existed no later than the block's time. It does **not**
show that the Scorecards behind the log are correct, only that the log's state at that size
was fixed by then.

Proof parsing uses the reference ``opentimestamps`` library (LGPL-3.0-or-later), an optional
extra: ``pip install 'vexlari-proving-ground[anchor]'``. It is imported only here, lazily.

Verification is honest about what it can check offline:

- ``pending``: only calendar (pending) attestations; not yet in Bitcoin;
- ``unverified``: a Bitcoin attestation exists, but no block header was supplied, so nothing
  about Bitcoin was checked. Never reported as anchored;
- ``verified``: the commitment equals the Merkle root of a supplied 80-byte block header and
  the header's proof of work meets its own difficulty target. That the header belongs to the
  Bitcoin best chain at the attested height is established by **where you got the header**
  (your own node, or a block explorer you trust), not by this tool.
"""

from __future__ import annotations

import hashlib
import importlib
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

MAX_PROOF_BYTES = 64 * 1024
HEADER_BYTES = 80


class AnchorError(ValueError):
    """A malformed proof, a digest mismatch or a header that does not match."""


@dataclass(frozen=True)
class Attestation:
    kind: str  # "bitcoin", "pending" or "other"
    commitment: bytes  # the message the attestation commits to
    height: int | None = None
    uri: str | None = None


@dataclass
class AnchorResult:
    status: str  # "verified", "unverified" or "pending"
    digest: bytes
    attestations: list[Attestation] = field(default_factory=list)
    height: int | None = None
    block_time: datetime | None = None
    block_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "digest": self.digest.hex(),
            "height": self.height,
            "block_time": self.block_time.isoformat() if self.block_time else None,
            "block_hash": self.block_hash,
            "attestations": [
                {
                    "kind": a.kind,
                    "commitment": a.commitment.hex(),
                    "height": a.height,
                    "uri": a.uri,
                }
                for a in self.attestations
            ],
        }


def _ots() -> tuple[Any, Any, Any, Any]:
    try:
        ts = importlib.import_module("opentimestamps.core.timestamp")
        ser = importlib.import_module("opentimestamps.core.serialize")
        notary = importlib.import_module("opentimestamps.core.notary")
        op = importlib.import_module("opentimestamps.core.op")
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise AnchorError(
            "install the anchor extra: pip install 'vexlari-proving-ground[anchor]'"
        ) from exc
    return ts, ser, notary, op


def parse_ots(proof: bytes, digest: bytes) -> list[Attestation]:
    """Parse a detached ``.ots`` proof for ``digest`` and list its attestations.

    The proof must timestamp exactly ``digest`` with SHA-256 as the file-hash operation (the
    STH root hash is stamped directly; no file is hashed).
    """
    if len(digest) != 32:
        raise AnchorError("digest must be 32 bytes (a SHA-256 hash)")
    if len(proof) > MAX_PROOF_BYTES:
        raise AnchorError(f"proof exceeds {MAX_PROOF_BYTES} bytes")
    ts, ser, notary, op = _ots()
    try:
        ctx = ser.BytesDeserializationContext(proof)
        detached = ts.DetachedTimestampFile.deserialize(ctx)
        ctx.assert_eof()
        if not isinstance(detached.file_hash_op, op.OpSHA256):
            raise AnchorError("proof must use SHA-256 as its file hash operation")
        if detached.file_digest != digest:
            raise AnchorError("proof is for a different digest")
        found = list(detached.timestamp.all_attestations())
    except AnchorError:
        raise
    except RecursionError:
        raise AnchorError("proof nests too deeply") from None
    except Exception as exc:  # the library raises many types on hostile input
        raise AnchorError(f"malformed OpenTimestamps proof ({type(exc).__name__})") from None
    out: list[Attestation] = []
    for msg, att in found:
        if isinstance(att, notary.BitcoinBlockHeaderAttestation):
            out.append(Attestation("bitcoin", bytes(msg), height=int(att.height)))
        elif isinstance(att, notary.PendingAttestation):
            out.append(Attestation("pending", bytes(msg), uri=str(att.uri)))
        else:
            out.append(Attestation("other", bytes(msg)))
    if not out:
        raise AnchorError("proof has no attestations")
    return out


def _target(bits: int) -> int:
    exponent, mantissa = bits >> 24, bits & 0x007FFFFF
    if bits & 0x00800000:
        raise AnchorError("block header difficulty target is negative")
    if exponent <= 3:
        return mantissa >> (8 * (3 - exponent))
    return mantissa << (8 * (exponent - 3))


def check_block_header(header: bytes) -> tuple[bytes, datetime, str]:
    """Parse an 80-byte Bitcoin block header and check its proof of work against its own
    ``nBits`` target. Returns (merkle root, block time, block hash hex)."""
    if len(header) != HEADER_BYTES:
        raise AnchorError(f"a Bitcoin block header is exactly {HEADER_BYTES} bytes")
    merkle_root = header[36:68]
    n_time = int.from_bytes(header[68:72], "little")
    bits = int.from_bytes(header[72:76], "little")
    block_hash = hashlib.sha256(hashlib.sha256(header).digest()).digest()
    target = _target(bits)
    if target == 0 or int.from_bytes(block_hash, "little") > target:
        raise AnchorError("block header does not meet its proof-of-work target")
    return merkle_root, datetime.fromtimestamp(n_time, UTC), block_hash[::-1].hex()


def verify_anchor(
    proof: bytes, digest: bytes, *, block_headers: Sequence[bytes] = ()
) -> AnchorResult:
    """Verify an ``.ots`` proof for ``digest``; see the module docstring for the statuses.

    ``block_headers`` are raw 80-byte Bitcoin block headers obtained from a source the caller
    trusts (look the header up by the attested height). A header is used when its Merkle root
    equals a Bitcoin attestation's commitment; supplied headers that match none are an error.
    """
    attestations = parse_ots(proof, digest)
    result = AnchorResult("pending", digest, attestations)
    bitcoin = sorted((a for a in attestations if a.kind == "bitcoin"), key=lambda a: a.height or 0)
    if bitcoin:
        result.status = "unverified"
    for header in block_headers:
        merkle_root, block_time, block_hash = check_block_header(header)
        match = next((a for a in bitcoin if a.commitment == merkle_root), None)
        if match is None:
            raise AnchorError(
                f"block header {block_hash} does not match any Bitcoin attestation in the proof"
            )
        if result.status != "verified" or (match.height or 0) < (result.height or 0):
            result.status = "verified"
            result.height, result.block_time, result.block_hash = (
                match.height,
                block_time,
                block_hash,
            )
    return result

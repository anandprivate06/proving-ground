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
- ``unverified``: a Bitcoin attestation exists, but no block header was supplied, or the
  supplied header was not authenticated by a trusted block hash. Never reported as anchored;
- ``verified``: the commitment equals the Merkle root of a supplied 80-byte block header
  whose double-SHA-256 hash equals a block hash the caller supplied from a source they trust
  (their own node, or a block explorer they choose to trust), and the header's proof of work
  is within the mainnet range and met. The trust in the result is the trust in that block
  hash: this tool does not check that the block is on the Bitcoin best chain. The block
  height is taken from the proof's attestation; the header does not contain or prove it.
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
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "digest": self.digest.hex(),
            "height": self.height,
            "block_time": self.block_time.isoformat() if self.block_time else None,
            "block_hash": self.block_hash,
            "reason": self.reason,
            "height_source": "attestation in the proof (not proven by the header)",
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


# Bitcoin mainnet proof-of-work limit (consensus parameter ``powLimit``, compact 0x1d00ffff).
MAINNET_POW_LIMIT_BITS = 0x1D00FFFF


def _target(bits: int) -> int:
    exponent, mantissa = bits >> 24, bits & 0x007FFFFF
    if bits & 0x00800000:
        raise AnchorError("block header difficulty target is negative")
    if exponent <= 3:
        return mantissa >> (8 * (3 - exponent))
    return mantissa << (8 * (exponent - 3))


def check_block_header(header: bytes) -> tuple[bytes, datetime, str]:
    """Parse an 80-byte Bitcoin block header and sanity-check its proof of work.

    Returns (merkle root, block time, block hash hex). The target encoded in ``nBits`` must
    not be easier than the mainnet limit and the hash must meet it. This is **not**
    authentication: a header with minimum difficulty is cheap to forge, so a header counts
    only when its hash equals a block hash the caller trusts (see :func:`verify_anchor`).
    """
    if len(header) != HEADER_BYTES:
        raise AnchorError(f"a Bitcoin block header is exactly {HEADER_BYTES} bytes")
    merkle_root = header[36:68]
    n_time = int.from_bytes(header[68:72], "little")
    bits = int.from_bytes(header[72:76], "little")
    block_hash = hashlib.sha256(hashlib.sha256(header).digest()).digest()
    target = _target(bits)
    if target == 0 or target > _target(MAINNET_POW_LIMIT_BITS):
        raise AnchorError("block header difficulty target is outside the Bitcoin mainnet range")
    if int.from_bytes(block_hash, "little") > target:
        raise AnchorError("block header does not meet its proof-of-work target")
    return merkle_root, datetime.fromtimestamp(n_time, UTC), block_hash[::-1].hex()


def _block_hash(value: str) -> str:
    text = value.strip().lower()
    if len(text) != 64 or any(c not in "0123456789abcdef" for c in text):
        raise AnchorError("an expected block hash must be 64 hex characters")
    return text


def verify_anchor(
    proof: bytes,
    digest: bytes,
    *,
    block_headers: Sequence[bytes] = (),
    expected_block_hashes: Sequence[str] = (),
) -> AnchorResult:
    """Verify an ``.ots`` proof for ``digest``; see the module docstring for the statuses.

    ``block_headers`` are raw 80-byte headers; ``expected_block_hashes`` are block hashes
    (display hex) the caller obtained from a source they trust, for example their own node's
    ``getblockhash <height>``. A header that commits to an attestation is used for
    ``verified`` only if its hash is one of the expected hashes; otherwise the result stays
    ``unverified`` (header not authenticated). Supplied headers that match no attestation, and
    expected hashes that match no supplied header, are errors.
    """
    attestations = parse_ots(proof, digest)
    expected = {_block_hash(h) for h in expected_block_hashes}
    result = AnchorResult("pending", digest, attestations)
    bitcoin = sorted((a for a in attestations if a.kind == "bitcoin"), key=lambda a: a.height or 0)
    if bitcoin:
        result.status = "unverified"
        result.reason = "no block header supplied"
    seen: set[str] = set()
    for header in block_headers:
        merkle_root, block_time, block_hash = check_block_header(header)
        seen.add(block_hash)
        match = next((a for a in bitcoin if a.commitment == merkle_root), None)
        if match is None:
            raise AnchorError(
                f"block header {block_hash} does not match any Bitcoin attestation in the proof"
            )
        if block_hash not in expected:
            if result.status != "verified":
                result.reason = (
                    "header not authenticated: pass the trusted block hash for height "
                    f"{match.height} with --expected-block-hash"
                )
            continue
        if result.status != "verified" or (match.height or 0) < (result.height or 0):
            result.status = "verified"
            result.reason = None
            result.height, result.block_time, result.block_hash = (
                match.height,
                block_time,
                block_hash,
            )
    missing = expected - seen
    if missing:
        raise AnchorError(
            f"expected block hash {sorted(missing)[0]} does not match any supplied header"
        )
    return result

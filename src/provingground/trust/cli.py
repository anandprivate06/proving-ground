"""``pg cred``, ``pg log``, ``pg anchor``, ``pg trust``: trust-layer verification commands.

Every input file is read with a size cap; nothing touches the network unless a flag says so
(``--resolve-did``, ``--fetch-status``), except ``pg trust witness``, whose purpose is to
fetch the log (see ``witness.py``). Exit codes: 0 verified, 1 failed or error, 3 not
fully verified: for ``pg cred verify`` the revocation status was not checked (no status
source given); for ``pg anchor verify`` the anchor is pending or unauthenticated.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from provingground.trust._codec import strict_json

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_SCORECARD_BYTES = 16 * 1024 * 1024
EXIT_NOT_YET = 3
_HEX = re.compile(r"[0-9a-fA-F]+")


def _read(path: Path, max_bytes: int = MAX_FILE_BYTES) -> bytes:
    with open(path, "rb") as fh:
        raw = fh.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError(f"{path}: exceeds {max_bytes} bytes")
    return raw


def _read_json(path: Path, max_bytes: int = MAX_FILE_BYTES) -> dict[str, Any]:
    doc = strict_json(_read(path, max_bytes), max_bytes=max_bytes, what=str(path))
    if not isinstance(doc, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return doc


def _hex32(text: str, what: str) -> bytes:
    text = text.strip()
    if len(text) != 64 or not _HEX.fullmatch(text):
        raise ValueError(f"{what} must be 64 hex characters")
    return bytes.fromhex(text)


def _public_key(args: argparse.Namespace) -> bytes | None:
    return _read(args.public_key, 64 * 1024) if args.public_key else None


def _key_note(source: str) -> str:
    if source == "pinned":
        return "signed by a pinned VEXLARI key"
    return "signed by the supplied --public-key (NOT a pinned VEXLARI key)"


# --- pg cred ----------------------------------------------------------------------------


def cmd_cred_verify(args: argparse.Namespace) -> int:
    from provingground.trust.vc import verify_credential

    scorecard = _read_json(args.scorecard, MAX_SCORECARD_BYTES) if args.scorecard else None
    result = verify_credential(
        _read(args.path),
        scorecard=scorecard,
        status_list_tokens=[_read(p) for p in args.status_list or []],
        fetch_status=args.fetch_status,
        resolve_did=args.resolve_did,
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.status_checked else EXIT_NOT_YET
    subject = result.credential["credentialSubject"]
    source = (
        "pinned VEXLARI keyset"
        if result.key.source == "pinned"
        else "did:web document fetched from https://proving.vexlari.tech (trust: DNS + TLS)"
    )
    print(f"{args.path}: credential signature valid ({result.key.kid}, key from {source})")
    print(
        f"  Scorecard {subject['scorecard']['id']}: suite {subject['suite']['name']} "
        f"{subject['suite']['version']}, tier {subject['tier']}, {subject['assessment']}"
    )
    if result.scorecard_checked:
        print("  Scorecard file: hash and key fields match")
    else:
        print("  Scorecard file: not supplied (pass --scorecard to check the hash)")
    for s in result.status:
        print(f"  status {s.purpose} [{s.index}]: {s.label}")
    if not result.status_checked:
        print("  revocation status NOT checked (exit 3): pass --status-list FILE or --fetch-status")
        return EXIT_NOT_YET
    return 0


# --- pg log -----------------------------------------------------------------------------


def cmd_log_inclusion(args: argparse.Namespace) -> int:
    from provingground.trust.log import (
        entry_leaf_hash,
        parse_inclusion_proof,
        verify_inclusion,
        verify_sth,
    )

    if bool(args.leaf_hash) == bool(args.entry):
        raise ValueError("pass exactly one of --leaf-hash or --entry")
    leaf = (
        _hex32(args.leaf_hash, "--leaf-hash")
        if args.leaf_hash
        else entry_leaf_hash(_read_json(args.entry))
    )
    sth = verify_sth(_read_json(args.sth), public_key_pem=_public_key(args))
    index, size, path = parse_inclusion_proof(_read_json(args.proof))
    if size != sth.tree_size:
        raise ValueError(f"proof is for tree size {size}, the STH is for {sth.tree_size}")
    verify_inclusion(index, size, leaf, path, sth.root_hash)
    print(
        f"inclusion: OK: leaf {leaf.hex()} is entry {index} of {sth.log} at size {size} "
        f"(STH {sth.timestamp.isoformat()}, {_key_note(sth.key_source)}, key_id={sth.key_id})"
    )
    return 0


def cmd_log_consistency(args: argparse.Namespace) -> int:
    from provingground.trust.log import parse_consistency_proof, verify_consistency, verify_sth

    key = _public_key(args)
    old = verify_sth(_read_json(args.old_sth), public_key_pem=key)
    new = verify_sth(_read_json(args.new_sth), public_key_pem=key)
    if old.log != new.log:
        raise ValueError("the two STHs are for different logs")
    first, second, path = parse_consistency_proof(_read_json(args.proof))
    if (first, second) != (old.tree_size, new.tree_size):
        raise ValueError(
            f"proof is for sizes {first} -> {second}, the STHs are "
            f"{old.tree_size} -> {new.tree_size}"
        )
    verify_consistency(first, second, old.root_hash, new.root_hash, path)
    print(
        f"consistency: OK: {new.log} at size {second} extends size {first} "
        f"(append-only; {_key_note(new.key_source)})"
    )
    return 0


# --- pg anchor --------------------------------------------------------------------------


def _header(value: str) -> bytes:
    text = value.strip()
    if not (len(text) == 160 and _HEX.fullmatch(text)):
        text = _read(Path(value), 1024).decode("ascii", "replace").strip()
    if len(text) != 160 or not _HEX.fullmatch(text):
        raise ValueError("--header must be 160 hex characters (80 bytes) or such a file")
    return bytes.fromhex(text)


def cmd_anchor_verify(args: argparse.Namespace) -> int:
    from provingground.trust.anchor import MAX_PROOF_BYTES, verify_anchor
    from provingground.trust.log import verify_sth

    if bool(args.digest) == bool(args.sth):
        raise ValueError("pass exactly one of --digest or --sth")
    if args.digest:
        digest = _hex32(args.digest, "--digest")
    else:
        digest = verify_sth(_read_json(args.sth), public_key_pem=_public_key(args)).root_hash
    result = verify_anchor(
        _read(args.path, MAX_PROOF_BYTES),
        digest,
        block_headers=[_header(h) for h in args.block_header or []],
        expected_block_hashes=args.expected_block_hash or [],
    )
    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    elif result.status == "verified":
        when = result.block_time.isoformat() if result.block_time else "?"
        print(
            f"anchor: VERIFIED: digest {digest.hex()} is committed in the Bitcoin block with "
            f"hash {result.block_hash} (time {when}), the hash you supplied as trusted. "
            f"Height {result.height} comes from the proof's attestation and is not proven by "
            "the header; that the block is on the best chain rests on where you got its hash. "
            "This proves the hash existed by then, not that any result is correct."
        )
    elif result.status == "unverified":
        heights = sorted({a.height for a in result.attestations if a.height is not None})
        print(
            f"anchor: UNVERIFIED ({result.reason}): the proof claims Bitcoin block height(s) "
            f"{heights} (from the attestation); nothing was authenticated against Bitcoin. "
            "From your own node: H=$(bitcoin-cli getblockhash <height>), then pass "
            '--header "$(bitcoin-cli getblockheader $H false)" --expected-block-hash $H.'
        )
    else:
        print(
            "anchor: PENDING: only calendar attestations; not yet in Bitcoin. Upgrade the proof "
            "later (ots upgrade) and verify again."
        )
    return 0 if result.status == "verified" else EXIT_NOT_YET


# --- pg trust ---------------------------------------------------------------------------


def cmd_trust_witness(args: argparse.Namespace) -> int:
    from provingground.trust.witness import run

    return run(args)


# --- parser -----------------------------------------------------------------------------


def add_trust_commands(sub: Any) -> None:
    cred = sub.add_parser("cred", help="Scorecard credential (W3C VC 2.0, vc+jwt) commands")
    cred_sub = cred.add_subparsers(dest="cred_cmd", required=True)
    cv = cred_sub.add_parser(
        "verify", help="verify a Scorecard credential against the pinned VEXLARI keyset"
    )
    cv.add_argument("path", type=Path, help="credential file (compact JWS, application/vc+jwt)")
    cv.add_argument("--scorecard", type=Path, help="check the Scorecard hash and key fields")
    cv.add_argument(
        "--status-list",
        type=Path,
        action="append",
        metavar="FILE",
        help="a status list credential (vc+jwt) to check revocation offline (repeatable)",
    )
    cv.add_argument(
        "--fetch-status",
        action="store_true",
        help="fetch the status list credential over https (size and time capped)",
    )
    cv.add_argument(
        "--resolve-did",
        action="store_true",
        help="fetch https://proving.vexlari.tech/.well-known/did.json instead of using the "
        "pinned keyset (trust then rests on DNS and TLS)",
    )
    cv.add_argument("--json", action="store_true", help="machine-readable output")
    cv.set_defaults(func=cmd_cred_verify)

    log = sub.add_parser("log", help="transparency log (RFC 6962 Merkle tree) proof checks")
    log_sub = log.add_subparsers(dest="log_cmd", required=True)
    li = log_sub.add_parser(
        "verify-inclusion", help="check that an entry is in the log at a signed tree head"
    )
    li.add_argument("--sth", type=Path, required=True, help="signed tree head (JSON)")
    li.add_argument("--proof", type=Path, required=True, help="inclusion proof (JSON)")
    li.add_argument("--leaf-hash", help="leaf hash (64 hex)")
    li.add_argument("--entry", type=Path, help="log entry (JSON, vexlari-log-entry/1)")
    li.add_argument(
        "--public-key", type=Path, help="verify the STH with this key instead (not VEXLARI)"
    )
    li.set_defaults(func=cmd_log_inclusion)
    lc = log_sub.add_parser(
        "verify-consistency", help="check that a newer tree head extends an older one"
    )
    lc.add_argument("--old-sth", type=Path, required=True)
    lc.add_argument("--new-sth", type=Path, required=True)
    lc.add_argument("--proof", type=Path, required=True, help="consistency proof (JSON)")
    lc.add_argument(
        "--public-key", type=Path, help="verify the STHs with this key instead (not VEXLARI)"
    )
    lc.set_defaults(func=cmd_log_consistency)

    anc = sub.add_parser("anchor", help="OpenTimestamps (Bitcoin) anchor checks")
    anc_sub = anc.add_subparsers(dest="anchor_cmd", required=True)
    av = anc_sub.add_parser(
        "verify", help="verify an .ots proof for a digest (exit 3: pending or unverified)"
    )
    av.add_argument("path", type=Path, help="OpenTimestamps proof (.ots)")
    av.add_argument("--digest", help="the anchored SHA-256 digest (64 hex), e.g. an STH root")
    av.add_argument("--sth", type=Path, help="take the digest from this signed tree head")
    av.add_argument(
        "--public-key", type=Path, help="verify --sth with this key instead (not VEXLARI)"
    )
    av.add_argument(
        "--header",
        "--block-header",
        dest="block_header",
        action="append",
        metavar="HEX|FILE",
        help="80-byte Bitcoin block header (160 hex) or a file holding it (repeatable)",
    )
    av.add_argument(
        "--expected-block-hash",
        action="append",
        metavar="HASH",
        help="block hash (64 hex) from a source you trust, e.g. your node's getblockhash "
        "<height>; without it a header never yields 'verified' (repeatable)",
    )
    av.add_argument("--json", action="store_true", help="machine-readable output")
    av.set_defaults(func=cmd_anchor_verify)

    trust = sub.add_parser("trust", help="trust-layer operations (log witness)")
    trust_sub = trust.add_subparsers(dest="trust_cmd", required=True)
    tw = trust_sub.add_parser(
        "witness",
        help="witness the VEXLARI log's latest STH into a state directory (exit 2: fork)",
    )
    tw.add_argument("--base-url", default="https://proving-api.vexlari.tech", help="https only")
    tw.add_argument(
        "--state-dir",
        type=Path,
        default=Path("trust/sth"),
        help="witness records (default trust/sth)",
    )
    tw.add_argument("--log-path", default="log/1", help="log path under the base URL")
    tw.add_argument(
        "--status-list",
        type=int,
        action="append",
        metavar="N",
        help="status list id to record (repeatable; default 1) [TBD: discovery]",
    )
    tw.add_argument(
        "--status-id-base",
        help="https origin that status list credentials carry in their id "
        "(default: --base-url); each id must be <origin>/credentials/status/<n>",
    )
    tw.add_argument(
        "--require-state",
        action="store_true",
        help="the witness is bootstrapped: a missing 'latest' is a failure (exit 2), and so is "
        "a log that is not live",
    )
    tw.add_argument(
        "--max-sth-age-hours",
        type=float,
        help="fail (exit 2) if the served STH is older than this [TBD: default off]",
    )
    tw.add_argument(
        "--stall-warn-days",
        type=float,
        help="warn if the tree size has not grown for this many days [TBD: default off]",
    )
    tw.set_defaults(func=cmd_trust_witness)

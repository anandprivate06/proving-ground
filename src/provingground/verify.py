"""Verify a cloud-issued Scorecard signature (issuing stays with the hosted service).

The signature covers the RFC 8785 canonical JSON of the Scorecard without its ``signature``
member. ``value`` is base64url (no padding). ES256 values are JWS-style raw ``r||s`` (64 bytes).
Needs the optional extra: ``pip install 'axtrue-proving-ground[verify]'``.
"""

from __future__ import annotations

import base64
import importlib
import re
from collections.abc import Mapping
from typing import Any

from provingground.jcs import canonicalize


class SignatureError(ValueError):
    """Missing, malformed or invalid signature."""


def signing_input(scorecard: Mapping[str, Any]) -> bytes:
    return canonicalize({k: v for k, v in scorecard.items() if k != "signature"})


_B64URL = re.compile(r"[A-Za-z0-9_-]+")


def b64url_decode(value: str, what: str = "signature value") -> bytes:
    """Strict unpadded base64url: one accepted encoding per byte string.

    Rejects characters outside ``[A-Za-z0-9_-]`` (the lenient stdlib decoder skips them),
    ``=`` padding, impossible lengths and non-zero trailing bits.
    """
    if not isinstance(value, str) or not _B64URL.fullmatch(value) or len(value) % 4 == 1:
        raise SignatureError(f"{what} is not unpadded base64url")
    raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode() != value:
        raise SignatureError(f"{what} is not canonical base64url")
    return raw


def b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _b64url(value: str) -> bytes:
    return b64url_decode(value)


def verify_signature_bytes(alg: object, raw: bytes, data: bytes, public_key_pem: bytes) -> None:
    """Check a JWS-style signature ``raw`` over ``data``; raise :class:`SignatureError`.

    ES256 values are raw ``r||s`` (64 bytes, RFC 7518 section 3.4); PS256/RS256 are the RSA
    signature bytes.
    """
    try:
        hashes = importlib.import_module("cryptography.hazmat.primitives.hashes")
        serialization = importlib.import_module("cryptography.hazmat.primitives.serialization")
        ec = importlib.import_module("cryptography.hazmat.primitives.asymmetric.ec")
        padding = importlib.import_module("cryptography.hazmat.primitives.asymmetric.padding")
        rsa = importlib.import_module("cryptography.hazmat.primitives.asymmetric.rsa")
        utils = importlib.import_module("cryptography.hazmat.primitives.asymmetric.utils")
        exceptions = importlib.import_module("cryptography.exceptions")
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise SignatureError(
            "install the verify extra: pip install 'axtrue-proving-ground[verify]'"
        ) from exc
    key = serialization.load_pem_public_key(public_key_pem)
    try:
        if alg == "ES256":
            if not isinstance(key, ec.EllipticCurvePublicKey) or key.curve.name != "secp256r1":
                raise SignatureError("ES256 needs a P-256 public key")
            if len(raw) != 64:
                raise SignatureError("ES256 signature must be 64 bytes (r||s)")
            der = utils.encode_dss_signature(
                int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")
            )
            key.verify(der, data, ec.ECDSA(hashes.SHA256()))
        elif alg in {"RS256", "PS256"}:
            if not isinstance(key, rsa.RSAPublicKey):
                raise SignatureError(f"{alg} needs an RSA public key")
            pad = (
                padding.PKCS1v15()
                if alg == "RS256"
                else padding.PSS(
                    mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256.digest_size
                )
            )
            key.verify(raw, data, pad, hashes.SHA256())
        else:
            raise SignatureError(f"unsupported alg {alg!r}")
    except exceptions.InvalidSignature as exc:
        raise SignatureError("signature does not match") from exc


def verify_scorecard(scorecard: Mapping[str, Any], public_key_pem: bytes) -> str:
    """Return the ``key_id`` if the signature is valid; raise :class:`SignatureError` otherwise.

    Works for any JSON document signed the same way (for example a signed tree head).
    """
    sig = scorecard.get("signature")
    if not isinstance(sig, Mapping):
        raise SignatureError("scorecard has no signature (local runs are unsigned)")
    raw = _b64url(str(sig.get("value", "")))
    verify_signature_bytes(sig.get("alg"), raw, signing_input(scorecard), public_key_pem)
    return str(sig.get("key_id"))


MIN_RSA_BITS = 2048
"""Smallest RSA modulus ``self_sign`` accepts (P-256 EC keys are always accepted)."""


# Characters that look like others in common fonts, folded to one representative. A small
# skeleton map (in the spirit of Unicode TR39), enough for the word "vexlari"; not exhaustive.
_CONFUSABLES = str.maketrans(
    {
        "1": "l",
        "i": "l",
        "|": "l",
        "!": "l",
        "\u0131": "l",  # dotless i
        "0": "o",
        "3": "e",
        "4": "a",
        "@": "a",
        "5": "s",
        "$": "s",
        "\u0430": "a",  # Cyrillic
        "\u0435": "e",
        "\u0445": "x",
        "\u0456": "l",
        "\u0475": "v",
        "\u03b1": "a",  # Greek
        "\u03b5": "e",
        "\u03c7": "x",
        "\u03bd": "v",
        "\u03b9": "l",
    }
)


SELF_SIGNING_KEY_ID_PATTERN = r"^[A-Za-z0-9._:-]{1,64}$"
"""Key ids ``pg sign`` accepts: 1 to 64 ASCII letters, digits, ``.``, ``_``, ``:`` or ``-``.
Anything else (accented, small-capital, Cyrillic, Greek, symbol or invisible characters) is
refused outright, so Unicode look-alikes of a VEXLARI key id cannot be used."""


def key_id_skeleton(key_id: str) -> str:
    """A comparison form of a key id: NFKC, casefold, a small look-alike fold (``1``, ``i``,
    ``|`` → ``l``; ``0`` → ``o``; ``3`` → ``e``; ``4`` → ``a``; plus a few others) and every
    separator or other non-alphanumeric character dropped. ``VEXlARI``, ``vexIari``,
    ``vex1ari`` and ``v-e-x-l-a-r-i`` share the skeleton of ``vexlari``.

    Not exhaustive: it is the second line of defence. Self-signing key ids are first limited
    to ASCII by :data:`SELF_SIGNING_KEY_ID_PATTERN`."""
    import unicodedata

    text = unicodedata.normalize("NFKC", key_id).casefold()
    text = text.translate(_CONFUSABLES)
    return "".join(
        ch for ch in text if ch.isalnum() and unicodedata.category(ch) not in ("Cf", "Mn")
    )


def check_self_signing_key_id(key_id: str, keyset: Mapping[str, Any] | None = None) -> None:
    """Refuse key ids that could be mistaken for a VEXLARI key:

    - anything outside :data:`SELF_SIGNING_KEY_ID_PATTERN` (ASCII only);
    - any key id whose :func:`key_id_skeleton` *contains* that of ``vexlari``
      (``prod-vexlari``, ``my_vexlari_key``, ``vexIari`` ...);
    - any key id whose skeleton equals that of a pinned key id."""
    import re

    from provingground.trust import pinned_keys

    keys = pinned_keys() if keyset is None else keyset
    if not key_id or not key_id.strip():
        raise SignatureError("a key id is required")
    if not re.fullmatch(SELF_SIGNING_KEY_ID_PATTERN, key_id):
        raise SignatureError(
            f"self-signing key id {key_id!r} is not allowed: use 1 to 64 ASCII letters, digits,"
            " '.', '_', ':' or '-' (other characters are refused so that look-alikes of a"
            " VEXLARI key id cannot slip through)"
        )
    skeleton = key_id_skeleton(key_id)
    if key_id_skeleton("vexlari") in skeleton:
        raise SignatureError(
            "self-signing key ids may not contain 'vexlari' (or a look-alike of it)"
        )
    if key_id in keys:
        raise SignatureError(f"key id {key_id!r} is a pinned VEXLARI key id")
    for pinned in keys:
        if key_id_skeleton(str(pinned)) == skeleton:
            raise SignatureError(
                f"key id {key_id!r} is a look-alike of the pinned VEXLARI key id {pinned!r}"
            )


def self_sign(
    scorecard: Mapping[str, Any],
    private_key_pem: bytes,
    *,
    key_id: str,
    verify_url: str,
    password: bytes | None = None,
    keyset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a copy of a Scorecard v1/v1.1 signed with your own key (ES256 for a P-256 key,
    PS256 for an RSA key). It stays **self-assessed** (tier claim at most 1): only a key pinned
    in this package can make a Scorecard VEXLARI-verified.

    ``scoring`` is recomputed with ``signature_expected: true`` (part of the signed data and of
    the Auditability score), and so is the reported ``adaptation`` block, which quotes the tier
    claim. Needs the ``verify`` extra (``cryptography``).

    Refuses RSA keys under :data:`MIN_RSA_BITS`, key ids that look like VEXLARI key ids (see
    :func:`check_self_signing_key_id`) and the private half of any pinned VEXLARI public key.
    ``password`` decrypts an encrypted PEM. The signature is self-asserted: ``verify_url`` and
    ``key_id`` are whatever the signer says.
    """
    import copy

    from provingground.scoring import ScoringConfig, compute_scoring
    from provingground.scoring.adaptation import AdaptationConfig, compute_adaptation

    try:
        hashes = importlib.import_module("cryptography.hazmat.primitives.hashes")
        serialization = importlib.import_module("cryptography.hazmat.primitives.serialization")
        ec = importlib.import_module("cryptography.hazmat.primitives.asymmetric.ec")
        padding = importlib.import_module("cryptography.hazmat.primitives.asymmetric.padding")
        rsa = importlib.import_module("cryptography.hazmat.primitives.asymmetric.rsa")
        utils = importlib.import_module("cryptography.hazmat.primitives.asymmetric.utils")
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise SignatureError(
            "install the verify extra: pip install 'axtrue-proving-ground[verify]'"
        ) from exc
    if "scoring" not in scorecard:
        raise SignatureError("only Scorecard v1 / v1.1 can be self-signed (no scoring block)")
    if scorecard["scoring"].get("assessment") != "self-assessed":
        raise SignatureError("only a self-assessed Scorecard can be self-signed")
    check_self_signing_key_id(key_id, keyset)
    if not verify_url.startswith("https://"):
        raise SignatureError(
            "verify_url must be an https:// URL where your public key is published"
        )
    try:
        key = serialization.load_pem_private_key(private_key_pem, password=password)
    except (TypeError, ValueError) as exc:
        raise SignatureError(f"cannot load the private key: {exc}") from exc
    from provingground.trust import is_pinned_public_key

    public_pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    if is_pinned_public_key(public_pem, keyset):
        raise SignatureError("this is a pinned VEXLARI key: it may not self-sign")
    sc = copy.deepcopy(dict(scorecard))
    sc.pop("signature", None)
    config = ScoringConfig.from_scorecard(sc["scoring"]["config"])
    sc["scoring"] = compute_scoring(sc, config, signature_expected=True)
    if "adaptation" in sc:
        block = compute_adaptation(sc, AdaptationConfig.from_mapping(sc["adaptation"]["config"]))
        if block is not None:
            sc["adaptation"] = block
    if isinstance(key, ec.EllipticCurvePrivateKey) and key.curve.name == "secp256r1":
        alg = "ES256"
    elif isinstance(key, rsa.RSAPrivateKey):
        if key.key_size < MIN_RSA_BITS:
            raise SignatureError(f"RSA keys must have at least {MIN_RSA_BITS} bits")
        alg = "PS256"
    else:
        raise SignatureError("self-signing needs a P-256 EC key (ES256) or an RSA key (PS256)")
    sc["signature"] = {"alg": alg, "key_id": key_id, "value": "", "verify_url": verify_url}
    data = signing_input(sc)
    if alg == "ES256":
        r, s = utils.decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA256())))
        raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    else:
        pss = padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256.digest_size)
        raw = key.sign(data, pss, hashes.SHA256())
    sc["signature"]["value"] = b64url_encode(raw)
    return sc


def sign_json_document(
    document: Mapping[str, Any],
    private_key_pem: bytes,
    *,
    key_id: str,
    verify_url: str,
    password: bytes | None = None,
    keyset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Self-sign any JSON document in the Scorecard scheme (added for ADR-0023 reports).

    Same key rules as :func:`self_sign` (P-256 → ES256, RSA ≥ :data:`MIN_RSA_BITS` → PS256, no
    VEXLARI-like key ids, never a pinned key), but nothing is recomputed: the signature covers
    the RFC 8785 form of ``document`` without its ``signature`` member (:func:`signing_input`)
    and is checked by :func:`verify_scorecard`. The result is self-assessed.
    """
    import copy

    try:
        hashes = importlib.import_module("cryptography.hazmat.primitives.hashes")
        serialization = importlib.import_module("cryptography.hazmat.primitives.serialization")
        ec = importlib.import_module("cryptography.hazmat.primitives.asymmetric.ec")
        padding = importlib.import_module("cryptography.hazmat.primitives.asymmetric.padding")
        rsa = importlib.import_module("cryptography.hazmat.primitives.asymmetric.rsa")
        utils = importlib.import_module("cryptography.hazmat.primitives.asymmetric.utils")
    except ImportError as exc:  # pragma: no cover - depends on installed extras
        raise SignatureError(
            "install the verify extra: pip install 'axtrue-proving-ground[verify]'"
        ) from exc
    check_self_signing_key_id(key_id, keyset)
    if not verify_url.startswith("https://"):
        raise SignatureError(
            "verify_url must be an https:// URL where your public key is published"
        )
    try:
        key = serialization.load_pem_private_key(private_key_pem, password=password)
    except (TypeError, ValueError) as exc:
        raise SignatureError(f"cannot load the private key: {exc}") from exc
    from provingground.trust import is_pinned_public_key

    public_pem = key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    if is_pinned_public_key(public_pem, keyset):
        raise SignatureError("this is a pinned VEXLARI key: it may not self-sign")
    if isinstance(key, ec.EllipticCurvePrivateKey) and key.curve.name == "secp256r1":
        alg = "ES256"
    elif isinstance(key, rsa.RSAPrivateKey):
        if key.key_size < MIN_RSA_BITS:
            raise SignatureError(f"RSA keys must have at least {MIN_RSA_BITS} bits")
        alg = "PS256"
    else:
        raise SignatureError("self-signing needs a P-256 EC key (ES256) or an RSA key (PS256)")
    doc = copy.deepcopy(dict(document))
    doc.pop("signature", None)
    doc["signature"] = {"alg": alg, "key_id": key_id, "value": "", "verify_url": verify_url}
    data = signing_input(doc)
    if alg == "ES256":
        r, s = utils.decode_dss_signature(key.sign(data, ec.ECDSA(hashes.SHA256())))
        raw = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    else:
        pss = padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256.digest_size)
        raw = key.sign(data, pss, hashes.SHA256())
    doc["signature"]["value"] = b64url_encode(raw)
    return doc

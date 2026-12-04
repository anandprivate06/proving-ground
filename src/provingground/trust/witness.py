"""Daily witness of the VEXLARI transparency log (``pg trust witness``).

Each run fetches the log's latest signed tree head (STH), verifies it against the pinned
keyset with the ``sth`` purpose, checks that it extends the last witnessed STH (RFC 9162
consistency proof), and records it in a state directory (``trust/sth/`` in this repository)
together with the SHA-256 and ``validUntil`` of every current status list credential, so
revocations are witnessed from day one. Committed to git, the records get independent
timestamps; a log that shows different histories to different parties becomes loud.

A **fork** is any of: the tree shrank, the same size has a different root, or the
consistency proof fails. It raises :class:`WitnessFork` and writes nothing.

State directory layout (all files written deterministically, atomically, never from the
wall clock)::

    <tree_size>-<STH timestamp as YYYYMMDDTHHMMSSZ>.json   one witness record per STH
    latest                                                 name of the newest record

Network rules: https only, no redirects, hard size caps and an overall timeout per request,
and only URLs built from the configured base URL.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import urllib.parse
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from provingground._http import HTTPCallError, HTTPStatusError, get_bytes
from provingground.trust import Keyset, TrustError
from provingground.trust._codec import strict_json, utcnow
from provingground.trust.log import (
    LogError,
    SignedTreeHead,
    parse_consistency_proof,
    verify_consistency,
    verify_sth,
)
from provingground.trust.vc import (
    MAX_STATUS_LIST_CREDENTIAL_BYTES,
    CredentialError,
    verify_status_list_credential,
)

WITNESS_FORMAT = "vexlari-sth-witness/1"
DEFAULT_BASE_URL = "https://proving-api.vexlari.tech"
DEFAULT_LOG_PATH = "log/1"
# [TBD] The hosted service documents no status list index yet: list ids come from config
# (``--status-list``); list 1 exists from day one (docs/trust/credentials.md).
DEFAULT_STATUS_LISTS = (1,)
MAX_STH_BYTES = 64 * 1024
MAX_PROOF_BYTES = 64 * 1024
MAX_RECORD_BYTES = 4 * 1024 * 1024
MAX_STATUS_LISTS = 64
FETCH_TIMEOUT_S = 15.0
LATEST = "latest"
_RECORD_NAME = re.compile(r"[0-9]{1,19}-[0-9]{8}T[0-9]{6}Z\.json")

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_FORK = 2

Fetcher = Callable[[str, int], bytes]


class WitnessError(RuntimeError):
    """The witness could not complete (network failure, bad state); nothing was written."""


class WitnessFork(WitnessError):
    """The log is not append-only or its tree head does not verify: do not commit."""


class LogNotLive(WitnessError):
    """The keyset is empty or the log endpoint answered 404: the cloud log is not live yet."""


@dataclass(frozen=True)
class WitnessResult:
    status: str  # "witnessed", "unchanged" or "not-live"
    tree_size: int | None = None
    path: Path | None = None
    detail: str = ""
    warnings: tuple[str, ...] = ()


def default_fetch(url: str, max_bytes: int) -> bytes:
    """https GET with an overall timeout, a size cap and no redirects."""
    try:
        return get_bytes(url, timeout=FETCH_TIMEOUT_S, max_bytes=max_bytes, https_only=True)
    except HTTPCallError as exc:
        raise _from_http(exc) from None


def _from_http(exc: HTTPCallError) -> WitnessError:
    if isinstance(exc, HTTPStatusError) and exc.code == 404:
        return LogNotLive(str(exc))
    return WitnessError(str(exc))


def _check_base_url(base_url: str) -> str:
    parts = urllib.parse.urlsplit(base_url)
    if (
        parts.scheme != "https"
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
    ):
        raise WitnessError("base URL must be a plain https URL (no credentials, query or fragment)")
    return base_url.rstrip("/")


def _check_log_path(log_path: str) -> str:
    path = log_path.strip("/")
    if not re.fullmatch(r"[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*", path) or ".." in path.split("/"):
        raise WitnessError("log path must be plain path segments such as 'log/1'")
    return path


def _json_object(raw: bytes, max_bytes: int, what: str) -> dict[str, Any]:
    try:
        doc = strict_json(raw, max_bytes=max_bytes, what=what)
    except ValueError as exc:
        raise WitnessFork(f"{what}: {exc}") from None
    if not isinstance(doc, dict):
        raise WitnessFork(f"{what} must be a JSON object")
    return doc


def _stamp(sth: SignedTreeHead) -> str:
    return sth.timestamp.strftime("%Y%m%dT%H%M%SZ")


def record_name(sth: SignedTreeHead) -> str:
    return f"{sth.tree_size}-{_stamp(sth)}.json"


def _dump(doc: dict[str, Any]) -> bytes:
    """Deterministic bytes: sorted keys, 2-space indent, LF, one trailing newline."""
    return (json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("ascii")


def _atomic_write(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".witness-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _record_key(name: str) -> tuple[int, str]:
    size, _, rest = name.partition("-")
    return int(size), rest.removesuffix(".json")


def list_records(state_dir: Path) -> list[str]:
    """Record names in the state directory, oldest first (by tree size, then STH timestamp)."""
    if not state_dir.is_dir():
        return []
    names = [p.name for p in state_dir.iterdir() if _RECORD_NAME.fullmatch(p.name)]
    return sorted(names, key=_record_key)


def load_last(state_dir: Path, keyset: Keyset) -> tuple[SignedTreeHead, dict[str, Any]] | None:
    """The last witnessed STH (re-verified) and its record, or None for a first witness.

    ``latest`` is not trusted on its own: it must name the record of the verified STH inside
    it and be the newest record in the directory, and the records must be monotonic in tree
    size and STH timestamp. A forged or rolled-back pointer is a fork (:class:`WitnessFork`).
    """
    pointer = state_dir / LATEST
    if pointer.is_symlink():
        raise WitnessFork(f"{pointer} is a symlink: refusing it")
    if not pointer.is_file():
        return None
    name = pointer.read_text(encoding="ascii", errors="replace").strip()
    if not _RECORD_NAME.fullmatch(name):
        raise WitnessError(f"{pointer}: not a witness record name")
    path = state_dir / name
    if path.is_symlink():
        raise WitnessFork(f"{path} is a symlink: refusing it")
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_RECORD_BYTES + 1)
        record = strict_json(raw, max_bytes=MAX_RECORD_BYTES, what=str(path))
    except (OSError, ValueError) as exc:
        raise WitnessError(f"cannot read last witnessed STH {path}: {exc}") from None
    if not isinstance(record, dict) or record.get("format") != WITNESS_FORMAT:
        raise WitnessError(f"{path}: not a {WITNESS_FORMAT} record")
    try:
        sth = verify_sth(record.get("sth") or {}, keyset=keyset)
    except LogError as exc:
        raise WitnessError(f"last witnessed STH {path} does not verify: {exc}") from None
    if name != record_name(sth):
        raise WitnessFork(f"{pointer} names {name} but that record holds {record_name(sth)}")
    records = list_records(state_dir)
    if records[-1] != name:
        raise WitnessFork(
            f"{pointer} names {name} but a newer record exists ({records[-1]}): rolled-back pointer"
        )
    stamps = [_record_key(r)[1] for r in records]
    if stamps != sorted(stamps):
        raise WitnessFork(f"records in {state_dir} are not monotonic in tree size and timestamp")
    return sth, record


def _check_extends(
    old: SignedTreeHead, new: SignedTreeHead, base: str, log_path: str, fetch: Fetcher
) -> None:
    if new.log != old.log:
        raise WitnessFork(f"log name changed from {old.log!r:.200} to {new.log!r:.200}")
    if new.tree_size < old.tree_size:
        raise WitnessFork(
            f"FORK: tree size decreased from {old.tree_size} to {new.tree_size} (not append-only)"
        )
    if new.tree_size == old.tree_size:
        if new.root_hash != old.root_hash:
            raise WitnessFork(
                f"FORK: two different roots at tree size {old.tree_size}: "
                f"{old.root_hash.hex()} (witnessed) vs {new.root_hash.hex()} (served)"
            )
    if new.timestamp < old.timestamp:
        raise WitnessFork(
            f"FORK: STH timestamp went backwards: {new.timestamp.isoformat()} is earlier than "
            f"the witnessed {old.timestamp.isoformat()}"
        )
    if new.tree_size == old.tree_size:
        return
    url = f"{base}/{log_path}/proof/consistency?first={old.tree_size}&second={new.tree_size}"
    try:
        raw = fetch(url, MAX_PROOF_BYTES)
    except LogNotLive as exc:
        raise WitnessError(f"consistency proof endpoint answered 404: {exc}") from None
    try:
        first, second, path = parse_consistency_proof(
            _json_object(raw, MAX_PROOF_BYTES, "consistency proof")
        )
        if (first, second) != (old.tree_size, new.tree_size):
            raise LogError(
                f"proof is for sizes {first} -> {second}, wanted {old.tree_size} -> {new.tree_size}"
            )
        verify_consistency(first, second, old.root_hash, new.root_hash, path)
    except LogError as exc:
        raise WitnessFork(
            f"FORK: no valid consistency proof from size {old.tree_size} to {new.tree_size}: {exc}"
        ) from None


def _witness_status_list(
    list_id: int, base: str, id_base: str, keyset: Keyset, fetch: Fetcher, now: datetime
) -> dict[str, Any]:
    import hashlib

    url = f"{base}/credentials/status/{list_id}"
    try:
        raw = fetch(url, MAX_STATUS_LIST_CREDENTIAL_BYTES)
    except LogNotLive as exc:
        raise WitnessError(f"status list {list_id} answered 404: {exc}") from None
    try:
        cred = verify_status_list_credential(raw, keyset=keyset, now=now)
    except CredentialError as exc:
        raise WitnessFork(f"status list {list_id} does not verify: {exc}") from None
    expected = f"{id_base}/credentials/status/{list_id}"
    if cred.get("id") != expected:
        raise WitnessFork(
            f"status list {list_id} is for {cred.get('id')!r:.200}, expected {expected!r}"
        )
    subject_id = cred["credentialSubject"].get("id")
    if subject_id is not None and subject_id != f"{expected}#list":
        raise WitnessFork(f"status list {list_id} subject id is {subject_id!r:.200}, not the list")
    return {
        "id": list_id,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "valid_until": cred["validUntil"],
    }


def _stall_warnings(
    state_dir: Path, sth: SignedTreeHead, stall_warn: timedelta | None
) -> tuple[str, ...]:
    """Warn when the tree has been at this size since an STH at least ``stall_warn`` ago."""
    if stall_warn is None:
        return ()
    same = [n for n in list_records(state_dir) if _record_key(n)[0] == sth.tree_size]
    if not same:
        return ()
    first = datetime.strptime(_record_key(same[0])[1], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
    if sth.timestamp - first >= stall_warn:
        return (
            f"the log has been at tree size {sth.tree_size} since {first.isoformat()} "
            f"(no growth for {sth.timestamp - first})",
        )
    return ()


def witness(
    base_url: str,
    state_dir: Path,
    keyset: Keyset,
    *,
    status_lists: Sequence[int] = DEFAULT_STATUS_LISTS,
    log_path: str = DEFAULT_LOG_PATH,
    status_id_base: str | None = None,
    require_state: bool = False,
    max_sth_age: timedelta | None = None,
    stall_warn: timedelta | None = None,
    fetch: Fetcher | None = None,
    now: datetime | None = None,
) -> WitnessResult:
    """Run one witness cycle. Raises :class:`WitnessFork` or :class:`WitnessError`.

    Writes nothing unless every check passed. With an empty keyset or a 404 for the STH the
    log is "not live yet": the result has status ``not-live`` and nothing is written. That soft
    case applies **only before anything was witnessed**: once ``latest`` exists, an empty
    keyset or a 404 is a failure (the log or its keys must not silently disappear).

    ``require_state``: the log has been bootstrapped, so a missing ``latest`` is a failure
    (a missing branch or a wiped directory must not reset the baseline). ``max_sth_age``:
    fail (fork) if the served STH is older than this. ``stall_warn``: add a warning when the
    tree size has not grown for this long. Both are off when None ([TBD] values).

    ``status_id_base`` is the public origin the status list credentials carry in their ``id``
    (default: ``base_url``); list ``n`` must have id ``<status_id_base>/credentials/status/<n>``.
    """
    base = _check_base_url(base_url)
    path = _check_log_path(log_path)
    ids = sorted(set(status_lists))
    id_base = _check_base_url(status_id_base) if status_id_base else base
    if len(ids) > MAX_STATUS_LISTS or any(i < 0 for i in ids):
        raise WitnessError(f"status list ids must be non-negative, at most {MAX_STATUS_LISTS}")
    witnessed_before = (state_dir / LATEST).exists()
    if require_state and not witnessed_before:
        raise WitnessFork(
            f"{state_dir / LATEST} is missing but the witness is bootstrapped (--require-state): "
            "the state branch or directory was lost or reset; refusing to start a new baseline"
        )
    if not keyset:
        if witnessed_before:
            raise WitnessFork(
                f"the pinned keyset is empty but {state_dir / LATEST} exists: the log was "
                "witnessed before, refusing to treat it as not live"
            )
        return WitnessResult("not-live", detail="the pinned keyset is empty")
    get = fetch or default_fetch
    when = now or utcnow()

    try:
        raw = get(f"{base}/{path}/sth", MAX_STH_BYTES)
    except LogNotLive as exc:
        if witnessed_before:
            raise WitnessFork(
                f"the STH endpoint answered 404 but the log was witnessed before: {exc}"
            ) from None
        return WitnessResult("not-live", detail=str(exc))
    doc = _json_object(raw, MAX_STH_BYTES, "signed tree head")
    try:
        sth = verify_sth(doc, keyset=keyset)
    except (LogError, TrustError) as exc:
        raise WitnessFork(f"signed tree head does not verify (purpose sth): {exc}") from None

    if max_sth_age is not None and when - sth.timestamp > max_sth_age:
        raise WitnessFork(
            f"signed tree head is stale: {sth.timestamp.isoformat()} is older than {max_sth_age}"
        )
    last = load_last(state_dir, keyset)
    if last is not None:
        _check_extends(last[0], sth, base, path, get)
    warnings = _stall_warnings(state_dir, sth, stall_warn)

    lists = [_witness_status_list(i, base, id_base, keyset, get, when) for i in ids]
    record = {"format": WITNESS_FORMAT, "sth": doc, "status_lists": lists}
    data = _dump(record)

    name = record_name(sth)
    target = state_dir / name
    unchanged = (
        last is not None
        and (state_dir / LATEST).read_text(encoding="ascii").strip() == name
        and target.is_file()
        and target.read_bytes() == data
    )
    if unchanged:
        return WitnessResult("unchanged", sth.tree_size, target, "nothing new to witness", warnings)
    state_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(target, data)
    _atomic_write(state_dir / LATEST, (name + "\n").encode("ascii"))
    return WitnessResult(
        "witnessed", sth.tree_size, target, f"witnessed tree size {sth.tree_size}", warnings
    )


def clean(text: str) -> str:
    """Printable ASCII only, escaped for GitHub workflow commands (no ``::`` injection).

    Messages may quote server-supplied strings. Non-printable and non-ASCII characters are
    backslash-escaped (so no CR, LF or ESC survives) and ``%`` becomes ``%25``.
    """
    out = "".join(
        c if 32 <= ord(c) < 127 else c.encode("unicode_escape").decode("ascii") for c in text
    )
    return out.replace("%", "%25")[:2000]


def _hours(value: float | None, per: int = 1) -> timedelta | None:
    return None if value is None else timedelta(hours=value * per)


def run(args: Any) -> int:
    """``pg trust witness``: exit 0 ok or not live, 2 fork/verification failure, 1 other."""
    from provingground.trust import pinned_keys

    try:
        result = witness(
            args.base_url,
            args.state_dir,
            pinned_keys(),
            status_lists=args.status_list or DEFAULT_STATUS_LISTS,
            log_path=args.log_path,
            status_id_base=args.status_id_base,
            require_state=args.require_state,
            max_sth_age=_hours(args.max_sth_age_hours),
            stall_warn=_hours(args.stall_warn_days, 24),
        )
    except (WitnessFork, TrustError) as exc:
        print(f"::error title=STH witness::{clean(str(exc))}")
        print(f"witness: FAILED: {clean(str(exc))}")
        print("witness: nothing was written; do not commit.")
        return EXIT_FORK
    except WitnessError as exc:
        print(f"::error title=STH witness::{clean(str(exc))}")
        print(f"witness: ERROR: {clean(str(exc))}")
        return EXIT_ERROR
    except Exception as exc:  # last resort: never a traceback with server text
        print(f"::error title=STH witness::{clean(repr(exc))}")
        print(f"witness: ERROR: {clean(repr(exc))}")
        return EXIT_ERROR
    for warning in result.warnings:
        print(f"::warning title=STH witness::{clean(warning)}")
    if result.status == "not-live":
        print(f"::notice title=STH witness::log not live yet ({clean(result.detail)})")
        print(f"witness: log not live yet ({clean(result.detail)}); nothing written")
        return EXIT_OK
    print(f"witness: {result.status}: {clean(result.detail)} ({clean(str(result.path))})")
    return EXIT_OK

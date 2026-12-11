"""Minimal JSON-over-HTTP helper (stdlib only) with a timeout and a response size cap."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from provingground import __version__
from provingground._json import loads_bounded

DEFAULT_MAX_BYTES = 1_000_000
# GET requests name the client: the hosted service's edge refuses urllib's default
# "Python-urllib/x.y" User-Agent with HTTP 403, which the witness would report as an error
# instead of the 404 "log not live yet".
USER_AGENT = f"axtrue-proving-ground/{__version__}"


LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class HTTPCallError(RuntimeError):
    """The remote call failed, timed out, or returned an oversized/invalid body."""


class HTTPStatusError(HTTPCallError):
    """The server answered with an HTTP error status (``code``)."""

    def __init__(self, code: int, url: str) -> None:
        super().__init__(f"HTTP {code} from {url}")
        self.code = code


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: following one could forward credentials cross-origin or
    downgrade https to http."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> None:
        raise HTTPCallError(f"refusing HTTP {code} redirect")


_OPENER = urllib.request.build_opener(_NoRedirect)


def check_url(url: str, *, authenticated: bool) -> None:
    """Allow http(s) only; credentials only over https, or plain http to a loopback host."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise HTTPCallError("only http(s) URLs are allowed")
    if authenticated and parts.scheme == "http" and parts.hostname not in LOOPBACK_HOSTS:
        raise HTTPCallError("refusing to send credentials over plain http to a non-loopback host")


def post_json(
    url: str,
    payload: Any,
    *,
    timeout: float,
    max_bytes: int = DEFAULT_MAX_BYTES,
    headers: Mapping[str, str] | None = None,
) -> Any:
    headers = dict(headers or {})
    check_url(url, authenticated=any(k.lower() == "authorization" for k in headers))
    body = json.dumps(payload).encode("utf-8")
    if len(body) > max_bytes:
        raise HTTPCallError(f"request body exceeds {max_bytes} bytes")
    req = urllib.request.Request(  # noqa: S310 - scheme checked above
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            **(headers or {}),
        },
    )
    try:
        with _OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes + 1)
    except HTTPCallError:
        raise
    except urllib.error.HTTPError as exc:
        # Never echo request headers (they may carry credentials).
        raise HTTPCallError(f"HTTP {exc.code} from {url}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPCallError(f"request to {url} failed: {type(exc).__name__}") from None
    if len(raw) > max_bytes:
        raise HTTPCallError(f"response exceeds {max_bytes} bytes")
    try:
        return loads_bounded(raw)
    except ValueError as exc:
        raise HTTPCallError(f"response is not valid JSON ({exc})") from None


def _set_read_timeout(resp: Any, seconds: float) -> None:
    """Best effort: bound the next socket read of ``resp`` to ``seconds``."""
    sock = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
    if sock is not None:
        sock.settimeout(max(seconds, 0.001))


def _fetch(url: str, timeout: float, max_bytes: int, deadline: float) -> bytes:
    req = urllib.request.Request(  # noqa: S310 - scheme checked by caller
        url, method="GET", headers={"User-Agent": USER_AGENT}
    )
    chunks: list[bytes] = []
    total = 0
    with _OPENER.open(req, timeout=min(timeout, deadline - time.monotonic())) as resp:
        while total <= max_bytes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HTTPCallError(f"request to {url} exceeded {timeout} s")
            _set_read_timeout(resp, min(timeout, remaining))
            chunk = resp.read1(min(65536, max_bytes + 1 - total))  # one recv at most
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    return b"".join(chunks)


def get_bytes(url: str, *, timeout: float, max_bytes: int, https_only: bool = True) -> bytes:
    """GET ``url`` and return at most ``max_bytes`` bytes; no redirects, no credentials.

    ``timeout`` is an overall deadline covering connect, headers and body: the request runs
    in a worker thread and the caller stops waiting at the deadline, so a server that drips
    bytes (in the headers or the body) cannot hold the verifier. Inside the worker each
    socket read is also bounded by the remaining time, so the worker ends soon after.

    Used only behind explicit opt-in flags (``--resolve-did``, ``--fetch-status``): the trust
    verifiers never touch the network by default.
    """
    parts = urllib.parse.urlsplit(url)
    if https_only and parts.scheme != "https":
        raise HTTPCallError("only https URLs are fetched")
    check_url(url, authenticated=False)
    deadline = time.monotonic() + timeout
    outcome: list[bytes | BaseException] = []

    def work() -> None:
        try:
            outcome.append(_fetch(url, timeout, max_bytes, deadline))
        except BaseException as exc:  # handed to the caller below
            outcome.append(exc)

    worker = threading.Thread(target=work, name="pg-http-get", daemon=True)
    worker.start()
    worker.join(max(deadline - time.monotonic(), 0))
    if not outcome:
        raise HTTPCallError(f"request to {url} exceeded {timeout} s")
    result = outcome[0]
    if isinstance(result, HTTPCallError):
        raise result
    if isinstance(result, urllib.error.HTTPError):
        raise HTTPStatusError(result.code, url) from None
    if isinstance(result, urllib.error.URLError | TimeoutError | OSError):
        raise HTTPCallError(f"request to {url} failed: {type(result).__name__}") from None
    if isinstance(result, BaseException):  # pragma: no cover - unexpected worker error
        raise result
    if len(result) > max_bytes:
        raise HTTPCallError(f"response exceeds {max_bytes} bytes")
    return result

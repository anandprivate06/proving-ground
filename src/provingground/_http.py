"""Minimal JSON-over-HTTP helper (stdlib only) with a timeout and a response size cap."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

from provingground._json import loads_bounded

DEFAULT_MAX_BYTES = 1_000_000


LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class HTTPCallError(RuntimeError):
    """The remote call failed, timed out, or returned an oversized/invalid body."""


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


def get_bytes(url: str, *, timeout: float, max_bytes: int, https_only: bool = True) -> bytes:
    """GET ``url`` and return at most ``max_bytes`` bytes; no redirects, no credentials.

    Used only behind explicit opt-in flags (``--resolve-did``, ``--fetch-status``): the trust
    verifiers never touch the network by default.
    """
    parts = urllib.parse.urlsplit(url)
    if https_only and parts.scheme != "https":
        raise HTTPCallError("only https URLs are fetched")
    check_url(url, authenticated=False)
    req = urllib.request.Request(url, method="GET")  # noqa: S310 - scheme checked above
    deadline = time.monotonic() + timeout
    chunks: list[bytes] = []
    total = 0
    try:
        # ``timeout`` bounds each socket operation; the deadline bounds the whole download,
        # so a server that drips one byte at a time cannot hold the verifier.
        with _OPENER.open(req, timeout=timeout) as resp:
            while total <= max_bytes:
                if time.monotonic() > deadline:
                    raise HTTPCallError(f"request to {url} exceeded {timeout} s")
                chunk = resp.read(min(65536, max_bytes + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
        raw = b"".join(chunks)
    except HTTPCallError:
        raise
    except urllib.error.HTTPError as exc:
        raise HTTPCallError(f"HTTP {exc.code} from {url}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPCallError(f"request to {url} failed: {type(exc).__name__}") from None
    if len(raw) > max_bytes:
        raise HTTPCallError(f"response exceeds {max_bytes} bytes")
    return raw

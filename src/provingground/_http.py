"""Minimal JSON-over-HTTP helper (stdlib only) with a timeout and a response size cap."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

DEFAULT_MAX_BYTES = 1_000_000


class HTTPCallError(RuntimeError):
    """The remote call failed, timed out, or returned an oversized/invalid body."""


def post_json(
    url: str,
    payload: Any,
    *,
    timeout: float,
    max_bytes: int = DEFAULT_MAX_BYTES,
    headers: Mapping[str, str] | None = None,
) -> Any:
    if not url.startswith(("http://", "https://")):
        raise HTTPCallError("only http(s) URLs are allowed")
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
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310
            raw = resp.read(max_bytes + 1)
    except urllib.error.HTTPError as exc:
        # Never echo request headers (they may carry credentials).
        raise HTTPCallError(f"HTTP {exc.code} from {url}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise HTTPCallError(f"request to {url} failed: {type(exc).__name__}") from None
    if len(raw) > max_bytes:
        raise HTTPCallError(f"response exceeds {max_bytes} bytes")
    try:
        return json.loads(raw)
    except ValueError:
        raise HTTPCallError("response is not valid JSON") from None

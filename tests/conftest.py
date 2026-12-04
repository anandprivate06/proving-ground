from __future__ import annotations

import json
import sys
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"

Handler = Callable[[dict[str, Any], dict[str, str]], Any]


@pytest.fixture
def json_server() -> Iterator[Callable[[Handler], str]]:
    """Start a local JSON server; returns base URL. The handler gets (body, headers)."""
    servers: list[ThreadingHTTPServer] = []

    def start(handler: Handler) -> str:
        class H(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                out = handler(body, dict(self.headers))
                raw = out if isinstance(out, bytes) else json.dumps(out).encode()
                code = 200
                if isinstance(out, dict) and "__status__" in out:
                    code = out["__status__"]
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args: Any) -> None:
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}"

    yield start
    for s in servers:
        s.shutdown()


@pytest.fixture(autouse=True)
def _hardware_latch_is_per_test(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The hardware latch is process-wide by design; each test gets a fresh one (and the real
    one is put back afterwards). Production code has no way to clear it."""
    from provingground.adapters.hardware_bridge import _LATCH_ATTR, HardwareLatch

    monkeypatch.setattr(sys, _LATCH_ATTR, HardwareLatch(), raising=False)
    yield


def rearm() -> None:
    """Test helper: swap in a fresh latch mid-test (the fixture restores the original)."""
    from provingground.adapters.hardware_bridge import _LATCH_ATTR, HardwareLatch

    setattr(sys, _LATCH_ATTR, HardwareLatch())

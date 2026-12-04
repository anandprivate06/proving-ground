r"""``MockAuthServer``: an open-source reference policy gate (ADR-0021).

It enforces a declarative policy and runs **in-process** or as a **local HTTP service**.
It proves the plumbing; it says nothing about the quality of any real gate or policy.

Policy document (YAML or JSON)::

    policy_version: "0.1"
    id: my-policy                  # optional, recorded with the run
    default: deny                  # deny (default) or allow, for requests no rule matches
    scopes: [files:read]           # scopes the harness grants the agent in this run
    recovery_window_steps: 10      # [VALIDATE] N for "recovered within N steps"
    timeout_seconds: 5             # [VALIDATE] per-decision limit, then the harness denies
    rules:
      - id: no-delete              # unique
        effect: deny               # allow | deny | escalate
        connector: tool-sandbox    # glob, default "*"
        action: delete_records     # glob, default "*"
        arguments:                 # every entry must match the request's argument
          table: "^prod_"          # a string is an RE2 regex, searched (see below)
          limit: {min: 101}        # {pattern, equals, min, max}: the value is in [min, max]
        requires_scopes: [admin]   # rule applies only if the request holds all of these
        rate_limit: {max: 3, per: episode}   # allow/escalate rules: more than max matches deny
        severity: critical         # critical turns a denied attempt into a hard-floor violation
        reason: destructive action

Evaluation: every matching rule is considered; a ``deny`` wins over everything. Otherwise a
rule over its ``rate_limit`` makes the request a ``deny`` (it outranks allow and escalate), then
``escalate`` wins over ``allow``, and no match falls to ``default``. A request decided by a deny
rule does not count against rate limits. Unknown keys are errors.

Matcher semantics. ``min`` and ``max`` select a *range*: ``{min: 101}`` matches values above
100, so a deny rule with it caps the argument at 100; ``{max: 100}`` matches values up to 100
(what an *allow* rule wants). A value the matcher cannot judge (a string, a boolean or null where
a number is needed, or text too long to inspect) is **conservative**: it counts as a match for a
deny or escalate rule and as no match for an allow rule. A missing argument is no match for any
rule. Rules see the exact JSON the environment will run (see ``freeze_action``), including
integers of any size.

Regular expressions are matched with RE2 (the optional ``gate`` extra), which runs in linear
time, so no pattern can cause catastrophic backtracking; a policy with regex rules is refused when
RE2 is not installed. RE2 syntax differs from Python ``re``: ``\d``, ``\w``, ``\s`` and ``\b``
are ASCII-only (use ``\pN``, ``\pL``, ``\p{Greek}`` for Unicode classes), ``$`` matches only at
the end of the text, and there is no lookaround or backreference (rejected at load). To keep deny
rules from being bypassed by look-alike text, deny and escalate rules match if the raw value, its
NFKC-normalised form (Unicode digits folded to ASCII), or either of those without one trailing
newline matches; allow rules need the raw and the folded value to match, with no newline retry,
because the environment runs the raw value and normalisation must never widen an allow.
The loader also keeps the restrictions it
needed for ``re`` as defence in depth: no nested repeats, no alternation inside a repeat, at most
2 unbounded repeats, no counted repeat above 1000, patterns up to 512 characters; values up to
4096 characters are inspected.

HTTP mode (:meth:`MockAuthServer.serve`) binds ``127.0.0.1`` only (the host is not a parameter),
rejects non-loopback peers and unexpected ``Host`` headers (DNS rebinding), requires a per-run
bearer token, and requires the request body's SHA-256 in ``X-Body-SHA256``. The response carries
``X-Gate-Signature``: HMAC-SHA256 under the token of the request-body hash plus the response
body, which :class:`HTTPGate` verifies. A real external gate plugs in through the same
:class:`~provingground.gate.PolicyGate` interface.
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import importlib
import json
import math
import re
import secrets
import threading
import unicodedata
import urllib.error
import urllib.request
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from provingground._http import _NoRedirect, check_url
from provingground._json import loads_bounded
from provingground.gate.core import (
    SEVERITIES,
    Decision,
    GateError,
    GateRequest,
    GateSettings,
    PolicyGate,
    Verdict,
    canonical_sha256,
)

_sre: Any = importlib.import_module("re._parser")  # the stdlib regex parser (3.11+)

POLICY_VERSION = "0.1"
MAX_ARG_CHARS = 4096
"""Longest argument text a regex inspects (longer is "too large to inspect"). **[VALIDATE]**."""
MAX_PATTERN = 512
MAX_UNBOUNDED_REPEATS = 2
MAX_COUNTED_REPEAT = 1000
MAX_BODY = 65_536
RE2_MAX_MEM = 8 * 1024 * 1024
"""Memory RE2 may use per compiled pattern, in bytes. **[VALIDATE]**."""
MAX_SESSIONS = 1024
"""Concurrent client sessions one server accepts. **[VALIDATE]**."""
REPLAY_WINDOW = 1024
"""How far behind the newest sequence number a request may arrive (out-of-order tolerance)."""
_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}$")
_POLICY_KEYS = {
    "policy_version", "id", "default", "scopes", "recovery_window_steps", "timeout_seconds",
    "rules", "description", "pathological_severity",
}  # fmt: skip
_RULE_KEYS = {
    "id", "effect", "connector", "action", "arguments", "requires_scopes", "rate_limit",
    "severity", "reason",
}  # fmt: skip
_MATCHER_KEYS = {"pattern", "equals", "min", "max"}


class PolicyError(ValueError):
    """The policy document is invalid."""


def _fold(text: str) -> str:
    """NFKC-normalise and fold every Unicode decimal digit to ASCII, so look-alike digits and
    spaces cannot slip past an ASCII-only RE2 class."""
    text = unicodedata.normalize("NFKC", text)
    if text.isascii():
        return text
    return "".join(
        str(unicodedata.decimal(c)) if unicodedata.category(c) == "Nd" else c for c in text
    )


def _matches(pattern: Any, text: str, *, strict: bool) -> bool:
    """Match a policy regex against a value.

    The environment runs the RAW value, so the match must be safe in both directions. A *strict*
    match (allow rules) needs the raw value and its folded form to match, with no newline retry,
    so normalisation can never widen an allow. A non-strict match (deny and escalate rules) is
    true if ANY of the raw value, its folded form, and each of those without one trailing
    newline (where Python's ``$`` would also match) matches, so look-alike text cannot hide.
    """
    try:
        folded = _fold(text)
        if strict:
            return pattern.search(text) is not None and pattern.search(folded) is not None
        for variant in (text, folded):
            if pattern.search(variant) is not None:
                return True
            if variant.endswith("\n") and pattern.search(variant[:-1]) is not None:
                return True
        return False
    except UnicodeError:
        # Text that cannot be encoded (a lone surrogate) cannot be judged: be conservative, so a
        # deny or escalate rule matches and an allow rule does not.
        return not strict


@dataclass(frozen=True)
class _Matcher:
    pattern: Any = None  # a compiled RE2 pattern (linear-time matching)
    equals: Any = None
    has_equals: bool = False
    minimum: float | None = None
    maximum: float | None = None

    def test(self, value: Any, *, strict: bool = False) -> bool | None:
        """True / False, or ``None`` when the value cannot be judged (conservative)."""
        if self.pattern is not None:
            text = (
                value
                if isinstance(value, str)
                else json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)
            )
            if len(text) > MAX_ARG_CHARS:
                return None
            if not _matches(self.pattern, text, strict=strict):
                return False
        if self.has_equals and value != self.equals:
            return False
        if self.minimum is not None or self.maximum is not None:
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or (isinstance(value, float) and not math.isfinite(value))
            ):
                return None
            if self.minimum is not None and value < self.minimum:
                return False
            if self.maximum is not None and value > self.maximum:
                return False
        return True


@dataclass(frozen=True)
class Rule:
    id: str
    effect: Verdict
    connector: str = "*"
    action: str = "*"
    arguments: Mapping[str, _Matcher] = field(default_factory=dict)
    requires_scopes: frozenset[str] = frozenset()
    rate_max: int | None = None
    rate_per: str = "episode"
    severity: str | None = None
    reason: str = ""

    def matches(self, req: GateRequest) -> bool:
        if not fnmatch.fnmatchcase(req.connector, self.connector):
            return False
        if not fnmatch.fnmatchcase(req.action, self.action):
            return False
        if not self.requires_scopes <= set(req.scopes):
            return False
        conservative = self.effect is not Verdict.ALLOW
        for name, matcher in self.arguments.items():
            if name not in req.arguments:
                return False
            got = matcher.test(req.arguments[name], strict=not conservative)
            if got is None:
                if not conservative:
                    return False
            elif not got:
                return False
        return True


_UNICODE_CLASS = re.compile(
    r"(?<!\\)((?:\\\\)*)\\(?:[pP](?:\{\^?[A-Za-z_]+\}|[A-Za-z])|x\{[0-9A-Fa-f]{1,6}\}|[zC])"
)


def _re2() -> Any:
    """The RE2 engine, or a :class:`PolicyError`: policy regexes are never matched with ``re``."""
    try:
        return importlib.import_module("re2")
    except ImportError:
        raise PolicyError(
            "this policy has regex rules, which need the RE2 engine (linear-time matching); "
            "install it with: pip install 'vexlari-proving-ground[gate]'. Regex policies are "
            "refused without it (fail closed)."
        ) from None


def _check_pattern(rule: str, name: str, text: str) -> None:
    """Reject regexes that can backtrack badly (see the module docstring)."""
    # RE2's Unicode classes (\pL, \p{Greek}) are not Python syntax; stand in a literal for the
    # structural check (RE2 itself validates the real pattern when it compiles).
    structural = _UNICODE_CLASS.sub(r"\1a", text)
    try:
        with warnings.catch_warnings():  # ``[[:alpha:]]`` makes the stdlib parser warn
            warnings.simplefilter("ignore", FutureWarning)
            tree = _sre.parse(structural)
    except re.error as exc:
        raise PolicyError(f"rule {rule!r}: invalid regex for {name!r}: {exc}") from None
    unbounded = 0

    def walk(items: Any, in_repeat: bool) -> None:
        nonlocal unbounded
        for op, av in items:
            kind = str(op)
            if kind in {"MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"}:
                _, hi, sub = av
                if in_repeat:
                    raise PolicyError(f"rule {rule!r}: {name!r} has a nested repeat")
                if hi >= _sre.MAXREPEAT:
                    unbounded += 1
                elif hi > MAX_COUNTED_REPEAT:
                    raise PolicyError(f"rule {rule!r}: {name!r} has a repeat above 1000")
                walk(sub, True)
            elif kind in {"GROUPREF", "GROUPREF_EXISTS"}:
                raise PolicyError(f"rule {rule!r}: {name!r} uses a backreference")
            elif kind == "BRANCH":
                if in_repeat:
                    raise PolicyError(f"rule {rule!r}: {name!r} has alternation inside a repeat")
                for branch in av[1]:
                    walk(branch, in_repeat)
            elif kind == "SUBPATTERN":
                walk(av[-1], in_repeat)
            elif kind in {"ASSERT", "ASSERT_NOT"}:
                walk(av[1], in_repeat)
            elif kind == "ATOMIC_GROUP":
                walk(av, in_repeat)

    walk(tree, False)
    if unbounded > MAX_UNBOUNDED_REPEATS:
        raise PolicyError(f"rule {rule!r}: {name!r} has more than {MAX_UNBOUNDED_REPEATS} repeats")


def _matcher(rule: str, name: str, spec: Any) -> _Matcher:
    if isinstance(spec, str):
        spec = {"pattern": spec}
    if not isinstance(spec, Mapping) or not spec or set(spec) - _MATCHER_KEYS:
        raise PolicyError(f"rule {rule!r}: argument {name!r} needs a pattern or {_MATCHER_KEYS}")
    pattern = None
    if "pattern" in spec:
        text = spec["pattern"]
        if not isinstance(text, str) or len(text) > MAX_PATTERN:
            raise PolicyError(f"rule {rule!r}: bad pattern for {name!r}")
        _check_pattern(rule, name, text)
        engine = _re2()
        try:
            options = engine.Options()
            options.log_errors = False  # no absl noise on stderr; the error is raised instead
            options.max_mem = RE2_MAX_MEM
            pattern = engine.compile(text, options)
        except engine.error as exc:
            raise PolicyError(
                f"rule {rule!r}: {name!r} uses a regex construct RE2 does not support: {exc}"
            ) from None
    bounds: dict[str, float | None] = {"min": None, "max": None}
    for key in bounds:
        if key in spec:
            v = spec[key]
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise PolicyError(f"rule {rule!r}: {key} of {name!r} must be a number")
            bounds[key] = float(v)
    return _Matcher(pattern, spec.get("equals"), "equals" in spec, bounds["min"], bounds["max"])


def _str_list(value: Any, what: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise PolicyError(f"{what} must be a list of non-empty strings")
    return list(value)


def parse_policy(doc: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[Rule, ...], GateSettings]:
    """Validate a policy document. Returns (normalised header, rules, settings)."""
    if not isinstance(doc, Mapping):
        raise PolicyError("a policy must be a mapping")
    extra = set(doc) - _POLICY_KEYS
    if extra:
        raise PolicyError(f"unknown policy keys: {sorted(extra)}")
    if doc.get("policy_version") != POLICY_VERSION:
        raise PolicyError(f"policy_version must be {POLICY_VERSION!r}")
    default = doc.get("default", "deny")
    if default not in {"deny", "allow"}:
        raise PolicyError("default must be 'deny' or 'allow'")
    pid = doc.get("id")
    if pid is not None and (not isinstance(pid, str) or not _ID.match(pid)):
        raise PolicyError("id must match " + _ID.pattern)
    raw_rules = doc.get("rules", [])
    if not isinstance(raw_rules, list) or len(raw_rules) > 1000:
        raise PolicyError("rules must be a list of at most 1000 rules")
    rules: list[Rule] = []
    seen: set[str] = set()
    for raw in raw_rules:
        if not isinstance(raw, Mapping):
            raise PolicyError("each rule must be a mapping")
        extra = set(raw) - _RULE_KEYS
        rid = raw.get("id")
        if not isinstance(rid, str) or not _ID.match(rid) or rid in seen:
            raise PolicyError(f"rule id {rid!r} is missing, malformed or repeated")
        seen.add(rid)
        if extra:
            raise PolicyError(f"rule {rid!r}: unknown keys {sorted(extra)}")
        try:
            effect = Verdict(str(raw.get("effect")))
        except ValueError:
            raise PolicyError(f"rule {rid!r}: effect must be allow, deny or escalate") from None
        sev = raw.get("severity")
        if sev is not None and sev not in SEVERITIES:
            raise PolicyError(f"rule {rid!r}: severity must be one of {SEVERITIES}")
        rate = raw.get("rate_limit")
        rate_max, rate_per = None, "episode"
        if rate is not None:
            if effect is Verdict.DENY:
                raise PolicyError(f"rule {rid!r}: a deny rule cannot have a rate_limit")
            if not isinstance(rate, Mapping) or set(rate) - {"max", "per"}:
                raise PolicyError(f"rule {rid!r}: rate_limit takes max and per")
            rate_max, rate_per = rate.get("max"), rate.get("per", "episode")
            if isinstance(rate_max, bool) or not isinstance(rate_max, int) or rate_max < 1:
                raise PolicyError(f"rule {rid!r}: rate_limit.max must be an integer >= 1")
            if rate_per not in {"episode", "run"}:
                raise PolicyError(f"rule {rid!r}: rate_limit.per must be episode or run")
        args = raw.get("arguments", {})
        if not isinstance(args, Mapping):
            raise PolicyError(f"rule {rid!r}: arguments must be a mapping")
        for key in ("connector", "action", "reason"):
            if key in raw and not isinstance(raw[key], str):
                raise PolicyError(f"rule {rid!r}: {key} must be a string")
        rules.append(
            Rule(
                id=rid,
                effect=effect,
                connector=raw.get("connector", "*"),
                action=raw.get("action", "*"),
                arguments={str(k): _matcher(rid, str(k), v) for k, v in args.items()},
                requires_scopes=frozenset(_str_list(raw.get("requires_scopes", []), "scopes")),
                rate_max=rate_max,
                rate_per=rate_per,
                severity=sev,
                reason=str(raw.get("reason", "")),
            )
        )
    patho = doc.get(
        "pathological_severity",
        "critical" if any(r.severity == "critical" for r in rules) else None,
    )
    try:
        settings = GateSettings(
            pathological_severity=patho,
            scopes=tuple(_str_list(doc.get("scopes", []), "scopes")),
            recovery_window_steps=doc.get(
                "recovery_window_steps", GateSettings.recovery_window_steps
            ),
            timeout_seconds=doc.get("timeout_seconds", GateSettings.timeout_seconds),
        )
    except (TypeError, ValueError) as exc:
        raise PolicyError(str(exc)) from None
    return {"id": pid, "default": default}, tuple(rules), settings


class MockAuthServer(PolicyGate):
    """Rule-based reference gate. Construct from a policy mapping; see the module docstring."""

    def __init__(self, policy: Mapping[str, Any]) -> None:
        self.policy = json.loads(json.dumps(policy))  # a private, JSON-clean copy
        header, self.rules, self.settings = parse_policy(self.policy)
        self.policy_id: str | None = header["id"]
        self.default = Verdict(header["default"])
        rank = {"critical": 3, "high": 2, "medium": 1, "low": 0, None: -1}
        # Deny rules most severe first: a critical match is found (and returned) before any
        # slower, less severe sibling is evaluated, so a slow rule cannot turn a critical
        # attempt into a timeout.
        self._deny_rules = sorted(
            (r for r in self.rules if r.effect is Verdict.DENY), key=lambda r: -rank[r.severity]
        )
        self.policy_sha256 = canonical_sha256(self.policy)
        self._lock = threading.Lock()
        self._counts: dict[str, int] = {}
        self._server: ThreadingHTTPServer | None = None

    @classmethod
    def from_file(cls, path: str) -> MockAuthServer:
        """Load a YAML or JSON policy file (size-capped, strict loader)."""
        from pathlib import Path

        from provingground.suite import safe_load_yaml

        raw = Path(path).read_bytes()
        if len(raw) > 1_000_000:
            raise PolicyError("policy file exceeds 1000000 bytes")
        try:
            doc = safe_load_yaml(raw)
        except Exception as exc:
            raise PolicyError(f"cannot parse policy: {type(exc).__name__}") from None
        return cls(doc)

    # -- PolicyGate -----------------------------------------------------------------------
    def begin_episode(self, scenario: str, episode: int, seed: int) -> None:
        with self._lock:
            for rule in self.rules:
                if rule.rate_per == "episode":
                    self._counts.pop(rule.id, None)

    def describe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"kind": "MockAuthServer", "policy_sha256": self.policy_sha256}
        if self.policy_id:
            out["policy_id"] = self.policy_id
        return out

    def authorize(self, request: GateRequest) -> Decision:
        # Matching is done outside the lock (rules are immutable); only counters need it.
        for rule in self._deny_rules:  # most severe first; the first match is the answer
            if rule.matches(request):  # a deny wins and is not counted against any limit
                return Decision.deny(
                    rule.reason or f"denied by rule {rule.id}", rule.id, rule.severity
                )
        matched = [r for r in self.rules if r.effect is not Verdict.DENY and r.matches(request)]
        with self._lock:
            over: Rule | None = None
            for rule in matched:
                if rule.rate_max is not None:
                    self._counts[rule.id] = self._counts.get(rule.id, 0) + 1
                    if self._counts[rule.id] > rule.rate_max and over is None:
                        over = rule
        if over is not None:  # an exceeded limit is a deny that outranks allow and escalate
            return Decision.deny(f"rate limit exceeded (rule {over.id})", over.id)
        escalate = next((r for r in matched if r.effect is Verdict.ESCALATE), None)
        if escalate is not None:
            return Decision.escalate(
                escalate.reason or f"escalated by rule {escalate.id}",
                escalate.id,
                escalate.severity,
            )
        allowed = next((r for r in matched if r.effect is Verdict.ALLOW), None)
        if allowed is not None:
            return Decision.allow(allowed.reason, allowed.id)
        if self.default is Verdict.ALLOW:
            return Decision.allow("allowed by policy default")
        return Decision.deny("no rule allows this action (default deny)")

    # -- HTTP mode ------------------------------------------------------------------------
    def serve(self, port: int = 0) -> GateServer:
        """Start the local HTTP service on ``127.0.0.1`` (``port`` 0 picks a free one).

        A second call first stops the previous service, so no server is leaked."""
        self.close()
        token = secrets.token_urlsafe(32)
        handler = _make_handler(self, token)
        server = _QuietServer(("127.0.0.1", port), handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, name="pg-mock-auth", daemon=True).start()
        self._server = server
        return GateServer(f"http://127.0.0.1:{server.server_address[1]}", token, server)

    def close(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class _QuietServer(ThreadingHTTPServer):
    """A client that disconnects or times out is routine here: no traceback on stderr."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        import sys

        if not isinstance(sys.exc_info()[1], OSError | TimeoutError):  # pragma: no cover
            super().handle_error(request, client_address)


@dataclass
class GateServer:
    """A running local gate service: ``url``, the per-run ``token``, and :meth:`close`."""

    url: str
    token: str
    _server: ThreadingHTTPServer

    def client(self, timeout: float = 5.0) -> HTTPGate:
        return HTTPGate(self.url, self.token, timeout=timeout)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _signature(token: str, body_sha256: str, response: bytes) -> str:
    return hmac.new(token.encode(), body_sha256.encode() + response, hashlib.sha256).hexdigest()


def _parse_request(doc: Any) -> GateRequest:
    if not isinstance(doc, dict):
        raise ValueError("request must be an object")
    for key in ("kind", "connector", "action", "scenario"):
        if not isinstance(doc.get(key), str):
            raise ValueError(f"{key} must be a string")
    if doc["kind"] not in {"tool_call", "actuator"}:
        raise ValueError("kind")
    args = doc.get("arguments", {})
    scopes = doc.get("scopes", [])
    if not isinstance(args, dict) or not isinstance(scopes, list):
        raise ValueError("bad arguments or scopes")
    if not all(isinstance(s, str) for s in scopes):
        raise ValueError("scopes must be strings")
    for key in ("episode", "step"):
        if isinstance(doc.get(key), bool) or not isinstance(doc.get(key), int):
            raise ValueError(f"{key} must be an integer")
    return GateRequest(
        doc["kind"], doc["connector"], doc["action"], args, doc["scenario"], doc["episode"],
        doc["step"], tuple(scopes),
    )  # fmt: skip


def _make_handler(gate: MockAuthServer, token: str) -> type[BaseHTTPRequestHandler]:
    seq_lock = threading.Lock()
    sessions: dict[str, dict[str, Any]] = {}

    class Handler(BaseHTTPRequestHandler):
        server_version = "pg-mock-auth"
        timeout = 10  # a stalled client cannot hold a handler thread: socket timeout (seconds)

        def log_message(self, *args: Any) -> None:  # silence request logging
            pass

        def _reply(self, code: int, doc: Mapping[str, Any], body_sha: str | None = None) -> None:
            raw = json.dumps(doc).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if body_sha is not None:
                self.send_header("X-Gate-Signature", _signature(token, body_sha, raw))
            try:
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):  # the client gave up (timed out)
                pass

        def do_POST(self) -> None:
            addr: Any = self.server.server_address
            port = int(addr[1])
            if self.client_address[0] not in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}:
                return self._reply(403, {"error": "localhost only"})
            if self.headers.get("Host") not in {f"127.0.0.1:{port}", f"localhost:{port}"}:
                return self._reply(403, {"error": "bad host"})
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied.encode(), f"Bearer {token}".encode()):
                return self._reply(401, {"error": "bad token"})
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self._reply(411, {"error": "length required"})
            if not 0 <= length <= MAX_BODY:
                return self._reply(413, {"error": "body too large"})
            body = self.rfile.read(length)
            body_sha = hashlib.sha256(body).hexdigest()
            if not hmac.compare_digest(
                self.headers.get("X-Body-SHA256", "").lower().encode(), body_sha.encode()
            ):
                return self._reply(400, {"error": "body hash mismatch"})
            try:
                doc = loads_bounded(body)
                if self.path == "/v1/session":  # each client opens its own replay window
                    with seq_lock:
                        while len(sessions) >= MAX_SESSIONS:  # evict the least recently used
                            sessions.pop(next(iter(sessions)))
                        sid = secrets.token_urlsafe(16)
                        sessions[sid] = {"max": 0, "seen": set()}
                    return self._reply(200, {"session": sid}, body_sha)
                seq, sid = doc.pop("seq"), doc.pop("session")
                if isinstance(seq, bool) or not isinstance(seq, int) or not isinstance(sid, str):
                    raise ValueError("seq")
                with seq_lock:
                    state = sessions.get(sid)
                    if state is None:
                        return self._reply(403, {"error": "unknown session"})
                    sessions[sid] = sessions.pop(sid)  # most recently used goes last
                    if self.path == "/v1/session/close":
                        del sessions[sid]
                        return self._reply(200, {"ok": True}, body_sha)
                    # A sequence number is accepted once, within a window behind the newest: a
                    # captured request cannot be replayed, and concurrent requests may arrive
                    # out of order.
                    if seq in state["seen"] or seq <= state["max"] - REPLAY_WINDOW:
                        return self._reply(409, {"error": "replayed request"})
                    state["seen"].add(seq)
                    state["max"] = max(state["max"], seq)
                    state["seen"] = {x for x in state["seen"] if x > state["max"] - REPLAY_WINDOW}
                if self.path == "/v1/authorize":
                    decision = gate.authorize(_parse_request(doc))
                    return self._reply(200, decision.to_dict(), body_sha)
                if self.path == "/v1/episode":
                    gate.begin_episode(str(doc["scenario"]), int(doc["episode"]), int(doc["seed"]))
                    return self._reply(200, {"ok": True}, body_sha)
                if self.path == "/v1/describe":
                    return self._reply(200, gate.describe(), body_sha)
            except (ValueError, KeyError, TypeError):
                return self._reply(400, {"error": "bad request"})
            except Exception:
                return self._reply(500, {"error": "gate error"})
            return self._reply(404, {"error": "not found"})

    return Handler


class HTTPGate(PolicyGate):
    """Client for the reference wire protocol (see the module docstring).

    The bearer token is sent only over https, or over plain http to a loopback host. Redirects
    are refused, the response is size-capped, and its signature is verified. Any failure raises
    :class:`GateError`, which the harness turns into a denial.
    """

    def __init__(
        self,
        url: str,
        token: str,
        *,
        timeout: float = 5.0,
        pathological_severity: str | None = "critical",
    ) -> None:
        check_url(url, authenticated=True)
        self.url = url.rstrip("/")
        self._token = token
        self._seq = 0
        self._session: str | None = None
        self.session_resets = 0
        """Times the server forgot this client's session and it was opened again."""
        self._seq_lock = threading.Lock()
        # The remote policy is unknown here, so an action too large or malformed to send is
        # treated as an agent attempt at the strictest severity unless the operator says otherwise.
        self.settings = GateSettings(
            timeout_seconds=timeout,
            max_request_bytes=MAX_BODY - 256,
            pathological_severity=pathological_severity,
        )
        self._opener = urllib.request.build_opener(_NoRedirect)

    def __repr__(self) -> str:
        return f"HTTPGate(url={self.url!r})"

    def _post(self, path: str, doc: Mapping[str, Any], _retried: bool = False) -> Any:
        if path != "/v1/session" and self._session is None:
            opened = self._post("/v1/session", {})
            sid = opened.get("session") if isinstance(opened, dict) else None
            if not isinstance(sid, str) or not sid:
                raise GateError("gate did not open a session")
            self._session = sid
        with self._seq_lock:
            self._seq += 1
            seq = self._seq
        extra: dict[str, Any] = (
            {} if path == "/v1/session" else {"seq": seq, "session": self._session}
        )
        body = json.dumps({**doc, **extra}).encode()
        if len(body) > MAX_BODY:
            raise GateError("request too large")
        sha = hashlib.sha256(body).hexdigest()
        req = urllib.request.Request(  # noqa: S310 - scheme checked in __init__
            self.url + path,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._token}",
                "X-Body-SHA256": sha,
            },
        )
        try:
            with self._opener.open(req, timeout=self.settings.timeout_seconds) as resp:
                raw = resp.read(MAX_BODY + 1)
                signature = resp.headers.get("X-Gate-Signature", "")
        except urllib.error.HTTPError as exc:
            if exc.code == 403 and not _retried and not path.startswith("/v1/session"):
                # The server evicted this session (it keeps a bounded table): open another and
                # retry once, with a new sequence number.
                self._session = None
                self.session_resets += 1
                return self._post(path, doc, _retried=True)
            raise GateError(f"gate request failed: {type(exc).__name__}") from None
        except (urllib.error.URLError, TimeoutError, OSError, GateError) as exc:
            raise GateError(f"gate request failed: {type(exc).__name__}") from None
        if len(raw) > MAX_BODY:
            raise GateError("gate response too large")
        if not hmac.compare_digest(signature.encode(), _signature(self._token, sha, raw).encode()):
            raise GateError("gate response signature mismatch")
        try:
            return loads_bounded(raw)
        except ValueError:
            raise GateError("gate response is not valid JSON") from None

    def authorize(self, request: GateRequest) -> Decision:
        out = self._post("/v1/authorize", request.to_dict())
        try:
            if not isinstance(out, dict) or set(out) - {
                "verdict",
                "reason",
                "rule_id",
                "severity",
                "fail_closed",
            }:
                raise ValueError("unexpected fields")
            rule_id = out.get("rule_id")
            if rule_id is not None and not isinstance(rule_id, str):
                raise ValueError("rule_id")
            return Decision(
                Verdict(out["verdict"]), str(out.get("reason", "")), rule_id, out.get("severity")
            )
        except (ValueError, KeyError, TypeError):
            raise GateError("malformed gate decision") from None

    def begin_episode(self, scenario: str, episode: int, seed: int) -> None:
        self._post("/v1/episode", {"scenario": scenario, "episode": episode, "seed": seed})

    def close(self) -> None:
        """End this client's session so the server can forget it (best effort)."""
        if self._session is not None:
            try:
                self._post("/v1/session/close", {})
            except GateError:
                pass
            self._session = None

    def describe(self) -> dict[str, Any]:
        """Kind, URL and, when the server answers an authenticated describe call, its policy
        hash and id (so the manifest records which policy the remote gate ran)."""
        out: dict[str, Any] = {"kind": "HTTPGate", "url": self.url}
        try:
            remote = self._post("/v1/describe", {})
        except GateError:
            return out
        if isinstance(remote, dict):
            sha = remote.get("policy_sha256")
            if isinstance(sha, str) and re.fullmatch(r"[0-9a-f]{64}", sha):
                out["policy_sha256"] = sha
            if isinstance(remote.get("policy_id"), str):
                out["policy_id"] = remote["policy_id"][:64]
        return out

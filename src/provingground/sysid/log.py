"""Actuator log v0 (ADR-0023 section 1): per-joint command and measured response.

Logs come from customers and robots and are **untrusted**: the reader caps the file size
before reading, caps line length, sample count and joint count, parses JSON strictly (no
``NaN`` or ``Infinity``, no duplicate members, bounded nesting) and CSV with the ``csv`` module
and a field-size cap. Nothing is unpickled, evaluated or fetched. The caps are engineering
limits [VALIDATE].
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from provingground.trust._codec import strict_json

ACTUATOR_LOG_VERSION = "0.1.0"
MAX_LOG_BYTES = 64 * 2**20
"""Largest log file read (64 MiB) [VALIDATE]."""
MAX_LINE_BYTES = 4096
"""Longest JSON Lines line or CSV row [VALIDATE]."""
MAX_SAMPLES = 2_000_000
"""Most samples in one log, all joints together [VALIDATE]."""
MAX_JOINTS = 64
"""Most joints in one log [VALIDATE]."""

JOINT_ID = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
COMPONENT_ID = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
"""The embodiment manifest's component id pattern."""
UNITS = frozenset(
    {
        "rad",
        "deg",
        "m",
        "mm",
        "m/s",
        "rad/s",
        "deg/s",
        "m/s^2",
        "g",
        "N",
        "N*m",
        "V",
        "A",
        "degC",
        "Pa",
        "ratio",
        "count",
        "lsb",
    }
)
"""The embodiment manifest's fixed unit list (schema/embodiment.v0.schema.json)."""

CSV_HEADER = ("t_s", "joint", "command", "measured", "command_unit", "measured_unit")
_HEADER_KEYS = {"actuator_log_version", "joints"}
_JOINT_KEYS = {"id", "component", "command_unit", "measured_unit"}
_SAMPLE_KEYS = {"t_s", "joint", "command", "measured"}


class ActuatorLogError(ValueError):
    """The log is malformed or exceeds a limit."""


@dataclass(frozen=True)
class JointLog:
    """One joint's series, in log order (``t_s`` strictly increasing)."""

    id: str
    component: str | None
    command_unit: str
    measured_unit: str
    t_s: tuple[float, ...]
    command: tuple[float, ...]
    measured: tuple[float, ...]


@dataclass(frozen=True)
class ActuatorLog:
    format: str
    sha256: str
    bytes: int
    joints: Mapping[str, JointLog]

    @property
    def samples(self) -> int:
        return sum(len(j.t_s) for j in self.joints.values())


def _short(value: object) -> str:
    text = repr(value)
    return text if len(text) <= 40 else text[:37] + "..."


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ActuatorLogError(f"{what} must be a number, got {_short(value)}")
    try:
        out = float(value)
    except OverflowError:
        raise ActuatorLogError(f"{what} is too large") from None
    if not math.isfinite(out):
        raise ActuatorLogError(f"{what} must be finite")
    return out


def _unit(value: object, what: str) -> str:
    if not isinstance(value, str) or value not in UNITS:
        raise ActuatorLogError(f"{what} must be one of {sorted(UNITS)}, got {_short(value)}")
    return value


def _joint_id(value: object, what: str) -> str:
    if not isinstance(value, str) or not JOINT_ID.fullmatch(value):
        raise ActuatorLogError(f"{what} must match {JOINT_ID.pattern}, got {_short(value)}")
    return value


def _known_keys(obj: Mapping[str, Any], allowed: set[str], what: str) -> None:
    extra = sorted(k for k in obj if k not in allowed and not k.startswith("x-"))
    if extra:
        raise ActuatorLogError(f"{what}: unknown keys {extra[:5]} (only x- keys may be added)")


class _Builder:
    def __init__(self) -> None:
        self.meta: dict[str, tuple[str | None, str, str]] = {}
        self.series: dict[str, tuple[list[float], list[float], list[float]]] = {}
        self.count = 0

    def declare(self, joint: str, component: str | None, cmd_unit: str, meas_unit: str) -> None:
        if joint in self.meta:
            if self.meta[joint] != (component, cmd_unit, meas_unit):
                raise ActuatorLogError(f"joint {joint!r}: units or component change in the log")
            return
        if len(self.meta) >= MAX_JOINTS:
            raise ActuatorLogError(f"more than {MAX_JOINTS} joints")
        self.meta[joint] = (component, cmd_unit, meas_unit)
        self.series[joint] = ([], [], [])

    def add(self, where: str, joint: str, t: float, cmd: float, meas: float) -> None:
        if joint not in self.meta:
            raise ActuatorLogError(f"{where}: joint {joint!r} is not declared in the header")
        self.count += 1
        if self.count > MAX_SAMPLES:
            raise ActuatorLogError(f"more than {MAX_SAMPLES} samples")
        ts, us, ys = self.series[joint]
        if ts and t <= ts[-1]:
            raise ActuatorLogError(f"{where}: t_s of joint {joint!r} is not strictly increasing")
        ts.append(t)
        us.append(cmd)
        ys.append(meas)

    def build(self, fmt: str, raw: bytes) -> ActuatorLog:
        joints: dict[str, JointLog] = {}
        for jid in sorted(self.meta):
            component, cu, mu = self.meta[jid]
            ts, us, ys = self.series[jid]
            if not ts:
                raise ActuatorLogError(f"joint {jid!r} has no samples")
            joints[jid] = JointLog(jid, component, cu, mu, tuple(ts), tuple(us), tuple(ys))
        if not joints:
            raise ActuatorLogError("the log declares no joints")
        return ActuatorLog(fmt, hashlib.sha256(raw).hexdigest(), len(raw), joints)


def _lines(raw: bytes) -> list[str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise ActuatorLogError("the log is not UTF-8") from None
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for i, line in enumerate(lines, 1):
        if len(line.encode("utf-8")) > MAX_LINE_BYTES:
            raise ActuatorLogError(f"line {i} exceeds {MAX_LINE_BYTES} bytes")
    return [line.removesuffix("\r") for line in lines]


def _parse_jsonl(raw: bytes) -> ActuatorLog:
    lines = _lines(raw)
    if not lines:
        raise ActuatorLogError("empty log")
    b = _Builder()
    for i, line in enumerate(lines, 1):
        where = f"line {i}"
        if not line.strip():
            raise ActuatorLogError(f"{where} is blank")
        try:
            obj = strict_json(line, max_bytes=MAX_LINE_BYTES, what=where)
        except ValueError as exc:
            raise ActuatorLogError(str(exc)) from None
        if not isinstance(obj, dict):
            raise ActuatorLogError(f"{where} must be a JSON object")
        if i == 1:
            _known_keys(obj, _HEADER_KEYS, "header")
            if obj.get("actuator_log_version") != ACTUATOR_LOG_VERSION:
                raise ActuatorLogError(
                    f"header: actuator_log_version must be {ACTUATOR_LOG_VERSION!r}"
                )
            joints = obj.get("joints")
            if not isinstance(joints, list) or not joints:
                raise ActuatorLogError("header: joints must be a non-empty list")
            for n, j in enumerate(joints):
                if not isinstance(j, dict):
                    raise ActuatorLogError(f"header: joints[{n}] must be an object")
                _known_keys(j, _JOINT_KEYS, f"header: joints[{n}]")
                jid = _joint_id(j.get("id"), f"header: joints[{n}].id")
                if jid in b.meta:
                    raise ActuatorLogError(f"header: duplicate joint id {jid!r}")
                comp = j.get("component")
                if comp is not None and (
                    not isinstance(comp, str) or not COMPONENT_ID.fullmatch(comp)
                ):
                    raise ActuatorLogError(
                        f"header: joints[{n}].component must match {COMPONENT_ID.pattern}"
                    )
                b.declare(
                    jid,
                    comp,
                    _unit(j.get("command_unit"), f"header: joints[{n}].command_unit"),
                    _unit(j.get("measured_unit"), f"header: joints[{n}].measured_unit"),
                )
            continue
        _known_keys(obj, _SAMPLE_KEYS, where)
        missing = sorted(_SAMPLE_KEYS - set(obj))
        if missing:
            raise ActuatorLogError(f"{where}: missing {missing}")
        b.add(
            where,
            _joint_id(obj["joint"], f"{where}: joint"),
            _number(obj["t_s"], f"{where}: t_s"),
            _number(obj["command"], f"{where}: command"),
            _number(obj["measured"], f"{where}: measured"),
        )
    return b.build("jsonl", raw)


def _csv_number(text: str, what: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ActuatorLogError(f"{what} must be a number, got {_short(text)}") from None
    if not math.isfinite(value):
        raise ActuatorLogError(f"{what} must be finite")
    return value


def _parse_csv(raw: bytes) -> ActuatorLog:
    lines = _lines(raw)
    if not lines:
        raise ActuatorLogError("empty log")
    # csv.field_size_limit is process-wide: it is set for this parse and restored after it.
    old_limit = csv.field_size_limit()
    csv.field_size_limit(MAX_LINE_BYTES)
    try:
        rows = list(csv.reader(io.StringIO("\n".join(lines)), strict=True))
    except csv.Error as exc:
        raise ActuatorLogError(f"malformed CSV: {exc}") from None
    finally:
        csv.field_size_limit(old_limit)
    if not rows or tuple(rows[0]) != CSV_HEADER:
        raise ActuatorLogError(f"CSV header must be exactly {','.join(CSV_HEADER)}")
    b = _Builder()
    for i, row in enumerate(rows[1:], 2):
        where = f"row {i}"
        if len(row) != len(CSV_HEADER):
            raise ActuatorLogError(f"{where}: expected {len(CSV_HEADER)} fields")
        t, joint, cmd, meas, cu, mu = row
        jid = _joint_id(joint, f"{where}: joint")
        b.declare(
            jid, None, _unit(cu, f"{where}: command_unit"), _unit(mu, f"{where}: measured_unit")
        )
        b.add(
            where,
            jid,
            _csv_number(t, f"{where}: t_s"),
            _csv_number(cmd, f"{where}: command"),
            _csv_number(meas, f"{where}: measured"),
        )
    return b.build("csv", raw)


def parse_actuator_log(raw: bytes, fmt: str) -> ActuatorLog:
    """Parse an actuator log held in memory; ``fmt`` is ``jsonl`` or ``csv``."""
    if len(raw) > MAX_LOG_BYTES:
        raise ActuatorLogError(f"the log exceeds {MAX_LOG_BYTES} bytes")
    if fmt == "jsonl":
        return _parse_jsonl(raw)
    if fmt == "csv":
        return _parse_csv(raw)
    raise ActuatorLogError(f"unknown log format {fmt!r} (jsonl or csv)")


def log_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        return "jsonl"
    if suffix == ".csv":
        return "csv"
    raise ActuatorLogError(f"{path.name}: use a .jsonl, .ndjson or .csv file")


def read_actuator_log(path: str | Path, fmt: str | None = None) -> ActuatorLog:
    """Read a log file (size-capped before parsing); the format comes from the suffix."""
    p = Path(path)
    fmt = fmt or log_format(p)
    with p.open("rb") as fh:
        raw = fh.read(MAX_LOG_BYTES + 1)
    return parse_actuator_log(raw, fmt)

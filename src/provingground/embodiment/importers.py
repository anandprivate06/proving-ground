"""Build an embodiment manifest *skeleton* from URDF or MJCF (ADR-0016, ADR-0017).

The importer reads only what the file states. Anything it cannot map is written to the
manifest ``notes``, never guessed: URDF and MJCF carry no buses, power, compute or fault
modes, so those are left for the user to add. Every imported value is flagged ``[VALIDATE]``.

XML hardening, in layers. The input is size-capped, must be UTF-8, and any markup declaration
other than a comment or CDATA section (``<!DOCTYPE``, ``<!ENTITY``, ...) is rejected *before*
parsing, with a clear message. Parsing then goes through ``defusedxml`` (DTDs forbidden) as
defence in depth, which closes external entities (XXE) and entity expansion ("billion
laughs"). Element count is capped too. The caps are engineering limits **[VALIDATE]**.
"""

from __future__ import annotations

import math
import re
from typing import Any

from defusedxml import ElementTree as DET

from provingground.embodiment.manifest import validate_manifest

Element = Any  # a parsed element (defusedxml returns standard library elements)
MAX_XML_BYTES = 2 * 1024 * 1024
MAX_XML_ELEMENTS = 50_000
MAX_NOTES_CHARS = 7000
_DECL = re.compile(rb"<!(?!--|\[CDATA\[)")
_ENCODING = re.compile(rb"^\s*<\?xml[^>]*encoding\s*=\s*[\"']([^\"']+)[\"']", re.IGNORECASE)
_BAD_ID = re.compile(r"[^a-z0-9_.-]")


class ImportRejectedError(ValueError):
    """The source file is unsafe, too large, malformed or cannot be imported."""


def _parse_xml(raw: bytes | str, *, max_bytes: int = MAX_XML_BYTES) -> Element:
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(data) > max_bytes:
        raise ImportRejectedError(f"XML file exceeds {max_bytes} bytes")
    if data.startswith(b"\xef\xbb\xbf"):
        data = data[3:]
    if data.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in data:
        raise ImportRejectedError("only UTF-8 XML is accepted")
    enc = _ENCODING.match(data)
    if enc and enc.group(1).decode("ascii", "replace").lower() not in {"utf-8", "utf8"}:
        raise ImportRejectedError("only UTF-8 XML is accepted")
    if _DECL.search(data):
        raise ImportRejectedError(
            "XML markup declarations (DOCTYPE, ENTITY, ...) are not allowed: "
            "rejected to prevent XXE and entity expansion"
        )
    try:
        root = DET.fromstring(data, forbid_dtd=True)
    except DET.ParseError as exc:
        raise ImportRejectedError(f"malformed XML: {str(exc)[:200]}") from exc
    except ValueError as exc:  # defusedxml's DTD / entity / external reference errors
        raise ImportRejectedError(f"unsafe XML rejected: {type(exc).__name__}") from exc
    for count, _ in enumerate(root.iter(), 1):
        if count > MAX_XML_ELEMENTS:
            raise ImportRejectedError(f"XML has more than {MAX_XML_ELEMENTS} elements")
    return root


class _Builder:
    def __init__(self, source: str, name: str) -> None:
        self.source = source
        self.name = name
        self.components: list[dict[str, Any]] = []
        self.ids: set[str] = set()
        self.notes: list[str] = []

    def note(self, text: str) -> None:
        self.notes.append(text)

    def ident(self, prefix: str, raw: str) -> str:
        cid = f"{prefix}_{_BAD_ID.sub('_', raw.lower())}"[:64]
        if not re.match(r"^[a-z]", cid) or cid in self.ids:
            raise ImportRejectedError(f"cannot derive a unique component id for {raw!r}")
        if cid != f"{prefix}_{raw}":
            self.note(f"id {cid!r} derived from the source name {raw!r}")
        self.ids.add(cid)
        return cid

    def add(self, comp: dict[str, Any]) -> None:
        self.components.append(comp)

    def finish(self) -> dict[str, Any]:
        head = (
            f"Skeleton imported from {self.source.upper()}. Only values stated in the source "
            "are carried over; buses, power, compute and fault modes are not in the source and "
            "are not guessed. Every value is [VALIDATE]."
        )
        text = "\n".join([head, *dict.fromkeys(self.notes)])
        if len(text) > MAX_NOTES_CHARS:
            text = text[:MAX_NOTES_CHARS] + "\n... (notes truncated)"
        if not self.components:
            raise ImportRejectedError(
                f"no components could be mapped from the {self.source.upper()} file"
            )
        doc: dict[str, Any] = {
            "embodiment_schema_version": "0.1.0",
            "name": self.name[:200] or f"imported-{self.source}",
            "version": "0.0.0",
            "source": self.source,
            "notes": text,
            "validate": {"specs": True, "connections": True},
            "components": self.components,
        }
        validate_manifest(doc)
        return doc


def _num(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        v = float(value)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _floats(value: str | None) -> list[float] | None:
    if value is None:
        return None
    out = [_num(p) for p in value.split()]
    return None if any(v is None for v in out) else [float(v) for v in out if v is not None]


def import_urdf(raw: bytes | str, *, max_bytes: int = MAX_XML_BYTES) -> dict[str, Any]:
    """Skeleton manifest from URDF: each movable joint becomes an actuator and an encoder."""
    root = _parse_xml(raw, max_bytes=max_bytes)
    if root.tag != "robot":
        raise ImportRejectedError("not a URDF file: root element is not <robot>")
    b = _Builder("urdf", root.get("name", ""))
    for el in root:
        if el.tag == "joint":
            _urdf_joint(b, el)
        elif el.tag in {"transmission", "gazebo", "ros2_control", "sensor"}:
            b.note(f"<{el.tag}> element not mapped")
    return b.finish()


def _urdf_joint(b: _Builder, el: Element) -> None:
    name, jtype = el.get("name"), el.get("type")
    if not name:
        b.note("a <joint> without a name was skipped")
        return
    if jtype not in {"revolute", "continuous", "prismatic"}:
        if jtype != "fixed":
            b.note(f"joint {name!r} of type {jtype!r} not mapped")
        return
    linear = jtype == "prismatic"
    lim = el.find("limit")
    for tag in ("mimic", "dynamics", "safety_controller"):
        if el.find(tag) is not None:
            b.note(f"joint {name!r}: <{tag}> not mapped")
    specs: dict[str, Any] = {}
    effort = _num(lim.get("effort")) if lim is not None else None
    vel = _num(lim.get("velocity")) if lim is not None else None
    if effort is not None and effort > 0:
        specs["force_limit_n" if linear else "torque_limit_nm"] = effort
    if vel is not None and vel > 0:
        specs["velocity_limit_m_s" if linear else "velocity_limit_rad_s"] = vel
    if lim is not None and not (effort is not None and effort > 0 and vel is not None and vel > 0):
        b.note(
            f"joint {name!r}: limit effort or velocity missing, not positive or invalid; not set"
        )
    act: dict[str, Any] = {
        "id": b.ident("act", name),
        "kind": "actuator",
        "subkind": "motor",
        "joint": name,
        "validate": True,
    }
    if specs:
        act["specs"] = specs
    b.add(act)
    enc: dict[str, Any] = {
        "id": b.ident("enc", name),
        "kind": "sensor",
        "subkind": "encoder",
        "joint": name,
        "validate": True,
    }
    lo, hi = (_num(lim.get(k)) for k in ("lower", "upper")) if lim is not None else (None, None)
    if jtype != "continuous" and lo is not None and hi is not None and lo <= hi:
        enc["specs"] = {"range": {"min": lo, "max": hi, "unit": "m" if linear else "rad"}}
    b.add(enc)


# MJCF sensor element -> (component kind, subkind, unit of its output)
_MJCF_SENSORS: dict[str, tuple[str, str, str]] = {
    "jointpos": ("sensor", "encoder", "rad"),
    "jointvel": ("sensor", "encoder", "rad/s"),
    "accelerometer": ("sensor", "imu", "m/s^2"),
    "gyro": ("sensor", "imu", "rad/s"),
    "force": ("sensor", "force_torque", "N"),
    "torque": ("sensor", "force_torque", "N*m"),
    "touch": ("sensor", "force_torque", "N"),
}
_MJCF_ACTUATORS = {
    "motor", "position", "velocity", "general", "cylinder", "intvelocity", "damper", "adhesion",
    "muscle",
}  # fmt: skip


def import_mjcf(raw: bytes | str, *, max_bytes: int = MAX_XML_BYTES) -> dict[str, Any]:
    """Skeleton manifest from MJCF: actuators become actuators, supported sensors map by type."""
    root = _parse_xml(raw, max_bytes=max_bytes)
    if root.tag != "mujoco":
        raise ImportRejectedError("not an MJCF file: root element is not <mujoco>")
    b = _Builder("mjcf", root.get("model", ""))
    joints = {j.get("name"): j.get("type", "hinge") for j in root.iter("joint") if j.get("name")}
    if root.find("include") is not None:
        b.note("<include> not followed; included files are not imported")
    if root.find("default") is not None:
        b.note("<default> classes not resolved; values set only through defaults are not imported")
    for i, el in enumerate(root.iterfind("actuator/*")):
        _mjcf_actuator(b, el, i, joints)
    for i, el in enumerate(root.iterfind("sensor/*")):
        _mjcf_sensor(b, el, i, joints)
    return b.finish()


def _mjcf_actuator(b: _Builder, el: Element, index: int, joints: dict[Any, str]) -> None:
    if el.tag not in _MJCF_ACTUATORS:
        b.note(f"<{el.tag}> actuator not mapped")
        return
    name, joint = el.get("name"), el.get("joint")
    label = name or f"{el.tag}{index}"
    comp: dict[str, Any] = {
        "id": b.ident("act", label),
        "kind": "actuator",
        "subkind": "motor",
        "validate": True,
    }
    if joint:
        comp["joint"] = joint
    elif el.get("tendon") or el.get("site"):
        b.note(f"actuator {label!r}: tendon/site transmission; no joint recorded")
    if name:
        comp["binding"] = {"mujoco_actuator": name}
    elif joint:
        comp["binding"] = {"mujoco_joint": joint}
    if el.get("class"):
        b.note(f"actuator {label!r}: class {el.get('class')!r} not resolved")
    gear = _floats(el.get("gear")) if el.get("gear") is not None else [1.0]
    scalar_gear = abs(gear[0]) if gear is not None and len(gear) == 1 and gear[0] != 0 else None
    rng = _floats(el.get("forcerange"))
    if el.get("forcerange") is None:
        pass
    elif rng is None or len(rng) != 2:
        b.note(f"actuator {label!r}: forcerange not numeric; not mapped")
    else:
        lo, hi = rng
        jt = joints.get(joint) if joint else None
        if jt is None:
            b.note(f"actuator {label!r}: forcerange not mapped (no known joint to give its unit)")
        elif jt not in {"hinge", "slide"} or not lo < 0 < hi or abs(lo) != hi:
            b.note(f"actuator {label!r}: forcerange {el.get('forcerange')!r} not mapped")
        elif scalar_gear is None:
            b.note(
                f"actuator {label!r}: gear {el.get('gear')!r} is not a scalar; forcerange unmapped"
            )
        else:
            key = "torque_limit_nm" if jt == "hinge" else "force_limit_n"
            comp["specs"] = {
                key: hi * scalar_gear
            }  # forcerange is pre-gear: joint limit = force * gear
    if el.get("gear") is not None and scalar_gear is not None and scalar_gear != 1.0:
        b.note(f"actuator {label!r}: gear {el.get('gear')!r} applied to forcerange only")
    b.add(comp)


def _mjcf_sensor(b: _Builder, el: Element, index: int, joints: dict[Any, str]) -> None:
    spec = _MJCF_SENSORS.get(el.tag)
    if spec is None:
        b.note(f"<{el.tag}> sensor not mapped")
        return
    kind, subkind, unit = spec
    name = el.get("name") or f"{el.tag}{index}"
    comp: dict[str, Any] = {
        "id": b.ident("sen", name),
        "kind": kind,
        "subkind": subkind,
        "validate": True,
    }
    if el.get("joint"):
        comp["joint"] = el.get("joint")
    specs: dict[str, Any] = {}
    std = _num(el.get("noise"))
    if el.tag in {"jointpos", "jointvel"}:
        jt = joints.get(el.get("joint"))
        linear = {"slide": ("m", "m/s")}.get(jt or "")
        angular = {"hinge": ("rad", "rad/s")}.get(jt or "")
        units = linear or angular
        unit = units[0 if el.tag == "jointpos" else 1] if units else ""
        if not unit and std is not None and std > 0:
            b.note(f"sensor {name!r}: joint type {jt!r} has no scalar unit; noise not mapped")
    if std is not None and std > 0 and unit:
        specs["noise"] = {"model": "gaussian", "params": {"std": std}, "unit": unit}
    if el.get("cutoff") is not None:
        b.note(f"sensor {name!r}: cutoff not mapped")
    if specs:
        comp["specs"] = specs
    b.add(comp)


def import_schematic(raw: bytes | str, *, max_bytes: int = MAX_XML_BYTES) -> dict[str, Any]:
    """Schematic or netlist JSON import: **[TBD]**, not implemented.

    A netlist would give buses and power links the URDF and MJCF importers cannot, but the
    input format (and which EDA exports to support) is not decided. See docs/embodiment.md.
    """
    raise NotImplementedError(
        "schematic/netlist import is [TBD]: no input format is decided yet "
        "(see docs/embodiment.md); write the manifest by hand or import URDF/MJCF"
    )

"""Scene importers: MJCF, URDF and USD files in a capture bundle (ADR-0017 decisions 1 to 3).

- **MJCF** is MuJoCo's native format (XML reference:
  https://mujoco.readthedocs.io/en/stable/XMLreference.html). The text is kept as is.
- **URDF** goes through MuJoCo's own loader. The modeling guide says "MuJoCo also supports
  loading models from other formats such as URDF" and documents the URDF extensions (custom
  ``mujoco`` element, ``meshdir``, ``strippath``; URDF "can only represent a subset of the
  model elements available in MuJoCo", and URDF models are not schema-checked)
  (https://mujoco.readthedocs.io/en/stable/modeling.html#urdf-extensions). We convert with
  ``MjSpec`` and keep the resulting MJCF, so every scene is MJCF from then on.
- **USD**: the optional ``usd-core`` package (Pixar) shows a non-SPDX licence on PyPI
  (``LicenseRef-TOST-1.0``) and its terms are **[verify]** (ADR-0017). It is not a dependency
  of this project and no extra is declared. :class:`UsdImporter` raises
  :class:`UsdNotInstalledError` when ``pxr`` is missing and ``NotImplementedError`` when it is
  present (no converter is written until the licence is verified);
  :class:`MockUsdImporter` returns a fixed fixture scene.

Meshes and textures are named by relative paths inside the bundle only. Every ``file``
(MJCF) or ``filename`` (URDF) reference is validated, read through the safe reader and passed
to MuJoCo as an in-memory asset; ``<include>``, ``meshdir``, ``texturedir`` and ``assetdir``
are refused because they would add path resolution outside this check. Converting a URDF
loses information (no contact parameters beyond MuJoCo defaults, links without inertia, fused
fixed links); the scene lists what was defaulted.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import posixpath
import xml.etree.ElementTree as ET
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from provingground.envs.gym import _require
from provingground.realtosim.bundle import CaptureBundle
from provingground.realtosim.safe import (
    BundleError,
    check_relpath,
    parse_xml,
    sha256_hex,
)
from provingground.realtosim.scene import SceneAsset

REFUSED_ATTRS = {"meshdir", "texturedir", "assetdir"}
URDF_DEFAULT_NOTE = (
    "URDF carries no contact parameters, so MuJoCo defaults apply (friction, solref, margins); "
    "links without inertia and fixed links are handled by MuJoCo's URDF defaults"
)


class UsdNotInstalledError(RuntimeError):
    """USD import was requested but the optional ``usd-core`` package is not installed."""


def file_references(root: ET.Element, fmt: str) -> list[str]:
    """Validated relative paths of every file a scene file refers to; refuse unsafe constructs."""
    refs: list[str] = []
    for el in root.iter():
        tag = el.tag
        if tag == "include":
            raise BundleError("<include> is not supported: flatten the scene into one file")
        bad = REFUSED_ATTRS & set(el.attrib)
        if bad:
            raise BundleError(f"{sorted(bad)[0]} is not supported: use paths relative to the file")
        for key, value in el.attrib.items():
            is_ref = key.startswith("file") if fmt == "mjcf" else key == "filename"
            if is_ref:
                refs.append(check_relpath(value))
    return refs


def _collect_assets(bundle: CaptureBundle, scene_rel: str, refs: list[str]) -> dict[str, bytes]:
    """Read referenced files. Paths are relative to the scene file's directory."""
    base = posixpath.dirname(scene_rel)
    assets: dict[str, bytes] = {}
    for ref in dict.fromkeys(refs):
        # ``ref`` already passed check_relpath (no ".."), so the join stays inside the bundle.
        full = check_relpath(posixpath.join(base, ref) if base else ref)
        assets[ref] = bundle.read_asset(full)
    return assets


class SceneImporter(ABC):
    """File in the bundle in, :class:`SceneAsset` out."""

    name: str
    version: str
    licence: str
    format: str

    @abstractmethod
    def import_scene(self, bundle: CaptureBundle) -> SceneAsset: ...

    def _asset(
        self,
        bundle: CaptureBundle,
        raw: bytes,
        mjcf: str,
        assets: dict[str, bytes],
        defaulted: list[str],
        tool_version: str,
    ) -> SceneAsset:
        scene = bundle.document["scene"]
        provenance = {
            "tool": self.name,
            "tool_version": tool_version,
            "licence": self.licence,
            "label": f"imported scene: {self.format.upper()} file from a customer bundle, "
            "treated as untrusted input",
            "media_used": False,
            **bundle.provenance_summary(),
        }
        return SceneAsset(
            name=bundle.name,
            mjcf=mjcf,
            assets=assets,
            description={
                "source": {"kind": "file", "format": self.format, "sha256": sha256_hex(raw)},
                "task": scene.get("task"),
            },
            task=scene.get("task"),
            perturbations=tuple(scene.get("perturbations", ())),
            provenance=provenance,
            defaulted=tuple(defaulted),
        )


class MjcfImporter(SceneImporter):
    name = "mujoco-mjcf"
    format = "mjcf"
    version = "1"
    licence = "Apache-2.0"

    def import_scene(self, bundle: CaptureBundle) -> SceneAsset:
        rel = _source_path(bundle, "mjcf")
        raw = bundle.read_asset(rel)
        root = parse_xml(raw)
        if root.tag != "mujoco":
            raise BundleError("MJCF root element must be <mujoco>")
        assets = _collect_assets(bundle, rel, file_references(root, "mjcf"))
        return self._asset(bundle, raw, raw.decode("utf-8"), assets, [], _mujoco_version())


class UrdfImporter(SceneImporter):
    name = "mujoco-urdf"
    format = "urdf"
    version = "1"
    licence = "Apache-2.0"

    def import_scene(self, bundle: CaptureBundle) -> SceneAsset:
        mujoco = _require("mujoco", "mujoco")
        rel = _source_path(bundle, "urdf")
        raw = bundle.read_asset(rel)
        root = parse_xml(raw)
        if root.tag != "robot":
            raise BundleError("URDF root element must be <robot>")
        refs = file_references(root, "urdf")
        by_ref = _collect_assets(bundle, rel, refs)
        # MuJoCo strips directories from URDF mesh names (strippath), so key by basename too.
        assets: dict[str, bytes] = {}
        for ref, data in by_ref.items():
            key = posixpath.basename(ref)
            if key in assets and assets[key] != data:
                raise BundleError(f"two different URDF files share the name {key!r}")
            assets[key] = data
        try:
            spec = mujoco.MjSpec.from_string(raw.decode("utf-8"), assets=assets)
            mjcf = str(spec.to_xml())
        except (ValueError, RuntimeError) as exc:
            raise BundleError(f"MuJoCo could not load the URDF: {str(exc)[:300]}") from exc
        return self._asset(bundle, raw, mjcf, assets, [URDF_DEFAULT_NOTE], _mujoco_version())


class UsdImporter(SceneImporter):
    """USD import behind the optional ``usd-core`` package. Licence **[verify]**; not shipped."""

    name = "usd-core"
    format = "usd"
    version = "0"
    licence = "[verify] (PyPI shows LicenseRef-TOST-1.0)"

    def import_scene(self, bundle: CaptureBundle) -> SceneAsset:
        try:
            importlib.import_module("pxr")
        except ImportError as exc:
            raise UsdNotInstalledError(
                "USD import needs the optional 'usd-core' package, which is not installed. "
                "Its licence is [verify] (ADR-0017), so it is not a dependency of this "
                "project; install it yourself only after checking the terms, or convert "
                "the scene to MJCF or URDF."
            ) from exc
        raise NotImplementedError(
            "USD conversion is not implemented until the usd-core licence is verified "
            "(ADR-0017 decision 3); use MockUsdImporter or convert to MJCF"
        )


_USD_FIXTURE = (
    '<mujoco model="pg-usd-fixture"><worldbody>'
    '<geom name="floor" type="box" size="1 1 0.05" pos="0 0 -0.05"/>'
    '<geom name="box" type="box" size="0.1 0.1 0.1" pos="0 0 0.1"/>'
    "</worldbody></mujoco>\n"
)


class MockUsdImporter(UsdImporter):
    """Returns a fixed fixture scene without reading or parsing any USD."""

    name = "mock-usd"
    licence = "Apache-2.0"

    def import_scene(self, bundle: CaptureBundle) -> SceneAsset:
        _source_path(bundle, "usd")
        return self._asset(
            bundle,
            _USD_FIXTURE.encode(),
            _USD_FIXTURE,
            {},
            ["fixed fixture returned: the USD file was not read (mock)"],
            "0",
        )


def _mujoco_version() -> str:
    try:
        return importlib.metadata.version("mujoco")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def _source_path(bundle: CaptureBundle, fmt: str) -> str:
    src: dict[str, Any] = bundle.scene_source
    if src.get("kind") != "file" or src.get("format") != fmt:
        raise BundleError(f"scene source is not a {fmt.upper()} file")
    return check_relpath(src["path"])


IMPORTERS: dict[str, type[SceneImporter]] = {
    "mjcf": MjcfImporter,
    "urdf": UrdfImporter,
    "usd": UsdImporter,
}


def import_scene_file(path: Path | str, fmt: str | None = None, **capture: Any) -> SceneAsset:
    """Convenience: import a single MJCF/URDF/USD file as a one-file scene (no task).

    The file's directory is the asset root; it must hold no other sensitive files, since only
    files the scene references are read. ``capture`` is unused and reserved.
    """
    del capture
    p = Path(path)
    fmt = fmt or {".xml": "mjcf", ".mjcf": "mjcf", ".urdf": "urdf"}.get(p.suffix.lower())
    if fmt not in IMPORTERS:
        raise BundleError("cannot tell the scene format; pass fmt='mjcf', 'urdf' or 'usd'")
    bundle = CaptureBundle(
        root=p.resolve().parent,
        document={
            "name": "single-file",
            "provenance": {
                "capture_date": "1970-01-01",
                "device": {"kind": "other", "model": "n/a"},
                "operator_consent": True,
                "pii": {"notes": "n/a", "contains_identifiable_people": False},
            },
            "scene": {"source": {"kind": "file", "format": fmt, "path": p.name}},
        },
        inputs={},
    )
    return IMPORTERS[fmt]().import_scene(bundle)
